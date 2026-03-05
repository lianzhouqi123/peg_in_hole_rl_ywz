from developsuit.envs.pibot_base_env.pibotenv_left import PiBotEnv
from developsuit.utils.transform_utils import quat2axisangle, axisangle2quat
import numpy as np


class CartesianAdmittanceController:
    """笛卡尔空间导纳控制器（严格对齐论文逻辑）"""

    def __init__(self,
                 md=np.diag([3.0, 3.0, 3.0, 2.0, 2.0, 2.0]),       # 对齐真实末端负载质量
                 dd=np.diag([300.0, 300.0, 300.0, 250.0, 250.0, 250.0]), # 高度过阻尼，抑制接触震荡
                 kd=np.diag([200.0, 200.0, 200.0, 200.0, 200.0, 200.0]), # 合理的初始刚度
                 dt=0.01): # 注意：你的 timestep_control 是 0.01，这里最好一致
        self.Md = md
        self.Md_inv = np.linalg.inv(self.Md)
        self.Dd = dd
        self.Kd = kd
        self.dt = dt

        self.x_c = np.zeros(6)
        self.x_c_dot = np.zeros(6)

    def forward(self, x_d, F_ext, x_d_dot=None, x_d_ddot=None):
        x_d = np.array(x_d).flatten()
        F_ext = np.array(F_ext).flatten()
        x_d_dot = np.zeros(6) if x_d_dot is None else np.array(x_d_dot).flatten()
        x_d_ddot = np.zeros(6) if x_d_ddot is None else np.array(x_d_ddot).flatten()

        e = self.x_c - x_d
        de = self.x_c_dot - x_d_dot

        dde = self.Md_inv @ (F_ext - self.Dd @ de - self.Kd @ e)
        ddxc = x_d_ddot + dde

        self.x_c_dot += ddxc * self.dt

        # ==========================================
        # 【修正】安全保险丝：限制导纳控制器产生的最大速度
        # 防止受到巨大冲击力时积分爆炸。
        # 平移速度限制在 +/- 0.5 m/s, 旋转速度限制在 +/- 1.0 rad/s
        # ==========================================
        self.x_c_dot[0:3] = np.clip(self.x_c_dot[0:3], -0.5, 0.5)
        self.x_c_dot[3:6] = np.clip(self.x_c_dot[3:6], -1.0, 1.0)

        self.x_c += self.x_c_dot * self.dt

        return self.x_c.copy()

    def reset(self):
        self.x_c = np.zeros(6)
        self.x_c_dot = np.zeros(6)


class AdmittanceOptimizer:
    """
    在线导纳参数残差优化器 (终极版)
    支持 6维 (平移K/D)、12维 (全空间K/D)、18维 (全空间M/K/D) 自由切换
    """

    def __init__(self, dt=0.01, buffer_size=10, weight_w=0.4,
                 opt_dim=6, bounds_kd=(0.1, 5.0), bounds_m=(0.8, 1.2)):
        """
        :param opt_dim: 优化维度。
                        - 6: 仅优化平移方向的 K (3维) 和 D (3维)
                        - 12: 优化笛卡尔全空间的 K (6维) 和 D (6维)
                        - 18: 严格对齐论文，优化全空间的 M_inv (6维), K (6维), D (6维)
        :param bounds_kd: 刚度和阻尼的防爆边界 (允许缩放到 10% ~ 500%)
        :param bounds_m: 质量逆矩阵的防爆边界 (必须极其严格，默认 80% ~ 120%)
        """
        self.dt = dt
        self.buffer_size = buffer_size
        self.w = weight_w
        self.opt_dim = opt_dim

        if self.opt_dim not in [6, 12, 18]:
            raise ValueError("opt_dim 必须是 6, 12 或 18！")

        # ==========================================
        # 1. 构建不同维度下的边界约束 (Bounds)
        # ==========================================
        self.lower_bound = np.zeros(self.opt_dim)
        self.upper_bound = np.zeros(self.opt_dim)

        if self.opt_dim == 6 or self.opt_dim == 12:
            self.lower_bound[:] = bounds_kd[0]
            self.upper_bound[:] = bounds_kd[1]
        elif self.opt_dim == 18:
            # 18维：前 6 维是 M_inv，必须套上严格的安全护栏
            self.lower_bound[0:6] = bounds_m[0]
            self.upper_bound[0:6] = bounds_m[1]
            # 后 12 维是 K 和 D
            self.lower_bound[6:18] = bounds_kd[0]
            self.upper_bound[6:18] = bounds_kd[1]

        # ==========================================
        # 2. 物理回放环形缓存
        # ==========================================
        self.force_buffer = np.zeros((buffer_size, 6))
        self.e_buffer = np.zeros((buffer_size, 6))
        self.edot_buffer = np.zeros((buffer_size, 6))

        self.current_idx = 0
        self.is_buffer_full = False

        # 记忆保持：无论多少维，初始缩放比例全部为 1.0
        self.current_u = np.ones(self.opt_dim)

    def update_force_buffer(self, f_ext, e_current, e_dot_current):
        """记录传感器历史数据，并同步记录产生该数据时的物理状态"""
        self.force_buffer[self.current_idx] = np.array(f_ext)
        self.e_buffer[self.current_idx] = np.array(e_current)
        self.edot_buffer[self.current_idx] = np.array(e_dot_current)

        self.current_idx += 1
        if self.current_idx >= self.buffer_size:
            self.current_idx = 0
            self.is_buffer_full = True

    def _parse_scales(self, u_params):
        """
        核心解耦方法：将 1D 的变长优化向量，安全地还原为 3 个标准的 6D 物理缩放系数
        """
        scale_M_inv = np.ones(6)  # 默认不缩放质量
        scale_K = np.ones(6)
        scale_D = np.ones(6)

        if self.opt_dim == 6:
            scale_K[0:3] = u_params[0:3]
            scale_D[0:3] = u_params[3:6]
        elif self.opt_dim == 12:
            scale_K[:] = u_params[0:6]
            scale_D[:] = u_params[6:12]
        elif self.opt_dim == 18:
            scale_M_inv[:] = u_params[0:6]
            scale_K[:] = u_params[6:12]
            scale_D[:] = u_params[12:18]

        return scale_M_inv, scale_K, scale_D

    def _simulate_forward(self, u_params, M_inv_base, K_base, D_base):
        """平行宇宙前向推演"""
        scale_M_inv, scale_K, scale_D = self._parse_scales(u_params)

        # 动态重构物理矩阵 (使用 np.diag 直接提取对角线并相乘)
        Minv_mod = np.diag(np.diag(M_inv_base) * scale_M_inv)
        K_mod = np.diag(np.diag(K_base) * scale_K)
        D_mod = np.diag(np.diag(D_base) * scale_D)

        start_idx = self.current_idx if self.is_buffer_full else 0
        e = self.e_buffer[start_idx].copy()
        e_dot = self.edot_buffer[start_idx].copy()

        total_cost = 0.0
        num_steps = self.buffer_size if self.is_buffer_full else self.current_idx

        for i in range(num_steps):
            idx = (start_idx + i) % self.buffer_size
            f_ext_replay = self.force_buffer[idx]

            # 动力学离散积分
            e_ddot = Minv_mod @ (f_ext_replay - D_mod @ e_dot - K_mod @ e)
            e_dot += e_ddot * self.dt
            e += e_dot * self.dt

            t = (i + 1) * self.dt
            cost_step = t * (self.w * np.linalg.norm(e) + (1 - self.w) * np.linalg.norm(e_dot)) * self.dt
            total_cost += cost_step

        return total_cost * 1000.0  # 放大 Cost 防止浮点下溢出

    def _compute_numerical_gradient(self, u_params, M_inv_base, K_base, D_base, eps=1e-4):
        """数值梯度计算"""
        grad = np.zeros_like(u_params)
        for i in range(len(u_params)):
            u_plus = u_params.copy()
            u_plus[i] += eps
            cost_plus = self._simulate_forward(u_plus, M_inv_base, K_base, D_base)

            u_minus = u_params.copy()
            u_minus[i] -= eps
            cost_minus = self._simulate_forward(u_minus, M_inv_base, K_base, D_base)

            grad[i] = (cost_plus - cost_minus) / (2 * eps)
        return grad

    def optimize_parameters(self, M_inv_base, K_base, D_base, epochs=5, lr=0.1):
        """
        基于梯度下降的自定义优化器
        返回: 完整的 6D scale_M_inv, 6D scale_K, 6D scale_D
        """
        if not self.is_buffer_full:
            # 如果 Buffer 没满，直接解析当前的参数并返回
            return self._parse_scales(self.current_u)

        u = self.current_u.copy()

        for epoch in range(epochs):
            grad = self._compute_numerical_gradient(u, M_inv_base, K_base, D_base)

            grad_norm = np.linalg.norm(grad)
            if grad_norm > 1e-8:
                grad = grad / grad_norm

            u = u - lr * grad

            # 使用对应维度的独立安全护栏进行截断
            u = np.clip(u, self.lower_bound, self.upper_bound)

        self.current_u = u.copy()

        # 将一维优化变量解析为物理矩阵所需的尺度
        return self._parse_scales(self.current_u)


class Env1(PiBotEnv):
    def __init__(self, show_mode="no_show", timestep_control=0.01):
        super(Env1, self).__init__(show_mode=show_mode, timestep_control=timestep_control)
        self.eef_dn_controller = CartesianAdmittanceController(dt=timestep_control)

        self.alpha = 0.3
        self.dxd_filtered, self.dxd_prev = None, None

        self.xd = np.zeros(6)
        self.dxd = np.zeros(6)

        # 保证夹持
        self.if_touch = True
        self.de = 0.06
        self.fd_grp = 45

    def reset(self, if_reset_data=False):
        # 1. 先调用基类的 reset，完成底层物理和阻抗控制器的状态恢复
        super(Env1, self).reset(if_reset_data=if_reset_data)

        # 获取机械臂当前真实的末端位姿 (7D: pos + wxyz)
        current_pose = self.xpose[0]
        pos = current_pose[0:3]
        quat = current_pose[3:7]
        rotvec = quat2axisangle(quat)

        # 同步初始化期望位姿和控制器内部位姿，消灭瞬态误差
        self.xd = np.hstack((pos, rotvec))
        self.dxd = np.zeros(6)

        self.eef_dn_controller.reset()
        self.eef_dn_controller.x_c = self.xd.copy()

    def step(self, dxd, F_ext):
        dxd = dxd.reshape([-1])
        ddxd = self._compute_smoothed_acceleration(dxd)

        self.xd = self.xd + self.dxd * self.timestep_control
        self.dxd = dxd

        # 获取控制器的 6D 输出 (3D位置 + 3D旋转向量)
        xc = self.eef_dn_controller.forward(x_d=self.xd, F_ext=F_ext, x_d_dot=dxd, x_d_ddot=ddxd)

        pos_c = xc[0:3]
        rotvec_c = xc[3:6]

        # 3. 将旋转向量转换回 [w,x,y,z] 四元数
        quat_c = axisangle2quat(rotvec_c)

        # 4. 转换回 MuJoCo 底层控制所需的 [w,x,y,z] 格式
        pose_d = np.hstack((pos_c, quat_c))

        self.ctrl_eef(pose_d, if_touch=self.if_touch, de=self.de, fd_grp=self.fd_grp)
        self.physics_step()

    def _compute_smoothed_acceleration(self, dxd_raw):
        if self.dxd_filtered is None:
            self.dxd_filtered = dxd_raw.copy()
        else:
            self.dxd_filtered = self.alpha * dxd_raw + (1 - self.alpha) * self.dxd_filtered

        if self.dxd_prev is None:
            self.dxd_prev = dxd_raw.copy()
            return np.zeros(6)

        ddxd = (self.dxd_filtered - self.dxd_prev) / self.timestep_control
        self.dxd_prev = self.dxd_filtered.copy()

        return ddxd