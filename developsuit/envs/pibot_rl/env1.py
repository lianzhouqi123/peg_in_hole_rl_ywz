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
    在线导纳参数残差优化器 (纯 NumPy 实现)
    为未来无缝切换 PyTorch 自动求导机制打好基础
    """

    def __init__(self,
                 dt=0.01,
                 buffer_size=10,
                 weight_w=0.4,
                 bounds=(0.1, 5.0)):
        self.dt = dt
        self.buffer_size = buffer_size
        self.w = weight_w
        self.bounds = bounds

        # 记录真实受力的缓存 (Record)
        self.force_buffer = np.zeros((buffer_size, 6))
        self.current_idx = 0
        self.is_buffer_full = False

        # 用于回放时的物理状态初值
        self.e_init = np.zeros(6)
        self.e_dot_init = np.zeros(6)

    def update_force_buffer(self, f_ext, e_current, e_dot_current):
        """记录力觉传感器的历史数据"""
        self.force_buffer[self.current_idx] = np.array(f_ext)
        self.current_idx += 1

        if self.current_idx >= self.buffer_size:
            self.current_idx = 0
            self.is_buffer_full = True

        if self.current_idx == 1:
            self.e_init = np.array(e_current)
            self.e_dot_init = np.array(e_dot_current)

    def _simulate_forward(self, u_params, M_inv, K_base, D_base):
        """
        前向模拟函数 (未来在 PyTorch 中这就是你的 Forward Graph)
        """
        scale_K = u_params[0:3]
        scale_D = u_params[3:6]

        K_mod = np.zeros((6, 6))
        D_mod = np.zeros((6, 6))

        # 应用缩放
        np.fill_diagonal(K_mod[:3, :3], np.diag(K_base)[:3] * scale_K)
        np.fill_diagonal(D_mod[:3, :3], np.diag(D_base)[:3] * scale_D)
        np.fill_diagonal(K_mod[3:, 3:], np.diag(K_base)[3:])
        np.fill_diagonal(D_mod[3:, 3:], np.diag(D_base)[3:])

        e = self.e_init.copy()
        e_dot = self.e_dot_init.copy()
        total_cost = 0.0

        start_idx = self.current_idx if self.is_buffer_full else 0
        num_steps = self.buffer_size if self.is_buffer_full else self.current_idx

        for i in range(num_steps):
            idx = (start_idx + i) % self.buffer_size
            f_ext_replay = self.force_buffer[idx]

            # 动力学离散积分
            e_ddot = M_inv @ (f_ext_replay - D_mod @ e_dot - K_mod @ e)
            e_dot += e_ddot * self.dt
            e += e_dot * self.dt

            # 计算 Cost
            t = (i + 1) * self.dt
            cost_step = t * (self.w * np.linalg.norm(e) + (1 - self.w) * np.linalg.norm(e_dot)) * self.dt
            total_cost += cost_step

        return total_cost

    def _compute_numerical_gradient(self, u_params, M_inv, K_base, D_base, eps=1e-4):
        """
        利用中心差分法计算数值梯度。
        (未来切换到 PyTorch 时，这部分直接删掉，替换为 cost.backward())
        """
        grad = np.zeros_like(u_params)
        for i in range(len(u_params)):
            # +eps 向前走一步
            u_plus = u_params.copy()
            u_plus[i] += eps
            cost_plus = self._simulate_forward(u_plus, M_inv, K_base, D_base)

            # -eps 向后走一步
            u_minus = u_params.copy()
            u_minus[i] -= eps
            cost_minus = self._simulate_forward(u_minus, M_inv, K_base, D_base)

            # 计算该参数方向的偏导数
            grad[i] = (cost_plus - cost_minus) / (2 * eps)

        return grad

    def optimize_parameters(self, M_inv, K_base, D_base, epochs=10, lr=0.05):
        """
        基于梯度下降的自定义优化器 (无 Scipy 依赖)
        """
        if not self.is_buffer_full and self.current_idx < 3:
            return np.ones(6)

        u = np.ones(6)  # 初始猜测：全为 1 的缩放倍数
        min_bnd, max_bnd = self.bounds

        # 标准的梯度下降训练循环
        for epoch in range(epochs):
            # 1. 计算梯度 (未来用 torch.autograd 代替)
            grad = self._compute_numerical_gradient(u, M_inv, K_base, D_base)

            # 2. 梯度下降更新 (未来用 optimizer.step() 代替)
            u = u - lr * grad

            # 3. 施加物理边界约束 (Clip)
            u = np.clip(u, min_bnd, max_bnd)

        return u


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