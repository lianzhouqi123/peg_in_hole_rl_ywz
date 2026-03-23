import torch
import numpy as np
import mujoco_warp as mjw
from developsuit.envs.pibot_base_env.pibotenv_left_warp import PiBotEnv, device
from developsuit.utils.transform_utils_torch import axisangle2quat, quat2mat, mat2eul, quat2axisangle


class CartesianAdmittanceControllerWarp:
    """完全并行的 GPU 笛卡尔空间导纳控制器"""

    def __init__(self, num_envs, dt=0.01):
        self.dt = dt
        self.num_envs = num_envs

        # 将物理参数扩展至 [num_envs, 6] 进行批量计算
        self.Md = torch.tensor([3.0, 3.0, 3.0, 2.0, 2.0, 2.0], device=device).expand(num_envs, 6)
        self.Md_inv = 1.0 / self.Md
        self.default_Dd = torch.tensor([300.0, 300.0, 300.0, 250.0, 250.0, 250.0], device=device)
        self.default_Kd = torch.tensor([200.0, 200.0, 200.0, 200.0, 200.0, 200.0], device=device)
        self.Dd = torch.empty((num_envs, 6), device=device)
        self.Kd = torch.empty((num_envs, 6), device=device)
        self.Dd.copy_(self.default_Dd.unsqueeze(0))
        self.Kd.copy_(self.default_Kd.unsqueeze(0))

        self.x_c = torch.zeros((num_envs, 6), device=device)
        self.x_c_dot = torch.zeros((num_envs, 6), device=device)

    def forward(self, x_d, F_ext, x_d_dot, x_d_ddot):
        e = self.x_c - x_d
        de = self.x_c_dot - x_d_dot

        dde = self.Md_inv * (F_ext - self.Dd * de - self.Kd * e)
        ddxc = x_d_ddot + dde

        self.x_c_dot += ddxc * self.dt

        # 安全保险丝：批量截断最大速度
        self.x_c_dot[:, 0:3] = torch.clamp(self.x_c_dot[:, 0:3], -0.5, 0.5)
        self.x_c_dot[:, 3:6] = torch.clamp(self.x_c_dot[:, 3:6], -1.0, 1.0)

        self.x_c += self.x_c_dot * self.dt
        return self.x_c

    def reset(self):
        self.x_c.zero_()
        self.x_c_dot.zero_()


class EnvTcn5(PiBotEnv):
    def __init__(self, num_envs=1, show_mode="no_show", timestep_control=0.01, config={}):
        # 初始化基类 Warp 环境
        self.config = config
        self.history_len = self.config.get('history_len', 5)
        self.noise_v_linear = self.config.get("noise_v_linear", 0.005)
        self.noise_v_angular =self.config.get("noise_v_angular", 0.01)
        super().__init__(num_envs=num_envs, show_mode=show_mode, timestep_control=timestep_control, config=self.config)

        self.eef_dn_controller = CartesianAdmittanceControllerWarp(num_envs=num_envs, dt=timestep_control)

        # 【修改 1】低通滤波系数降低，对齐 env1.py
        self.alpha = 0.1
        self.step_max = self.config.get('step_max', 500)

        # 将所有状态扩充为 Batch Tensor
        self.xd = torch.zeros((num_envs, 6), device=device)
        self.dxd = torch.zeros((num_envs, 6), device=device)
        self.dxd_filtered = torch.zeros((num_envs, 6), device=device)
        self.dxd_prev = torch.zeros((num_envs, 6), device=device)
        self.wrench_bias = torch.zeros((num_envs, 6), device=device)

        self.prev_pos_err = torch.zeros(num_envs, device=device)
        self.prev_pos_err_vec = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        self.prev_ori_err = torch.zeros(num_envs, device=device)
        self.i_step = torch.zeros(num_envs, dtype=torch.int32, device=device)

        # 夹爪预设参数
        self.if_touch = True
        self.de = 0.06
        self.fd_grp = 45.0
        self.touch_threshold = 5.0

        # ==========================================
        # 【性能优化 1】：把每步都在循环创建的张量，提前固化在 GPU 显存中
        # ==========================================
        self.de_tensor = torch.full((self.num_envs,), self.de, dtype=torch.float32, device=device)
        self.fd_tensor = torch.full((self.num_envs,), self.fd_grp, dtype=torch.float32, device=device)

        # ==========================================
        # RL 维度与历史堆叠 (Frame Stacking)
        # ==========================================
        self.kin_obs_dim = 12
        self.force_obs_dim = 6
        self.single_obs_dim = self.kin_obs_dim + self.force_obs_dim # 🌟 恢复为 18 维 (12维运动学 + 6维力)
        self.obs_dim = self.single_obs_dim * self.history_len # 90
        self.action_dim = 12

        self.obs_history = torch.zeros((self.num_envs, self.history_len, self.single_obs_dim), dtype=torch.float32, device=device)

        # 🌟 恢复所有的缩放系数
        self.scale_pos = torch.tensor(10.0, dtype=torch.float32, device=device)
        self.scale_ori = torch.tensor(10.0, dtype=torch.float32, device=device)
        self.scale_vel = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)
        self.scale_wrench = torch.tensor([1/50.0, 1/50.0, 1/50.0, 1/2.0, 1/2.0, 1/2.0], dtype=torch.float32, device=device)

        # 保持与 Numpy 一致的数据范围，由神经网络层面上转换
        action_min = np.array([-0.05] * 6 + [100.0] * 6, dtype=np.float32)
        action_max = np.array([0.05] * 6 + [300.0] * 6, dtype=np.float32)
        self.action_range = (action_min, action_max)

        # 【内存优化】：将高频使用的常量预先生成在 GPU 上
        self.penalty_tensor = torch.tensor(-50.0, dtype=torch.float32, device=device)
        self.r_step_tensor = torch.tensor(-0.05, dtype=torch.float32, device=device)
        self.prev_err_z = torch.zeros(num_envs, dtype=torch.float32, device=device)

        # ==========================================
        # 🌟 视觉/标定误差注入配置 (默认 +/- 5mm)
        # ==========================================
        self.obs_noise_range = config.get('obs_noise_range', 0) 
        self.camera_jitter_pos = config.get('camera_jitter_pos', 0)

        # 🌟 新增：欧拉角测量误差 (默认 +/- 0.05 弧度，约 2.8 度)
        self.obs_ori_noise_range = config.get('obs_ori_noise_range', 0)
        self.camera_jitter_ori = config.get('camera_jitter_ori', 0)
        
        
        self.obs_ori_noise = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        
        # 预先分配好一块静态显存，用来存 2048 个环境各自的固定偏差
        self.obs_pos_noise = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.xwrench_clean_cache = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=device)

        # ==========================================
        # 🌟 Sim-to-Real 域随机化：F/T 传感器与动作延迟
        # ==========================================
        self.ctrl_alpha = self.config.get('ctrl_alpha', 0.12)
        self.ctrl_f_ext_filtered = torch.zeros((self.num_envs, 6), device=device)

        # 2. 动作延迟队列 (Ring Buffer)
        # 假设最大延迟 3 步 (对应 dt=0.01 下的 30ms 延迟，非常符合真机 EtherCAT 周期)
        self.max_delay_steps = config.get('max_delay_steps', 0)
        # 存储历史动作：[num_envs, 历史深度(4), action_dim(12)]
        self.action_history = torch.zeros((self.num_envs, self.max_delay_steps + 1, self.action_dim), device=device)
        # 每个环境各自的实际延迟步数
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=device)

        # 预分配工作缓冲区，尽量用 copy_ 替代高频 clone()
        self.target_joints_buf = torch.empty_like(self.arm_qpos)
        self.prev_xd_buf = torch.empty_like(self.xd)
        self.prev_dxd_buf = torch.empty_like(self.dxd)
        self.prev_dxd_filtered_buf = torch.empty_like(self.dxd_filtered)
        self.prev_dxd_prev_buf = torch.empty_like(self.dxd_prev)
        self.prev_xc_buf = torch.empty_like(self.eef_dn_controller.x_c)
        self.prev_xc_dot_buf = torch.empty_like(self.eef_dn_controller.x_c_dot)
        self.prev_Kd_buf = torch.empty_like(self.eef_dn_controller.Kd)
        self.prev_Dd_buf = torch.empty_like(self.eef_dn_controller.Dd)
        self.obs_history_shift_buf = torch.empty((self.num_envs, self.history_len - 1, self.single_obs_dim), dtype=torch.float32, device=device)
        self.action_history_shift_buf = torch.empty((self.num_envs, self.max_delay_steps, self.action_dim), dtype=torch.float32, device=device)

        self.get_reward = torch.compile(self.get_reward)
        self._get_single_frame = torch.compile(self._get_single_frame)

    def _refresh_wrench_clean_cache(self):
        self.xwrench_clean_cache.copy_(self.wrench_bias)
        self.xwrench_clean_cache.sub_(self.xwrench_eef_left)

    def reset(self, if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False, env_mask=None):
        is_global_reset = env_mask is None
        if env_mask is None:
            env_mask = torch.ones(self.num_envs, dtype=torch.bool, device=device)

        # 全局掩码扩充 [num_envs, 1]
        mask_2d = env_mask.unsqueeze(-1)

        # 1. 调基类，重置底层物理状态 (基类必须保留最后的 self.fast_forward())
        super().reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm, env_mask=env_mask)
        self._refresh_wrench_clean_cache()

        # --- 2. RL 相关的观测与控制器重置 (全量计算 + 掩码覆盖) ---
        pos = self.xpose_left[:, 0:3]
        quat = self.xpose_left[:, 3:7]
        rotvec = quat2axisangle(quat)
        new_xd = torch.cat([pos, rotvec], dim=-1)

        self.xd = torch.where(mask_2d, new_xd, self.xd)
        self.dxd_prev = torch.where(mask_2d, 0.0, self.dxd_prev)
        self.eef_dn_controller.x_c = torch.where(mask_2d, new_xd, self.eef_dn_controller.x_c)

        self.eef_dn_controller.Kd = torch.where(mask_2d, self.eef_dn_controller.default_Kd, self.eef_dn_controller.Kd)
        self.eef_dn_controller.Dd = torch.where(mask_2d, self.eef_dn_controller.default_Dd, self.eef_dn_controller.Dd)

        # ==========================================
        # 🌟 3. 刷新标定视觉误差 (蒙眼大法)
        # ==========================================
        # 全量生成新的随机偏差 [2048, 3]
        new_noise = torch.empty((self.num_envs, 3), device=device).uniform_(-self.obs_noise_range, self.obs_noise_range)
        # 只有刚好触发 reset 的环境，才会被注入新的随机偏差，其余保持原有的“系统偏差”
        self.obs_pos_noise = torch.where(mask_2d, new_noise, self.obs_pos_noise)

        # 🌟 新增：刷新欧拉角旋转偏差
        new_ori_noise = torch.empty((self.num_envs, 3), device=device).uniform_(-self.obs_ori_noise_range, self.obs_ori_noise_range)
        self.obs_ori_noise = torch.where(mask_2d, new_ori_noise, self.obs_ori_noise)
        
        # 确保滤波器的历史记忆不串位
        self.ctrl_f_ext_filtered = torch.where(mask_2d, self.xwrench_clean, self.ctrl_f_ext_filtered)

        # 给重置的环境生成新的随机延迟步数 (0 到 max_delay 之间)
        new_delay = torch.randint(0, self.max_delay_steps + 1, (self.num_envs,), device=device)
        self.delay_steps = torch.where(env_mask, new_delay, self.delay_steps)

        # 彻底清空重置环境的动作历史缓存 (防止上一个回合的动作残留)
        mask_3d = mask_2d.unsqueeze(-1) # 扩充到 [num_envs, 1, 1] 以匹配 action_history
        self.action_history = torch.where(mask_3d, 0.0, self.action_history)

        # ==========================================
        # 【全量测试版】：笛卡尔空间精准加噪 (全局 DLS 解算 + 掩码覆盖)
        # ==========================================
        if self.noise_v_angular > 0.0 or self.noise_v_linear > 0.0:
            # 1. 全量生成精准的笛卡尔噪声 [2048, 6]，分别控制平移和旋转
            noise_linear = torch.empty((self.num_envs, 3), device=device).uniform_(-self.noise_v_linear, self.noise_v_linear)
            noise_angular = torch.empty((self.num_envs, 3), device=device).uniform_(-self.noise_v_angular, self.noise_v_angular)
            noise_dxd = torch.cat([noise_linear, noise_angular], dim=-1)

            # 2. 全量提取雅可比矩阵及其转置 [2048, 6, 6]
            jac = self.left_site_jac
            jac_T = jac.transpose(1, 2)
            
            # 3. 极速阻尼最小二乘法 (DLS) 求解关节噪声
            # 构造阻尼矩阵 A = J^T * J + lambda^2 * I
            lambda_sq = 1e-4  # 阻尼因子，保证矩阵在奇异点也绝对可逆
            eye = torch.eye(6, device=device).expand(self.num_envs, 6, 6)
            A = torch.bmm(jac_T, jac) + lambda_sq * eye
            
            # 构造 B = J^T * dx
            B = torch.bmm(jac_T, noise_dxd.unsqueeze(-1))
            
            # 批量求解 A * dq = B，极速算出 noise_dq！[2048, 6]
            noise_dq = torch.linalg.solve(A, B).squeeze(-1)
            
            # 🌟 修复 3：底层安全锁，防止某个环境在崩溃边缘时雅可比计算出 NaN
            noise_dq = torch.nan_to_num(noise_dq, nan=0.0)

            # 4. 欺骗小脑：同步更新控制器状态 (用 where 掩码过滤，只覆盖重置的环境)
            self.dxd = torch.where(mask_2d, noise_dxd, self.dxd)
            self.dxd_filtered = torch.where(mask_2d, noise_dxd, self.dxd_filtered)
            self.eef_dn_controller.x_c_dot = torch.where(mask_2d, noise_dxd, self.eef_dn_controller.x_c_dot)

            # 5. 注入躯体：只修改机械臂 6 个关节，用 where 掩码过滤
            noise_qvel = torch.zeros((self.num_envs, self.mj_model.nv), device=device)
            noise_qvel[:, self.arm.joint_left_dof_adrs] = noise_dq
            self.qvel_torch[:] = torch.where(mask_2d, self.qvel_torch + noise_qvel, self.qvel_torch)

            # 6. 只需一次最终的 forward 使噪声生效 (零 CPU 开销版本)
            self.fast_forward()
        else:
            self.dxd = torch.where(mask_2d, 0.0, self.dxd)
            self.dxd_filtered = torch.where(mask_2d, 0.0, self.dxd_filtered)
            self.eef_dn_controller.x_c_dot = torch.where(mask_2d, 0.0, self.eef_dn_controller.x_c_dot)

        # --- 继续后续的标定与初始化 ---
        if is_global_reset:
            self.wrench_bias.zero_()
            for _ in range(10):
                self.step_physics_only()
                self.wrench_bias += self.xwrench_eef_left_raw
            self.wrench_bias /= 10.0
            self._refresh_wrench_clean_cache()

        g_pose = self.grasp_pose
        i_pose = self.insert_pose

        new_prev_pos_err_vec = g_pose[:, 0:3] - i_pose[:, 0:3]
        new_prev_pos_err = torch.norm(new_prev_pos_err_vec, dim=-1)
        q_g = g_pose[:, 3:7]
        q_i = i_pose[:, 3:7]
        cos_half_theta = torch.abs(torch.sum(q_g * q_i, dim=-1))
        new_prev_ori_err = 2.0 * torch.acos(torch.clamp(cos_half_theta, -1.0, 1.0))

        self.prev_pos_err_vec = torch.where(mask_2d, new_prev_pos_err_vec, self.prev_pos_err_vec)
        self.prev_pos_err = torch.where(env_mask, new_prev_pos_err, self.prev_pos_err)
        self.prev_ori_err = torch.where(env_mask, new_prev_ori_err, self.prev_ori_err)
        err_z_init = torch.abs(g_pose[:, 2] - i_pose[:, 2])
        self.prev_err_z = torch.where(env_mask, err_z_init, self.prev_err_z)

        initial_frame = self._get_single_frame()
        mask_3d = env_mask.view(-1, 1, 1) 
        initial_frame_expanded = initial_frame.unsqueeze(1).expand(-1, self.history_len, -1)
        self.obs_history = torch.where(mask_3d, initial_frame_expanded, self.obs_history)

        self.i_step = torch.where(env_mask, 0, self.i_step)

    def step_physics_only(self):
        """执行一个不含 RL 逻辑的纯物理控制步用于初始化"""
        self.target_joints_buf.copy_(self.arm_qpos)
        self.touch_ctrl(self.target_joints_buf, self.de_tensor, self.fd_tensor)
        self.physics_step()
        self._refresh_wrench_clean_cache()

    def step(self, action, if_change_k=True):
        is_numpy = isinstance(action, np.ndarray)
        if is_numpy:
            action = torch.tensor(action, dtype=torch.float32, device=device)

        if action.dim() == 1:
            action = action.unsqueeze(0)

        # ==========================================
        # 🌟 动作延迟模拟：历史队列偏移
        # ==========================================
        # 将历史动作向右平移 (抛弃最老的，腾出索引 0)
        if self.max_delay_steps > 0:
            self.action_history_shift_buf.copy_(self.action_history[:, :-1])
            self.action_history[:, 1:].copy_(self.action_history_shift_buf)
        # 把最新动作放入索引 0
        self.action_history[:, 0] = action 

        # 神级操作：利用 PyTorch 高级索引，极速提取每个环境对应的延迟动作！
        # 比如某个环境 delay_steps=2，它就会提取 2 步前的动作
        delayed_action = self.action_history[self.ik_batch_idx, self.delay_steps]

        # 解析延迟后的动作，替代原来的最新动作！
        dxd = delayed_action[:, 0:6]
        k = delayed_action[:, 6:12]

        self.dxd_filtered = self.alpha * dxd + (1 - self.alpha) * self.dxd_filtered
        ddxd = (self.dxd_filtered - self.dxd_prev) / self.timestep_control
        self.dxd_prev.copy_(self.dxd_filtered)

        # 🌟 修复 1：缓存滤波器的状态，防止“坏动量”残留
        self.prev_xd_buf.copy_(self.xd)
        self.prev_dxd_buf.copy_(self.dxd)
        self.prev_dxd_filtered_buf.copy_(self.dxd_filtered)
        self.prev_dxd_prev_buf.copy_(self.dxd_prev)
        self.prev_xc_buf.copy_(self.eef_dn_controller.x_c)
        self.prev_xc_dot_buf.copy_(self.eef_dn_controller.x_c_dot)
        self.prev_Kd_buf.copy_(self.eef_dn_controller.Kd)
        self.prev_Dd_buf.copy_(self.eef_dn_controller.Dd)

        prev_xd = self.prev_xd_buf
        prev_dxd = self.prev_dxd_buf
        prev_dxd_filtered = self.prev_dxd_filtered_buf
        prev_dxd_prev = self.prev_dxd_prev_buf
        prev_xc = self.prev_xc_buf
        prev_xc_dot = self.prev_xc_dot_buf
        prev_Kd = self.prev_Kd_buf
        prev_Dd = self.prev_Dd_buf

        self.xd = self.xd + self.dxd * self.timestep_control
        self.dxd = dxd

        # ==========================================
        # 🌟 F/T 传感器噪声污染
        # ==========================================
        # 1. 此时的 self.xwrench_clean 已经从底层继承了"有色噪声"和"漂移"，并且去除了初始重力 bias
        current_noisy_wrench = self.xwrench_clean

        # 2. 进行第二道重度低通滤波 (专供控制器维持物理稳定)
        self.ctrl_f_ext_filtered = self.ctrl_alpha * current_noisy_wrench + (1 - self.ctrl_alpha) * self.ctrl_f_ext_filtered

        m_diag = self.eef_dn_controller.Md
        k_safe = torch.clamp(k, min=1e-3)
        d_diag = 3.5 * torch.sqrt(m_diag * k_safe)

        if if_change_k:
            self.eef_dn_controller.Kd = k_safe
            self.eef_dn_controller.Dd = d_diag

        # 3. 导纳控制器吃经过极致平滑的数据
        xc = self.eef_dn_controller.forward(
            x_d=self.xd,
            F_ext=self.ctrl_f_ext_filtered,  # <--- 使用小脑专属平滑力
            x_d_dot=dxd,
            x_d_ddot=ddxd
        )

        pos_c = xc[:, 0:3]
        rotvec_c = xc[:, 3:6]
        quat_c = axisangle2quat(rotvec_c)
        pose_d = torch.cat([pos_c, quat_c], dim=-1)

        # 逆运动学求解
        nearest_q = self.ikine_analytical_left_torch(pose_d)
        ik_fail_mask = torch.all(nearest_q == self.arm_qpos[:, 0:6], dim=-1)

        mask_2d = ik_fail_mask.unsqueeze(-1)
        self.xd = torch.where(mask_2d, prev_xd, self.xd)
        self.dxd = torch.where(mask_2d, prev_dxd, self.dxd)
        
        # 🌟 修复 1 核心：回滚滤波器的速度记忆，彻底打破无限 IK 失败的死循环！
        self.dxd_filtered = torch.where(mask_2d, prev_dxd_filtered, self.dxd_filtered)
        self.dxd_prev = torch.where(mask_2d, prev_dxd_prev, self.dxd_prev)
        
        self.eef_dn_controller.x_c = torch.where(mask_2d, prev_xc, self.eef_dn_controller.x_c)
        self.eef_dn_controller.x_c_dot = torch.where(mask_2d, prev_xc_dot, self.eef_dn_controller.x_c_dot)
        self.eef_dn_controller.Kd = torch.where(mask_2d, prev_Kd, self.eef_dn_controller.Kd)
        self.eef_dn_controller.Dd = torch.where(mask_2d, prev_Dd, self.eef_dn_controller.Dd)

        q7 = self.arm_qpos[:, 6:7]
        target_joints = torch.cat([nearest_q, q7], dim=-1)

        # ==========================================
        # 【性能优化 1 延续】：直接使用缓存好的张量，0 内存分配
        # ==========================================
        self.touch_ctrl(target_joints, self.de_tensor, self.fd_tensor)

        self.physics_step()
        self._refresh_wrench_clean_cache()

        # ==========================================
        # 【性能优化 2 核心】：打破无限死亡重启循环！
        # 给夹爪 150 步 (1.5秒) 的宽限期去闭合和建立抓取力。
        # 如果一开始不握紧，力是 0，10 步宽限期会让你每 11 步死一次，极度拖慢 GPU！
        # ==========================================
        drop_fail_mask = (torch.mean(self.left_touch_force, dim=-1) < self.touch_threshold)

        # ==========================================
        # 历史观测堆叠：推入最新帧并剔除最老帧
        # ==========================================
        current_frame = self._get_single_frame()
        # 所有旧数据向左移一位 (t-4 <- t-3, t-3 <- t-2 ...)
        self.obs_history_shift_buf.copy_(self.obs_history[:, 1:])
        self.obs_history[:, :-1].copy_(self.obs_history_shift_buf)
        # 最新的一帧放到最右侧
        self.obs_history[:, -1] = current_frame

        # 直接获取展平后的 90 维历史向量
        next_obs = self.get_observation()
        
        reward, is_success, info = self.get_reward()

        # 提取当前的 pos_err 用于逃跑判定
        current_pos_err = torch.norm(self.grasp_pose[:, 0:3] - self.insert_pose[:, 0:3], dim=-1)
        
        # ==========================================
        # 【致胜补丁 2】：逃跑处决机制
        # 如果跑出孔洞半径 5 厘米以外，直接判定死亡！
        # ==========================================
        is_nan_mask = torch.isnan(current_pos_err)

        runaway_mask = current_pos_err > 0.15
        
        # 将 NaN 也纳入处决范围
        fail_mask = ik_fail_mask | drop_fail_mask | runaway_mask | is_nan_mask
        
        # 应用严厉惩罚
        reward = torch.where(fail_mask, self.penalty_tensor, reward)
        
        # 【新增】：强制清洗 Reward，防止 BatchedRewardScaling 的均值和方差崩溃
        reward = torch.nan_to_num(reward, nan=-50.0)

        is_success = is_success & (~fail_mask)

        info['ik_fail'] = ik_fail_mask
        info['drop_fail'] = drop_fail_mask
        info['runaway_fail'] = runaway_mask # 可以加个标记看看它是不是想逃跑

        self.i_step += 1
        time_limit_mask = (~(is_success | fail_mask)) & (self.i_step >= self.step_max - 1)
        done = is_success | fail_mask | time_limit_mask
        info['time_limit'] = time_limit_mask

        if is_numpy and self.num_envs == 1:
            info_single = {k: v.cpu().item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v
                           for k, v in info.items()}
            return next_obs.cpu().numpy().squeeze(), reward.cpu().item(), done.cpu().item(), info_single

        return next_obs, reward, done, info
    
    def _get_single_frame(self):
        """计算当前物理步的单帧 18 维特征 (带有严格的数值缩放)"""
        g_pose = self.xpose_left
        i_pose = self.insert_pose

        # 1. 基础误差计算与加噪
        true_pos_err = g_pose[:, 0:3] - i_pose[:, 0:3] 
        obs_pos_err = true_pos_err + self.obs_pos_noise
        
        rot_g = quat2mat(g_pose[:, 3:7])
        rot_i = quat2mat(i_pose[:, 3:7])
        rot_err = torch.bmm(rot_i.transpose(1, 2), rot_g)
        true_euler_err, _ = mat2eul(rot_err)
        obs_euler_err = true_euler_err + self.obs_ori_noise

        camera_jitter_pos = torch.empty((self.num_envs, 3), device=device).uniform_(-self.camera_jitter_pos, self.camera_jitter_pos)
        obs_pos_err += camera_jitter_pos

        camera_jitter_ori = torch.empty((self.num_envs, 3), device=device).uniform_(-self.camera_jitter_ori, self.camera_jitter_ori)
        obs_euler_err += camera_jitter_ori

        current_vel = self.eef_dn_controller.x_c_dot

        # 2. 获取原始力觉 (经过了第一道轻度硬件滤波的有色噪声)
        f_ext_noisy = self.xwrench_clean

        # ==========================================
        # 🌟 3. 执行归一化缩放 (将所有数值强压至 [-1, 1] 附近)
        # ==========================================
        obs_pos_err_scaled = obs_pos_err * self.scale_pos
        obs_euler_err_scaled = obs_euler_err * self.scale_ori
        current_vel_scaled = current_vel * self.scale_vel
        f_ext_scaled = f_ext_noisy * self.scale_wrench

        # 4. 拼接最终的单帧观测 (总维度: 3+3+6+6 = 18)
        single_obs = torch.cat([
            obs_pos_err_scaled, 
            obs_euler_err_scaled, 
            current_vel_scaled, 
            f_ext_scaled
        ], dim=-1)
        
        # 极小瑕疵护盾
        single_obs = torch.nan_to_num(single_obs, nan=0.0)
        
        # 🚨 绝对安全锁：切断任何超出 [-5.0, 5.0] 的极端离群值，彻底保护梯度
        single_obs = torch.clamp(single_obs, min=-5.0, max=5.0)
        
        return single_obs

    def get_observation(self):
        """返回展平的历史堆叠特征 [num_envs, 90] 喂给神经网络"""
        return self.obs_history.view(self.num_envs, -1)
    
    def get_reward(self):
        g_pose = self.grasp_pose
        i_pose = self.insert_pose

        # ==========================================
        # 1. 基础全局误差与姿态误差 (World Frame)
        # ==========================================
        pos_err_vec = g_pose[:, 0:3] - i_pose[:, 0:3]
        pos_err = torch.norm(pos_err_vec, dim=-1)
        curr_dist_xy = torch.norm(pos_err_vec[:, :2], dim=-1)
        prev_dist_xy = torch.norm(self.prev_pos_err_vec[:, :2], dim=-1)

        q_g = g_pose[:, 3:7]
        q_i = i_pose[:, 3:7]
        cos_half_theta = torch.abs(torch.sum(q_g * q_i, dim=-1))
        ori_err = 2.0 * torch.acos(torch.clamp(cos_half_theta, -1.0, 1.0))

        # ==========================================
        # 🌟 2. 将误差向量转换到虎钳的【局部坐标系】(Local Frame)
        # ==========================================
        # 将目标四元数转换为旋转矩阵 [num_envs, 3, 3]
        R_i = quat2mat(q_i) 
        
        # 将世界坐标系下的偏差，乘以目标旋转矩阵的转置(即逆矩阵)，得到局部偏差
        # delta_p_local = R_i^T * delta_p_world
        delta_p_local = torch.bmm(R_i.transpose(1, 2), pos_err_vec.unsqueeze(-1)).squeeze(-1)

        # 现在的 x, y, z 是绝对对齐虎钳物理几何的！
        err_x = torch.abs(delta_p_local[:, 0]) # 槽的贯通方向（前后）
        err_y = torch.abs(delta_p_local[:, 1]) # 虎钳的夹紧方向（左右）
        err_z = torch.abs(delta_p_local[:, 2]) # 插入深度方向（上下）

        # ==========================================
        # 3. 接触力惩罚
        # ==========================================
        force_norm = torch.abs(self.vise_touch)
        force_eef_norm = torch.norm(self.xwrench_clean, dim=-1)

        # 只对 XY 平面距离给位置引力，让策略先学会平面找孔，再由深度奖励处理 Z 轴插入。
        r_xy_progress = 200.0 * (prev_dist_xy - curr_dist_xy)
        r_ori_progress = 30.0 * (self.prev_ori_err - ori_err)

        # 动态接触力阈值 (越靠近洞口，允许的摩擦力越大)
        dynamic_force_threshold = 15.0 + 30.0 * torch.clamp(1.0 - (curr_dist_xy / 0.05), min=0.0, max=1.0)
        raw_force_penalty = -0.05 * torch.clamp(force_eef_norm - dynamic_force_threshold, min=0.0)

        # 盲搜阶段大幅放宽力惩罚，防止策略因为接触摩擦而学会“逃跑”。
        is_searching_blindly = (curr_dist_xy > 0.015).float()
        penalty_scale = 1.0 - 0.9 * is_searching_blindly
        r_force_penalty = penalty_scale * raw_force_penalty

        # ==========================================
        # 4. 成功判定与专属深度奖励
        # ==========================================
        is_deep_enough = err_z < 0.002 
        is_y_aligned = err_y < 0.003 
        is_x_in_slot = err_x < 0.003
        is_ori_correct = ori_err < 0.1

        is_success = is_deep_enough & is_y_aligned & is_x_in_slot & is_ori_correct
        r_success = is_success.float() * 300.0

        # 分阶段的 Z 轴奖励：
        # 1) 远离孔口时，给一个小系数的下压引导，补回原 3D 距离奖励里缺失的 z 向驱动力。
        # 2) 接近孔口且 XY 对齐后，继续使用大系数深度奖励，专门鼓励真正插入。
        is_far_z = err_z > 0.08
        r_z_approach = 100.0 * (self.prev_err_z - err_z) * is_far_z.float()

        # 🌟 强效诱导 (防刷分版)：
        # 只有降到 0.08m 以内才激活高增益深度奖励，防止它在空中靠 Z 向刷分。
        is_close_z = err_z < 0.08  # 可根据你虎钳的真实深度微调这个值
        r_depth_insert = 1000.0 * (self.prev_err_z - err_z) * (is_y_aligned & is_x_in_slot & is_close_z).float()
        r_depth_progress = r_z_approach + r_depth_insert

        # ==========================================
        # 5. 状态更新与奖励合并
        # ==========================================
        self.prev_err_z.copy_(err_z)
        self.prev_pos_err_vec.copy_(pos_err_vec)
        self.prev_pos_err.copy_(pos_err)
        self.prev_ori_err.copy_(ori_err)

        reward = r_xy_progress + r_ori_progress + r_force_penalty + r_success + self.r_step_tensor + r_depth_progress

        # 加上硬截断，防止单步优势爆炸
        reward = torch.clamp(reward, min=-100.0, max=400.0)

        info = {
            'is_success': is_success,
            'pos_err': pos_err,
            'dist_xy': curr_dist_xy,
            'ori_err': ori_err,
            'force_norm': force_norm,
            'penalty_scale': penalty_scale,
            'r_z_approach': r_z_approach,
            # 将 r_depth_progress 也加入监控面板，方便你观察它有没有被吃到
            'r_components': (self.r_step_tensor, r_xy_progress, r_ori_progress, r_force_penalty, r_depth_progress)
        }

        return reward, is_success, info
    
    @property
    def xwrench_clean(self):
        return self.xwrench_clean_cache
