import torch
import numpy as np
import mujoco_warp as mjw
from developsuit.envs.pibot_base_env.pibotenv_HF_warp import PiBotEnv, device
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


class EnvTcnHfRes(PiBotEnv):
    def __init__(self, num_envs=1, show_mode="no_show", config={}):
        self.config = config
        
        # ==========================================
        # 🌟 频率层级划分 (三层齿轮)
        # ==========================================
        self.admittance_dt = self.config.get('admittance_dt', 0.01)  # 100Hz 导纳控制器频率
        self.rl_dt = self.config.get('rl_dt', 0.05)          # 20Hz RL 策略下发频率
        self.rl_micro_steps = int(self.rl_dt / self.admittance_dt) # = 5 次插值循环
        
        # 将导纳频率传给底层，PiBotEnv 内会自行用 0.01/0.002 算出 5 次物理微步
        super().__init__(num_envs=num_envs, show_mode=show_mode, timestep_control=self.admittance_dt, config=self.config)

        self.history_len = self.config.get('history_len', 5)
        self.noise_v_linear = self.config.get("noise_v_linear", 0.005)
        self.noise_v_angular = self.config.get("noise_v_angular", 0.01)

        self.eef_dn_controller = CartesianAdmittanceControllerWarp(num_envs=num_envs, dt=self.admittance_dt)

        self.step_max = self.config.get('step_max', 500)

        # 状态张量
        self.xd = torch.zeros((num_envs, 6), device=device)
        self.dxd = torch.zeros((num_envs, 6), device=device)
        self.dxd_prev = torch.zeros((num_envs, 6), device=device)
        self.wrench_bias = torch.zeros((num_envs, 6), device=device)
        
        # 🌟 动作插值记忆缓存
        self.last_action_dxd = torch.zeros((num_envs, 6), device=device)
        self.last_action_k = torch.zeros((num_envs, 6), device=device)

        self.prev_pos_err = torch.zeros(num_envs, device=device)
        self.prev_pos_err_vec = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        self.prev_ori_err = torch.zeros(num_envs, device=device)
        self.i_step = torch.zeros(num_envs, dtype=torch.int32, device=device)

        self.if_touch = True
        self.de = 0.06
        self.fd_grp = 45.0
        self.touch_threshold = 1.0

        self.de_tensor = torch.full((self.num_envs,), self.de, dtype=torch.float32, device=device)
        self.fd_tensor = torch.full((self.num_envs,), self.fd_grp, dtype=torch.float32, device=device)

        # RL 维度
        self.kin_obs_dim = 12
        self.vel_obs_dim = 6
        self.force_obs_dim = 6
        self.base_single_obs_dim = self.kin_obs_dim + self.force_obs_dim
        self.res_base_action_obs_dim = 12
        self.res_core_obs_dim = self.vel_obs_dim + self.force_obs_dim
        self.res_single_obs_dim = self.res_core_obs_dim + self.res_base_action_obs_dim
        self.single_obs_dim = self.base_single_obs_dim
        self.full_obs_dim = self.base_single_obs_dim * self.history_len
        self.res_obs_dim = self.res_single_obs_dim * self.history_len
        self.obs_dim = self.full_obs_dim
        self.base_action_dim = 12
        self.res_action_dim = 6
        self.action_dim = self.base_action_dim
        self.obs_history = torch.zeros((self.num_envs, self.history_len, self.single_obs_dim), dtype=torch.float32, device=device)
        self.current_residual_action = torch.zeros((self.num_envs, self.res_action_dim), dtype=torch.float32, device=device)

        # 缩放系数
        self.scale_pos = torch.tensor(10.0, dtype=torch.float32, device=device)
        self.scale_ori = torch.tensor(10.0, dtype=torch.float32, device=device)
        self.scale_vel = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)
        self.scale_wrench = torch.tensor([1/50.0, 1/50.0, 1/50.0, 1/2.0, 1/2.0, 1/2.0], dtype=torch.float32, device=device)

        base_action_min = np.array([-0.05] * 6 + [100.0] * 6, dtype=np.float32)
        base_action_max = np.array([0.05] * 6 + [300.0] * 6, dtype=np.float32)
        self.base_action_range = (base_action_min, base_action_max)
        self.base_action_min_torch = torch.tensor(base_action_min, dtype=torch.float32, device=device)
        self.base_action_max_torch = torch.tensor(base_action_max, dtype=torch.float32, device=device)
        self.base_action_scale_torch = (self.base_action_max_torch - self.base_action_min_torch) / 2.0
        self.base_action_bias_torch = (self.base_action_max_torch + self.base_action_min_torch) / 2.0
        self.res_action_max = torch.tensor([0.02, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=torch.float32, device=device)

        self.penalty_tensor = torch.tensor(-300.0, dtype=torch.float32, device=device)
        self.r_step_tensor = torch.tensor(-0.25, dtype=torch.float32, device=device)
        self.prev_err_z = torch.zeros(num_envs, dtype=torch.float32, device=device)

        # 噪声参数
        self.obs_noise_range = config.get('obs_noise_range', 0) 
        self.camera_jitter_pos = config.get('camera_jitter_pos', 0)
        self.obs_ori_noise_range = config.get('obs_ori_noise_range', 0)
        self.camera_jitter_ori = config.get('camera_jitter_ori', 0)
        
        self.obs_ori_noise = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.obs_pos_noise = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.xwrench_clean_cache = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=device)
        self.new_noise_buf = torch.empty((self.num_envs, 3), dtype=torch.float32, device=device)
        self.new_ori_noise_buf = torch.empty((self.num_envs, 3), dtype=torch.float32, device=device)

        # 传感器低通滤波 (100Hz 专属)
        self.ctrl_alpha = self.config.get('ctrl_alpha', 0.12)
        self.ctrl_f_ext_filtered = torch.zeros((self.num_envs, 6), device=device)

        self.max_delay_steps = config.get('max_delay_steps', 0)
        self.action_history = torch.zeros((self.num_envs, self.max_delay_steps + 1, self.action_dim), device=device)
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.drop_fail_window = 5
        self.touch_fail_history = torch.zeros((self.num_envs, self.drop_fail_window), dtype=torch.bool, device=device)
        self.base_action_norm_history = torch.zeros(
            (self.num_envs, self.history_len, self.base_action_dim), dtype=torch.float32, device=device
        )

        # 回滚缓冲区
        self.target_joints_buf = torch.empty_like(self.arm_qpos)
        self.prev_xd_buf = torch.empty_like(self.xd)
        self.prev_dxd_prev_buf = torch.empty_like(self.dxd_prev)
        self.prev_xc_buf = torch.empty_like(self.eef_dn_controller.x_c)
        self.prev_xc_dot_buf = torch.empty_like(self.eef_dn_controller.x_c_dot)
        self.prev_Kd_buf = torch.empty_like(self.eef_dn_controller.Kd)
        self.prev_Dd_buf = torch.empty_like(self.eef_dn_controller.Dd)
        self.new_xd_buf = torch.empty((self.num_envs, 6), dtype=torch.float32, device=device)
        self.noise_dxd_buf = torch.empty((self.num_envs, 6), dtype=torch.float32, device=device)
        self.final_action_buf = torch.empty((self.num_envs, self.action_dim), dtype=torch.float32, device=device)
        self.pose_d_buf = torch.empty((self.num_envs, 7), dtype=torch.float32, device=device)
        self.target_joints_step_buf = torch.empty((self.num_envs, 7), dtype=torch.float32, device=device)
        self.accumulated_ik_fail_buf = torch.empty(self.num_envs, dtype=torch.bool, device=device)
        self.accumulated_drop_fail_buf = torch.empty(self.num_envs, dtype=torch.bool, device=device)
        self.noise_qvel_buf = torch.zeros((self.num_envs, self.mj_model.nv), dtype=torch.float32, device=device)
        self.eye6_batch = torch.eye(6, dtype=torch.float32, device=device).expand(self.num_envs, 6, 6)
        self.obs_history_shift_buf = torch.empty((self.num_envs, self.history_len - 1, self.single_obs_dim), dtype=torch.float32, device=device)
        self.action_history_shift_buf = torch.empty((self.num_envs, self.max_delay_steps, self.action_dim), dtype=torch.float32, device=device)
        self.touch_fail_history_shift_buf = torch.empty((self.num_envs, self.drop_fail_window - 1), dtype=torch.bool, device=device)
        self.base_action_norm_history_shift_buf = torch.empty(
            (self.num_envs, self.history_len - 1, self.base_action_dim), dtype=torch.float32, device=device
        )
        self.base_action_norm_buf = torch.empty((self.num_envs, self.base_action_dim), dtype=torch.float32, device=device)

        self.get_reward = torch.compile(self.get_reward)
        self._get_single_frame = torch.compile(self._get_single_frame)

    def _refresh_wrench_clean_cache(self):
        self.xwrench_clean_cache.copy_(self.wrench_bias)
        self.xwrench_clean_cache.sub_(self.xwrench_eef_left)

    def reset(self, if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False, env_mask=None):
        is_global_reset = env_mask is None
        if env_mask is None:
            env_mask = torch.ones(self.num_envs, dtype=torch.bool, device=device)

        mask_2d = env_mask.unsqueeze(-1)

        super().reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm, env_mask=env_mask)
        self._refresh_wrench_clean_cache()

        pos = self.xpose_left[:, 0:3]
        quat = self.xpose_left[:, 3:7]
        rotvec = quat2axisangle(quat)
        self.new_xd_buf[:, 0:3].copy_(pos)
        self.new_xd_buf[:, 3:6].copy_(rotvec)
        new_xd = self.new_xd_buf

        self.xd = torch.where(mask_2d, new_xd, self.xd)
        self.dxd_prev = torch.where(mask_2d, 0.0, self.dxd_prev)
        self.eef_dn_controller.x_c = torch.where(mask_2d, new_xd, self.eef_dn_controller.x_c)

        self.eef_dn_controller.Kd = torch.where(mask_2d, self.eef_dn_controller.default_Kd, self.eef_dn_controller.Kd)
        self.eef_dn_controller.Dd = torch.where(mask_2d, self.eef_dn_controller.default_Dd, self.eef_dn_controller.Dd)
        
        # 🌟 动作缓存清零
        self.last_action_dxd = torch.where(mask_2d, 0.0, self.last_action_dxd)
        self.last_action_k = torch.where(mask_2d, self.eef_dn_controller.default_Kd, self.last_action_k)

        new_noise = self.new_noise_buf.uniform_(-self.obs_noise_range, self.obs_noise_range)
        self.obs_pos_noise = torch.where(mask_2d, new_noise, self.obs_pos_noise)

        new_ori_noise = self.new_ori_noise_buf.uniform_(-self.obs_ori_noise_range, self.obs_ori_noise_range)
        self.obs_ori_noise = torch.where(mask_2d, new_ori_noise, self.obs_ori_noise)
        
        self.ctrl_f_ext_filtered = torch.where(mask_2d, self.xwrench_clean, self.ctrl_f_ext_filtered)

        new_delay = torch.randint(0, self.max_delay_steps + 1, (self.num_envs,), device=device)
        self.delay_steps = torch.where(env_mask, new_delay, self.delay_steps)

        mask_3d = mask_2d.unsqueeze(-1) 
        self.action_history = torch.where(mask_3d, 0.0, self.action_history)
        drop_mask_2d = env_mask.unsqueeze(-1)
        self.touch_fail_history = torch.where(drop_mask_2d, False, self.touch_fail_history)
        self.base_action_norm_history = torch.where(mask_3d, 0.0, self.base_action_norm_history)

        if self.noise_v_angular > 0.0 or self.noise_v_linear > 0.0:
            noise_linear = torch.empty((self.num_envs, 3), device=device).uniform_(-self.noise_v_linear, self.noise_v_linear)
            noise_angular = torch.empty((self.num_envs, 3), device=device).uniform_(-self.noise_v_angular, self.noise_v_angular)
            self.noise_dxd_buf[:, 0:3].copy_(noise_linear)
            self.noise_dxd_buf[:, 3:6].copy_(noise_angular)
            noise_dxd = self.noise_dxd_buf

            jac = self.left_site_jac
            jac_T = jac.transpose(1, 2)
            
            lambda_sq = 1e-4  
            A = torch.bmm(jac_T, jac) + lambda_sq * self.eye6_batch
            B = torch.bmm(jac_T, noise_dxd.unsqueeze(-1))
            
            noise_dq = torch.linalg.solve(A, B).squeeze(-1)
            noise_dq = torch.nan_to_num(noise_dq, nan=0.0)

            self.dxd = torch.where(mask_2d, noise_dxd, self.dxd)
            self.last_action_dxd = torch.where(mask_2d, noise_dxd, self.last_action_dxd)
            self.eef_dn_controller.x_c_dot = torch.where(mask_2d, noise_dxd, self.eef_dn_controller.x_c_dot)

            self.noise_qvel_buf.zero_()
            self.noise_qvel_buf[:, self.arm.joint_left_dof_adrs] = noise_dq
            self.qvel_torch[:] = torch.where(mask_2d, self.qvel_torch + self.noise_qvel_buf, self.qvel_torch)

            self.fast_forward()
        else:
            self.dxd = torch.where(mask_2d, 0.0, self.dxd)
            self.last_action_dxd = torch.where(mask_2d, 0.0, self.last_action_dxd)
            self.eef_dn_controller.x_c_dot = torch.where(mask_2d, 0.0, self.eef_dn_controller.x_c_dot)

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
        self.target_joints_buf.copy_(self.arm_qpos)
        self.touch_ctrl(self.target_joints_buf, self.de_tensor, self.fd_tensor)
        self.physics_step()
        self._refresh_wrench_clean_cache()

    def step(self, residual_action, base_action, if_change_k=True):
        """
        残差 RL 专属 step 函数。
        :param residual_action: 新网络输出的残差动作 [num_envs, 6] (纯速度)
        :param base_action: 冻结的 93% 仿真基准网络输出的宏观动作 [num_envs, 12] (速度+刚度)
        """
        if residual_action.dim() == 1:
            residual_action = residual_action.unsqueeze(0)
            base_action = base_action.unsqueeze(0)

        self.current_residual_action.copy_(residual_action[:, 0:self.res_action_dim])
        # ------------------------------------------
        # 🔗 动作融合与安全截断 (Action Bounding)
        # ------------------------------------------
        # 提取 12 维基准动作
        base_dxd = base_action[:, 0:6]
        base_k = base_action[:, 6:12]
        self.base_action_norm_buf.copy_(base_action)
        self.base_action_norm_buf.sub_(self.base_action_bias_torch.unsqueeze(0))
        self.base_action_norm_buf.div_(self.base_action_scale_torch.unsqueeze(0))
        self.base_action_norm_buf.clamp_(-1.0, 1.0)
        
        # 提取 6 维残差动作，并施加极其严苛的物理枷锁！
        # 残差网络只能在基准速度上做最大 ±0.005 m/s 的微调 (用于微观主动柔顺)
        res_dxd = residual_action[:, 0:6] * self.res_action_max
        

        # 融合：速度叠加，刚度直接全盘继承基准网络！
        dxd_target = torch.clamp(base_dxd + res_dxd, -0.05, 0.05)
        k_target = torch.clamp(base_k, 100.0, 300.0) # K 的控制权 100% 归基准网络
        
        # 拼合为最终的 12 维动作，准备下发给底层控制器
        self.final_action_buf[:, 0:6].copy_(dxd_target)
        self.final_action_buf[:, 6:12].copy_(k_target)
        final_action = self.final_action_buf

        # 1. 延迟模拟 (在 20Hz 级别处理历史队列)
        if self.max_delay_steps > 0:
            self.action_history_shift_buf.copy_(self.action_history[:, :-1])
            self.action_history[:, 1:].copy_(self.action_history_shift_buf)
        self.action_history[:, 0] = final_action 

        delayed_action = self.action_history[self.ik_batch_idx, self.delay_steps]
        dxd_target_delayed = delayed_action[:, 0:6]
        k_target_delayed = delayed_action[:, 6:12]

        # 2. 计算插值步长 (从上一帧到当前目标的差值切分)
        dxd_step = (dxd_target_delayed - self.last_action_dxd) / self.rl_micro_steps
        k_step = (k_target_delayed - self.last_action_k) / self.rl_micro_steps

        # 用于累计本回合 5 个微步内的失败掩码
        accumulated_ik_fail = self.accumulated_ik_fail_buf
        accumulated_drop_fail = self.accumulated_drop_fail_buf
        accumulated_ik_fail.zero_()
        accumulated_drop_fail.zero_()

        # ==========================================
        # 🌟 100Hz 导纳控制器插值执行循环 (恢复对 K 的平滑控制)
        # ==========================================
        for i in range(self.rl_micro_steps):
            # 获取当前插值点 (同时平滑插值 速度 和 K)
            interp_dxd = self.last_action_dxd + dxd_step * (i + 1)
            interp_k = self.last_action_k + k_step * (i + 1)

            # --- IK 失败保护：备份当前微步状态 ---
            self.prev_xd_buf.copy_(self.xd)
            self.prev_dxd_prev_buf.copy_(self.dxd_prev)
            self.prev_xc_buf.copy_(self.eef_dn_controller.x_c)
            self.prev_xc_dot_buf.copy_(self.eef_dn_controller.x_c_dot)
            self.prev_Kd_buf.copy_(self.eef_dn_controller.Kd)
            self.prev_Dd_buf.copy_(self.eef_dn_controller.Dd)

            # 更新目标位置
            ddxd = (interp_dxd - self.dxd_prev) / self.admittance_dt
            self.dxd_prev.copy_(interp_dxd)
            self.xd = self.xd + interp_dxd * self.admittance_dt

            # 100Hz 专属传感器低通滤波
            current_noisy_wrench = self.xwrench_clean
            self.ctrl_f_ext_filtered = self.ctrl_alpha * current_noisy_wrench + (1 - self.ctrl_alpha) * self.ctrl_f_ext_filtered

            # 🌟 更新导纳刚度和阻尼 (基准网络的灵魂在此注入！)
            m_diag = self.eef_dn_controller.Md
            k_safe = torch.clamp(interp_k, min=1e-3)
            # 强制维持临界阻尼比
            d_diag = 3.5 * torch.sqrt(m_diag * k_safe)

            if if_change_k:
                self.eef_dn_controller.Kd = k_safe
                self.eef_dn_controller.Dd = d_diag

            # 执行导纳运算
            xc = self.eef_dn_controller.forward(
                x_d=self.xd,
                F_ext=self.ctrl_f_ext_filtered,
                x_d_dot=interp_dxd,
                x_d_ddot=ddxd
            )

            pos_c = xc[:, 0:3]
            rotvec_c = xc[:, 3:6]
            quat_c = axisangle2quat(rotvec_c)
            self.pose_d_buf[:, 0:3].copy_(pos_c)
            self.pose_d_buf[:, 3:7].copy_(quat_c)
            pose_d = self.pose_d_buf

            # 解析逆运动学
            nearest_q = self.ikine_analytical_left_torch(pose_d)
            ik_fail_mask = torch.all(nearest_q == self.arm_qpos[:, 0:6], dim=-1)

            # --- IK 失败惩罚与回滚 ---
            mask_2d = ik_fail_mask.unsqueeze(-1)
            self.xd = torch.where(mask_2d, self.prev_xd_buf, self.xd)
            self.dxd_prev = torch.where(mask_2d, self.prev_dxd_prev_buf, self.dxd_prev)
            self.eef_dn_controller.x_c = torch.where(mask_2d, self.prev_xc_buf, self.eef_dn_controller.x_c)
            self.eef_dn_controller.x_c_dot = torch.where(mask_2d, self.prev_xc_dot_buf, self.eef_dn_controller.x_c_dot)
            self.eef_dn_controller.Kd = torch.where(mask_2d, self.prev_Kd_buf, self.eef_dn_controller.Kd)
            self.eef_dn_controller.Dd = torch.where(mask_2d, self.prev_Dd_buf, self.eef_dn_controller.Dd)

            q7 = self.arm_qpos[:, 6:7]
            self.target_joints_step_buf[:, 0:6].copy_(nearest_q)
            self.target_joints_step_buf[:, 6:7].copy_(q7)
            target_joints = self.target_joints_step_buf

            # 触发控制、物理引擎计算及力觉清理 (走 5 次 500Hz)
            self.touch_ctrl(target_joints, self.de_tensor, self.fd_tensor)
            self.physics_step()
            self._refresh_wrench_clean_cache()

            # 累计 20Hz 视窗内的报错标志位
            accumulated_ik_fail |= ik_fail_mask
            self.touch_fail_history_shift_buf.copy_(self.touch_fail_history[:, 1:])
            self.touch_fail_history[:, :-1].copy_(self.touch_fail_history_shift_buf)
            self.touch_fail_history[:, -1] = torch.mean(self.left_touch_force, dim=-1) < self.touch_threshold
            accumulated_drop_fail |= torch.all(self.touch_fail_history, dim=-1)

        # 3. 本回合插值结束，更新记忆
        self.last_action_dxd.copy_(dxd_target_delayed)
        self.last_action_k.copy_(k_target_delayed)
        self.dxd.copy_(dxd_target_delayed)  

        # 4. 20Hz 视觉观测刷新与 Reward 计算
        current_frame = self._get_single_frame()
        self.obs_history_shift_buf.copy_(self.obs_history[:, 1:])
        self.obs_history[:, :-1].copy_(self.obs_history_shift_buf)
        self.obs_history[:, -1] = current_frame
        self.base_action_norm_history_shift_buf.copy_(self.base_action_norm_history[:, 1:])
        self.base_action_norm_history[:, :-1].copy_(self.base_action_norm_history_shift_buf)
        self.base_action_norm_history[:, -1].copy_(self.base_action_norm_buf)

        # 🌟 获取非对称观测 (基准用全局，残差用局部)
        next_full_obs = self.get_observation()
        next_residual_obs = self.get_residual_observation()

        reward, is_success, info = self.get_reward()

        current_pos_err = torch.norm(self.grasp_pose[:, 0:3] - self.insert_pose[:, 0:3], dim=-1)
        is_nan_mask = torch.isnan(current_pos_err)
        runaway_mask = current_pos_err > 0.15
        
        fail_mask = accumulated_ik_fail | accumulated_drop_fail | runaway_mask | is_nan_mask
        
        reward = torch.where(fail_mask, self.penalty_tensor, reward)
        reward = torch.nan_to_num(reward, nan=-50.0)
        is_success = is_success & (~fail_mask)

        info['ik_fail'] = accumulated_ik_fail
        info['drop_fail'] = accumulated_drop_fail
        info['runaway_fail'] = runaway_mask
        info['full_obs'] = next_full_obs # 🌟 核心：把完整观测放进 info 里，供外层基准网络推理时调用

        self.i_step += 1
        time_limit_mask = (~(is_success | fail_mask)) & (self.i_step >= self.step_max - 1)
        done = is_success | fail_mask | time_limit_mask
        info['time_limit'] = time_limit_mask

        return next_residual_obs, reward, done, info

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

        camera_jitter_pos = torch.empty((self.num_envs, 3), device=device).uniform_(
            -self.camera_jitter_pos, self.camera_jitter_pos
        )
        obs_pos_err += camera_jitter_pos

        camera_jitter_ori = torch.empty((self.num_envs, 3), device=device).uniform_(
            -self.camera_jitter_ori, self.camera_jitter_ori
        )
        obs_euler_err += camera_jitter_ori

        current_vel = self.eef_dn_controller.x_c_dot

        # 2. 获取原始力觉 (经过了第一道轻度硬件滤波的有色噪声)
        f_ext_noisy = self.xwrench_clean

        # 3. 执行归一化缩放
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

        single_obs = torch.nan_to_num(single_obs, nan=0.0)
        single_obs = torch.clamp(single_obs, min=-5.0, max=5.0)
        return single_obs

    # ==========================================
    # 🌟 核心修改 2：剥夺残差网络的上帝视角
    # ==========================================
    def get_residual_observation(self):
        """
        残差网络专属观测提取器。
        在 _get_single_frame 中，特征拼接顺序是：
        [pos_err(3), euler_err(3), current_vel(6), f_ext(6)] = 18维
        残差策略只使用后 12 维局部观测，再拼上归一化后的 base_action(12)。
        """
        res_obs_history = torch.cat(
            [self.obs_history[:, :, 6:18], self.base_action_norm_history],
            dim=-1
        )
        return res_obs_history.reshape(self.num_envs, -1)
    
    # get_observation() 保持原样，用于喂给基准网络
    def get_observation(self):
        return self.obs_history.reshape(self.num_envs, -1)
    
    def get_reward(self):
        g_pose = self.grasp_pose
        i_pose = self.insert_pose

        # ==========================================
        # 1. 基础误差计算 (仅用于状态判定，不用于给残差网络直接打分)
        # ==========================================
        pos_err_vec = g_pose[:, 0:3] - i_pose[:, 0:3]
        curr_dist_xy = torch.norm(pos_err_vec[:, :2], dim=-1)

        q_g = g_pose[:, 3:7]
        q_i = i_pose[:, 3:7]
        cos_half_theta = torch.abs(torch.sum(q_g * q_i, dim=-1))
        ori_err = 2.0 * torch.acos(torch.clamp(cos_half_theta, -1.0, 1.0))

        R_i = quat2mat(q_i) 
        delta_p_local = torch.bmm(R_i.transpose(1, 2), pos_err_vec.unsqueeze(-1)).squeeze(-1)

        err_x = torch.abs(delta_p_local[:, 0]) 
        err_y = torch.abs(delta_p_local[:, 1]) 
        err_z = torch.abs(delta_p_local[:, 2]) 

        is_tilting_too_much = (ori_err > 0.08).float()
        r_tilt_penalty = -5.0 * is_tilting_too_much

        # ==========================================
        # 🌟 2. 触觉痛觉网络 (残差核心)
        # ==========================================
        force_eef_norm = torch.norm(self.xwrench_clean, dim=-1)

        # 接触力惩罚 (作为最后一道防线)
        dynamic_force_threshold = 15.0 + 30.0 * torch.clamp(1.0 - (curr_dist_xy / 0.05), min=0.0, max=1.0)
        raw_force_penalty = -0.02 * torch.clamp(force_eef_norm - dynamic_force_threshold, min=0.0)
        is_searching_blindly = (curr_dist_xy > 0.015).float()
        r_force_penalty = (1.0 - 0.9 * is_searching_blindly) * raw_force_penalty

        # 机械功惩罚 (主动柔顺导师)
        f_ext = self.xwrench_clean[:, 0:3]
        v_cmd = self.dxd[:, 0:3] 
        directional_work = -torch.sum(f_ext * v_cmd, dim=-1)
        r_work_penalty = -3.0 * torch.clamp(directional_work - 0.5, min=0.0)

        # 动作正则化 (专治搭便车和多动症)
        r_action_penalty = -0.1 * torch.sum(torch.square(self.current_residual_action[:, 0:6]), dim=-1)

        # ==========================================
        # 🌟 3. 微观结果导向 (盲人摸象的爽感反馈)
        # ==========================================
        # 成功判定
        is_deep_enough = err_z < 0.002 
        is_y_aligned = err_y < 0.003 
        is_x_in_slot = err_x < 0.003
        is_ori_correct = ori_err < 0.1
        is_success = is_deep_enough & is_y_aligned & is_x_in_slot & is_ori_correct
        r_success = is_success.float() * 300.0

        # 倒角内的“吸入感”深度奖励 (非常关键！)
        is_in_chamfer = (err_x < 0.015) & (err_y < 0.015)
        is_close_z = err_z < 0.08 
        # 当它顺着力卸劲儿，导致深度下降时，给予暴击奖励
        r_depth_insert = 1000.0 * (self.prev_err_z - err_z) * (is_in_chamfer & is_close_z).float()
        r_ori_correction = 100.0 * (self.prev_ori_err - ori_err) * (is_in_chamfer & is_close_z).float()

        # 反卡死电击
        current_vel_norm = torch.norm(self.eef_dn_controller.x_c_dot[:, 0:3], dim=-1)
        is_stuck = (err_z > 0.04) & (current_vel_norm < 0.005)
        r_stuck_penalty = -5.0 * is_stuck.float()

        # ==========================================
        # 4. 状态更新与最终结算
        # ==========================================
        self.prev_err_z.copy_(err_z)
        self.prev_pos_err_vec.copy_(pos_err_vec) # 尽管不给分，依然维护状态供逻辑判断
        self.prev_ori_err.copy_(ori_err)

        # 彻底抛弃了 r_xy_progress, r_ori_progress, r_z_approach
        reward = (r_force_penalty + r_work_penalty + r_action_penalty + r_ori_correction + r_tilt_penalty + 
                  r_success + self.r_step_tensor + r_depth_insert + r_stuck_penalty)

        reward = torch.clamp(reward, min=-100.0, max=400.0)

        info = {
            'is_success': is_success,
            'pos_err': torch.norm(pos_err_vec, dim=-1),
            'force_norm': force_eef_norm,
            'r_components': (self.r_step_tensor, r_force_penalty, r_work_penalty, r_action_penalty, r_depth_insert)
        }

        return reward, is_success, info
    
    @property
    def xwrench_clean(self):
        return self.xwrench_clean_cache
