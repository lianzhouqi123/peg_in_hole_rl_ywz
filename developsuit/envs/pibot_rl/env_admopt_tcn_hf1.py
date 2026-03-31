from collections import deque
import numpy as np
from developsuit.envs.pibot_base_env.pibotenv_HF import PiBotEnv
from developsuit.utils.transform_utils import axisangle2quat, mat2eul, quat2axisangle, quat2mat
import torch
from torch.optim import Adam


class TorchAdmittanceOptimizer:
    """
    单环境纯 PyTorch 版在线导纳优化器 (零 scipy 依赖)。
    利用 PyTorch Autograd 进行极速投影梯度下降 (PGD)，完美契合论文逻辑。
    """
    def __init__(
        self,
        dt,
        buffer_size=10,
        weight_w=0.2,            # 权重调小，优先压制弹跳震荡
        opt_dim=12,
        bounds_kd=(0.2, 1.5),    # 放开下限，允许极致卸力
        bounds_m=(0.8, 1.2),
        device="cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.dt = float(dt)
        self.buffer_size = int(buffer_size)
        self.weight_w = float(weight_w)
        self.opt_dim = int(opt_dim)
        self.bounds_kd = bounds_kd
        self.bounds_m = bounds_m
        self.device = torch.device(device)

        self.force_buffer = np.zeros((self.buffer_size, 6), dtype=np.float32)
        self.err_buffer = np.zeros((self.buffer_size, 6), dtype=np.float32)
        self.err_dot_buffer = np.zeros((self.buffer_size, 6), dtype=np.float32)
        self.current_idx = 0
        self.is_buffer_full = False

    def reset_buffer(self):
        self.current_idx = 0
        self.is_buffer_full = False
        self.force_buffer.fill(0.0)
        self.err_buffer.fill(0.0)
        self.err_dot_buffer.fill(0.0)

    def update_force_buffer(self, f_ext_clean, e, e_dot):
        idx = self.current_idx % self.buffer_size
        self.force_buffer[idx] = np.asarray(f_ext_clean, dtype=np.float32)
        self.err_buffer[idx] = np.asarray(e, dtype=np.float32)
        self.err_dot_buffer[idx] = np.asarray(e_dot, dtype=np.float32)

        self.current_idx += 1
        if self.current_idx >= self.buffer_size:
            self.is_buffer_full = True

    def optimize_parameters(self, m_inv_base, k_base, d_base, epochs=5, lr=0.05):
        if not self.is_buffer_full:
            return np.ones(6, dtype=np.float32), np.ones(6, dtype=np.float32), np.ones(6, dtype=np.float32)

        # 1. 提取基准参数 -> GPU
        m_inv_t = torch.tensor(m_inv_base, dtype=torch.float32, device=self.device)
        k_t = torch.tensor(k_base, dtype=torch.float32, device=self.device)
        d_t = torch.tensor(d_base, dtype=torch.float32, device=self.device)

        # 2. 整理时间序列
        start_idx = self.current_idx % self.buffer_size
        f_history = torch.tensor(np.roll(self.force_buffer, -start_idx, axis=0), dtype=torch.float32, device=self.device)
        e_init = torch.tensor(self.err_buffer[start_idx], dtype=torch.float32, device=self.device)
        e_dot_init = torch.tensor(self.err_dot_buffer[start_idx], dtype=torch.float32, device=self.device)

        # 3. 初始化可学习缩放系数
        s_m = torch.ones(6, dtype=torch.float32, device=self.device, requires_grad=(self.opt_dim >= 18))
        s_k = torch.ones(6, dtype=torch.float32, device=self.device, requires_grad=(self.opt_dim >= 6))
        s_d = torch.ones(6, dtype=torch.float32, device=self.device, requires_grad=(self.opt_dim >= 12))

        params = []
        if self.opt_dim >= 18: params.append(s_m)
        if self.opt_dim >= 6: params.append(s_k)
        if self.opt_dim >= 12: params.append(s_d)
        
        if not params:
            return np.ones(6), np.ones(6), np.ones(6)

        optimizer = Adam(params, lr=lr)

        # 4. PGD 循环
        for _ in range(epochs):
            optimizer.zero_grad()

            m_inv = m_inv_t * s_m
            k = k_t * s_k
            d = d_t * s_d

            coef_k = m_inv * k
            coef_d = m_inv * d

            e_curr = e_init.clone()
            e_dot_curr = e_dot_init.clone()
            cost = torch.tensor(0.0, device=self.device)

            for i in range(self.buffer_size):
                e_ddot = m_inv * f_history[i] - coef_d * e_dot_curr - coef_k * e_curr
                e_dot_curr = e_dot_curr + e_ddot * self.dt
                e_curr = e_curr + e_dot_curr * self.dt

                t = (i + 1) * self.dt
                step_cost = t * (self.weight_w * torch.norm(e_curr) + (1.0 - self.weight_w) * torch.norm(e_dot_curr))
                cost = cost + step_cost

            cost.backward()
            optimizer.step()

            # 参数截断 (正定性与边界安全)
            with torch.no_grad():
                if self.opt_dim >= 18: s_m.clamp_(self.bounds_m[0], self.bounds_m[1])
                if self.opt_dim >= 6:  s_k.clamp_(self.bounds_kd[0], self.bounds_kd[1])
                if self.opt_dim >= 12: s_d.clamp_(self.bounds_kd[0], self.bounds_kd[1])

        return s_m.detach().cpu().numpy(), s_k.detach().cpu().numpy(), s_d.detach().cpu().numpy()


class CartesianAdmittanceController:
    """Numpy version of the Cartesian admittance controller used by the Warp env."""

    def __init__(
        self,
        md=np.diag([3.0, 3.0, 3.0, 2.0, 2.0, 2.0]),
        dd=np.diag([300.0, 300.0, 300.0, 250.0, 250.0, 250.0]),
        kd=np.diag([200.0, 200.0, 200.0, 200.0, 200.0, 200.0]),
        dt=0.01,
    ):
        self.Md = md.astype(np.float32, copy=True)
        self.Md_inv = np.linalg.inv(self.Md)
        self.Dd = dd.astype(np.float32, copy=True)
        self.Kd = kd.astype(np.float32, copy=True)
        self.dt = dt
        self.x_c = np.zeros(6, dtype=np.float32)
        self.x_c_dot = np.zeros(6, dtype=np.float32)

    def forward(self, x_d, F_ext, x_d_dot=None, x_d_ddot=None):
        x_d = np.asarray(x_d, dtype=np.float32).reshape(-1)
        F_ext = np.asarray(F_ext, dtype=np.float32).reshape(-1)
        x_d_dot = np.zeros(6, dtype=np.float32) if x_d_dot is None else np.asarray(x_d_dot, dtype=np.float32).reshape(-1)
        x_d_ddot = np.zeros(6, dtype=np.float32) if x_d_ddot is None else np.asarray(x_d_ddot, dtype=np.float32).reshape(-1)

        e = self.x_c - x_d
        de = self.x_c_dot - x_d_dot
        dde = self.Md_inv @ (F_ext - self.Dd @ de - self.Kd @ e)
        ddxc = x_d_ddot + dde

        self.x_c_dot += ddxc * self.dt
        self.x_c_dot[0:3] = np.clip(self.x_c_dot[0:3], -0.5, 0.5)
        self.x_c_dot[3:6] = np.clip(self.x_c_dot[3:6], -1.0, 1.0)
        self.x_c += self.x_c_dot * self.dt
        return self.x_c.copy()

    def reset(self):
        self.x_c.fill(0.0)
        self.x_c_dot.fill(0.0)


class Env(PiBotEnv):
    def __init__(self, show_mode="no_show", timestep_control=0.01, step_max=500, config={}):
        self.config = config

        self.admittance_dt = self.config.get("admittance_dt", timestep_control)
        self.rl_dt = self.config.get("rl_dt", 0.05)
        self.rl_micro_steps = int(self.rl_dt / self.admittance_dt)
        if self.rl_micro_steps <= 0:
            raise ValueError("rl_dt / admittance_dt 必须大于 0")

        super().__init__(show_mode=show_mode, timestep_control=self.admittance_dt, config=config)

        self.history_len = self.config.get("history_len", 5)
        self.noise_v_linear = self.config.get("noise_v_linear", 0.005)
        self.noise_v_angular = self.config.get("noise_v_angular", 0.01)

        self.eef_dn_controller = CartesianAdmittanceController(dt=self.admittance_dt)

        self.step_max = self.config.get("step_max", step_max)

        self.xd = np.zeros(6, dtype=np.float32)
        self.dxd = np.zeros(6, dtype=np.float32)
        self.dxd_prev = np.zeros(6, dtype=np.float32)
        self.wrench_bias = np.zeros(6, dtype=np.float32)

        self.default_kd = np.array([200.0, 200.0, 200.0, 200.0, 200.0, 200.0], dtype=np.float32)
        self.default_dd = np.array([300.0, 300.0, 300.0, 250.0, 250.0, 250.0], dtype=np.float32)
        self.last_action_dxd = np.zeros(6, dtype=np.float32)
        self.last_action_k = self.default_kd.copy()

        self.prev_pos_err = 0.0
        self.prev_pos_err_vec = np.zeros(3, dtype=np.float32)
        self.prev_ori_err = 0.0
        self.i_step = 0

        self.if_touch = True
        self.de = 0.06
        self.fd_grp = 45.0
        self.touch_threshold = 5.0

        self.kin_obs_dim = 12
        self.force_obs_dim = 6
        self.single_obs_dim = self.kin_obs_dim + self.force_obs_dim
        self.obs_dim = self.single_obs_dim * self.history_len
        self.action_dim = 12
        self.obs_history = deque(maxlen=self.history_len)

        action_min = np.array([-0.05] * 6 + [100.0] * 6, dtype=np.float32)
        action_max = np.array([0.05] * 6 + [300.0] * 6, dtype=np.float32)
        self.action_range = (action_min, action_max)

        self.scale_pos = 10.0
        self.scale_ori = 10.0
        self.scale_vel = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.scale_wrench = np.array([1 / 50.0, 1 / 50.0, 1 / 50.0, 1 / 2.0, 1 / 2.0, 1 / 2.0], dtype=np.float32)

        self.penalty_reward = -300.0
        self.r_step = -0.25
        self.prev_err_z = 0.0

        self.obs_noise_range = self.config.get("obs_noise_range", 0.0)
        self.camera_jitter_pos = self.config.get("camera_jitter_pos", 0.0)
        self.obs_ori_noise_range = self.config.get("obs_ori_noise_range", 0.0)
        self.camera_jitter_ori = self.config.get("camera_jitter_ori", 0.0)
        self.obs_pos_noise = np.zeros(3, dtype=np.float32)
        self.obs_ori_noise = np.zeros(3, dtype=np.float32)

        self.ctrl_alpha = self.config.get("ctrl_alpha", 0.12)
        self.ctrl_f_ext_filtered = np.zeros(6, dtype=np.float32)

        self.max_delay_steps = self.config.get("max_delay_steps", 0)
        self.action_history = np.zeros((self.max_delay_steps + 1, self.action_dim), dtype=np.float32)
        self.delay_steps = 0

        # ==========================================
        # 🌟 新增：挂载 100Hz 专属在线优化器
        # ==========================================
        self.use_admittance_opt = self.config.get("use_admittance_opt", True)
        self.opt_buffer_size = self.config.get("admopt_buffer_size", 10)
        self.opt_weight_w = self.config.get("admopt_weight_w", 0.2)
        self.opt_dim = self.config.get("admopt_opt_dim", 12)
        self.opt_bounds_kd = self.config.get("admopt_bounds_kd", (0.2, 1.5))
        self.opt_bounds_m = self.config.get("admopt_bounds_m", (0.8, 1.2))
        self.opt_device = self.config.get(
            "admopt_device",
            "cuda" if torch.cuda.is_available() else "cpu",
        )
        self.opt_force_threshold = self.config.get("admopt_force_threshold", 1.0)
        self.opt_update_interval = self.config.get("admopt_update_interval", 10)
        self.opt_epochs = self.config.get("admopt_epochs", 5)
        self.opt_lr = self.config.get("admopt_lr", 0.05)
        self.opt_ema_keep = self.config.get("admopt_ema_keep", 0.8)

        self.optimizer = TorchAdmittanceOptimizer(
            dt=self.admittance_dt,
            buffer_size=self.opt_buffer_size,
            weight_w=self.opt_weight_w,
            opt_dim=self.opt_dim,
            bounds_kd=self.opt_bounds_kd,
            bounds_m=self.opt_bounds_m,
            device=self.opt_device,
        )
        self.opt_counter = 0
        self.current_scale_k = np.ones(6, dtype=np.float32)
        self.current_scale_d = np.ones(6, dtype=np.float32)

    def reset(self, if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False):
        noise_v_linear = self.noise_v_linear
        noise_v_angular = self.noise_v_angular
        self.noise_v_linear = 0.0
        self.noise_v_angular = 0.0
        try:
            super().reset(
                if_reset_data=if_reset_data,
                if_vise_open_rdm=if_vise_open_rdm,
                if_vise_base_rdm=if_vise_base_rdm,
            )
        finally:
            self.noise_v_linear = noise_v_linear
            self.noise_v_angular = noise_v_angular

        current_pose = self.xpose_left[0]
        pos = current_pose[0:3]
        quat = current_pose[3:7]
        rotvec = quat2axisangle(quat).astype(np.float32, copy=False)
        self.xd = np.concatenate([pos, rotvec]).astype(np.float32, copy=False)

        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)
        self.eef_dn_controller.reset()
        self.eef_dn_controller.x_c = self.xd.copy()
        self.eef_dn_controller.Kd = np.diag(self.default_kd)
        self.eef_dn_controller.Dd = np.diag(self.default_dd)

        self.last_action_dxd.fill(0.0)
        self.last_action_k = self.default_kd.copy()
        self.opt_counter = 0
        self.current_scale_k.fill(1.0)
        self.current_scale_d.fill(1.0)
        if self.optimizer is not None:
            self.optimizer.reset_buffer()

        self.obs_pos_noise = np.random.uniform(-self.obs_noise_range, self.obs_noise_range, size=3).astype(np.float32)
        self.obs_ori_noise = np.random.uniform(-self.obs_ori_noise_range, self.obs_ori_noise_range, size=3).astype(np.float32)
        self.ctrl_f_ext_filtered = self.xwrench_clean.copy()
        self.delay_steps = np.random.randint(0, self.max_delay_steps + 1)
        self.action_history.fill(0.0)

        if self.noise_v_angular > 0.0 or self.noise_v_linear > 0.0:
            noise_linear = np.random.uniform(-self.noise_v_linear, self.noise_v_linear, size=3)
            noise_angular = np.random.uniform(-self.noise_v_angular, self.noise_v_angular, size=3)
            noise_dxd = np.concatenate([noise_linear, noise_angular]).astype(np.float32)

            jac = self.left_site_jac
            jac_t = jac.T
            lambda_sq = 1e-4
            A = jac_t @ jac + lambda_sq * np.eye(6, dtype=np.float32)
            B = jac_t @ noise_dxd
            noise_dq = np.linalg.solve(A, B)
            noise_dq = np.nan_to_num(noise_dq, nan=0.0).astype(np.float32, copy=False)

            self.dxd = noise_dxd.copy()
            self.last_action_dxd = noise_dxd.copy()
            self.eef_dn_controller.x_c_dot = noise_dxd.copy()

            current_qvel_left = np.asarray(self.physics.bind(self.arm.joint_lefts).qvel).reshape(-1)
            self.physics.bind(self.arm.joint_lefts).qvel[:] = current_qvel_left + noise_dq
            self.fast_forward()
        else:
            self.dxd.fill(0.0)
            self.last_action_dxd.fill(0.0)
            self.eef_dn_controller.x_c_dot.fill(0.0)

        self.wrench_bias.fill(0.0)
        for _ in range(10):
            self.step_physics_only()
            self.wrench_bias += self.xwrench_eef_left_raw.copy()
        self.wrench_bias /= 10.0

        g_pose = self.grasp_pose
        i_pose = self.insert_pose
        self.prev_pos_err_vec = (g_pose[0:3] - i_pose[0:3]).astype(np.float32, copy=False)
        self.prev_pos_err = float(np.linalg.norm(self.prev_pos_err_vec))

        q_g = g_pose[3:7]
        q_i = i_pose[3:7]
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        self.prev_ori_err = float(2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0)))
        self.prev_err_z = float(np.abs(g_pose[2] - i_pose[2]))

        initial_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(initial_frame.copy())

        self.i_step = 0

    def step_physics_only(self):
        target_joints = self.arm_qpos.copy()
        self.ctrl_touch(target_joints, self.de, self.fd_grp)
        self.physics_step()

    def step(self, action, if_change_k=True):
        action = np.asarray(action, dtype=np.float32)
        if action.ndim > 1:
            action = action.reshape(-1)
        else:
            action = action.copy()

        if self.max_delay_steps > 0:
            self.action_history[1:] = self.action_history[:-1].copy()
        self.action_history[0] = action

        delayed_action = self.action_history[self.delay_steps]
        dxd_target = delayed_action[0:6]
        k_target = delayed_action[6:12]

        dxd_step = (dxd_target - self.last_action_dxd) / self.rl_micro_steps
        k_step = (k_target - self.last_action_k) / self.rl_micro_steps

        accumulated_ik_fail = False
        accumulated_drop_fail = False

        for i in range(self.rl_micro_steps):
            interp_dxd = self.last_action_dxd + dxd_step * (i + 1)
            interp_k = self.last_action_k + k_step * (i + 1)

            prev_xd = self.xd.copy()
            prev_dxd_prev = self.dxd_prev.copy()
            prev_xc = self.eef_dn_controller.x_c.copy()
            prev_xc_dot = self.eef_dn_controller.x_c_dot.copy()
            prev_kd = self.eef_dn_controller.Kd.copy()
            prev_dd = self.eef_dn_controller.Dd.copy()

            ddxd = (interp_dxd - self.dxd_prev) / self.admittance_dt
            self.dxd_prev = interp_dxd.copy()
            self.xd = self.xd + interp_dxd * self.admittance_dt

            current_noisy_wrench = self.xwrench_clean
            self.ctrl_f_ext_filtered = (
                self.ctrl_alpha * current_noisy_wrench
                + (1.0 - self.ctrl_alpha) * self.ctrl_f_ext_filtered
            )

            # ==========================================
            # 🌟 100Hz 内环：实时更新优化器
            # ==========================================
            # 1. 提取当前误差和受力
            e_err = self.eef_dn_controller.x_c - self.xd
            edot_err = self.eef_dn_controller.x_c_dot - interp_dxd
            f_ext_np = self.ctrl_f_ext_filtered.copy()

            # 2. 如果受力大于阈值，喂给小脑缓存；否则重置
            if self.use_admittance_opt and (self.optimizer is not None) and (np.linalg.norm(f_ext_np[0:3]) > self.opt_force_threshold):
                self.optimizer.update_force_buffer(f_ext_np, e_err, edot_err)
            else:
                if self.optimizer is not None:
                    self.optimizer.reset_buffer()
                self.current_scale_k.fill(1.0)
                self.current_scale_d.fill(1.0)

            # 3. 每若干个物理步，触发一次极速在线优化
            self.opt_counter += 1
            if (
                self.use_admittance_opt
                and (self.optimizer is not None)
                and (self.opt_update_interval > 0)
                and (self.opt_counter % self.opt_update_interval == 0)
                and self.optimizer.is_buffer_full
            ):
                base_m_inv = np.diag(self.eef_dn_controller.Md_inv)
                base_k = np.maximum(k_target, 1e-3)
                base_d = 3.5 * np.sqrt(np.diag(self.eef_dn_controller.Md) * base_k)

                _, new_scale_k, new_scale_d = self.optimizer.optimize_parameters(
                    base_m_inv,
                    base_k,
                    base_d,
                    epochs=self.opt_epochs,
                    lr=self.opt_lr,
                )
                
                # EMA 平滑缩放系数
                opt_blend = 1.0 - self.opt_ema_keep
                self.current_scale_k = self.opt_ema_keep * self.current_scale_k + opt_blend * new_scale_k
                self.current_scale_d = self.opt_ema_keep * self.current_scale_d + opt_blend * new_scale_d

            # ==========================================
            # 融合宏观策略与局部优化结果
            # ==========================================
            m_diag = np.diag(self.eef_dn_controller.Md)
            
            # Policy插值K * Optimizer缩放K
            k_safe = np.maximum(interp_k * self.current_scale_k, 1e-3)
            d_safe = 3.5 * np.sqrt(m_diag * k_safe) * self.current_scale_d

            if if_change_k:
                self.eef_dn_controller.Kd = np.diag(k_safe)
                self.eef_dn_controller.Dd = np.diag(d_safe)

            xc = self.eef_dn_controller.forward(
                x_d=self.xd,
                F_ext=self.ctrl_f_ext_filtered,
                x_d_dot=interp_dxd,
                x_d_ddot=ddxd,
            )

            pos_c = xc[0:3]
            rotvec_c = xc[3:6]
            quat_c = axisangle2quat(rotvec_c)
            pose_d = np.concatenate([pos_c, quat_c]).astype(np.float32, copy=False)

            nearest_q = self.ikine_analytical_left(pose_d)
            ik_fail = nearest_q is None

            if ik_fail:
                self.xd = prev_xd
                self.dxd_prev = prev_dxd_prev
                self.eef_dn_controller.x_c = prev_xc
                self.eef_dn_controller.x_c_dot = prev_xc_dot
                self.eef_dn_controller.Kd = prev_kd
                self.eef_dn_controller.Dd = prev_dd
                nearest_q = self.arm_qpos[0:6].copy()

            q7 = self.arm_qpos[6:7].copy()
            target_joints = np.concatenate([nearest_q, q7]).astype(np.float32, copy=False)
            self.ctrl_touch(target_joints, self.de, self.fd_grp)
            self.physics_step()

            accumulated_ik_fail = accumulated_ik_fail or ik_fail
            accumulated_drop_fail = accumulated_drop_fail or (np.mean(self.left_touch_force) < self.touch_threshold)

        self.last_action_dxd = dxd_target.copy()
        self.last_action_k = k_target.copy()
        self.dxd = dxd_target.copy()

        current_frame = self._get_single_frame()
        self.obs_history.append(current_frame.copy())

        next_obs = self.get_observation()
        reward, is_success, info = self.get_reward()

        current_pos_err = np.linalg.norm(self.grasp_pose[0:3] - self.insert_pose[0:3])
        is_nan = np.isnan(current_pos_err)
        runaway_fail = current_pos_err > 0.15
        fail = accumulated_ik_fail or accumulated_drop_fail or runaway_fail or is_nan

        if fail:
            reward = self.penalty_reward

        reward = float(np.nan_to_num(reward, nan=self.penalty_reward))
        is_success = bool(is_success and (not fail))

        info["ik_fail"] = accumulated_ik_fail
        info["drop_fail"] = accumulated_drop_fail
        info["runaway_fail"] = runaway_fail
        info["time_limit"] = False
        info["use_admittance_opt"] = self.use_admittance_opt
        info["k_scale"] = self.current_scale_k.copy()
        info["d_scale"] = self.current_scale_d.copy()
        info["applied_k"] = np.diag(self.eef_dn_controller.Kd).astype(np.float32, copy=True)
        info["applied_d"] = np.diag(self.eef_dn_controller.Dd).astype(np.float32, copy=True)

        self.i_step += 1
        time_limit = (not (is_success or fail)) and (self.i_step >= self.step_max - 1)
        done = is_success or fail or time_limit
        info["time_limit"] = time_limit

        return next_obs, reward, done, info

    def _get_single_frame(self):
        g_pose = self.xpose_left[0]
        i_pose = self.insert_pose

        true_pos_err = g_pose[0:3] - i_pose[0:3]
        obs_pos_err = true_pos_err + self.obs_pos_noise
        obs_pos_err += np.random.uniform(-self.camera_jitter_pos, self.camera_jitter_pos, size=3)

        rot_g = quat2mat(g_pose[3:7])
        rot_i = quat2mat(i_pose[3:7])
        rot_err = rot_i.T @ rot_g
        true_euler_err, _ = mat2eul(rot_err)
        obs_euler_err = true_euler_err + self.obs_ori_noise
        obs_euler_err += np.random.uniform(-self.camera_jitter_ori, self.camera_jitter_ori, size=3)

        current_vel = self.eef_dn_controller.x_c_dot
        f_ext_noisy = self.xwrench_clean

        obs_pos_err_scaled = obs_pos_err * self.scale_pos
        obs_euler_err_scaled = obs_euler_err * self.scale_ori
        current_vel_scaled = current_vel * self.scale_vel
        f_ext_scaled = f_ext_noisy * self.scale_wrench

        single_obs = np.concatenate(
            [obs_pos_err_scaled, obs_euler_err_scaled, current_vel_scaled, f_ext_scaled]
        ).astype(np.float32, copy=False)

        single_obs = np.nan_to_num(single_obs, nan=0.0)
        return np.clip(single_obs, -5.0, 5.0)

    def get_observation(self):
        if len(self.obs_history) == 0:
            current_frame = self._get_single_frame()
            for _ in range(self.history_len):
                self.obs_history.append(current_frame.copy())
        return np.concatenate(list(self.obs_history), axis=0)

    def get_reward(self):
        g_pose = self.grasp_pose
        i_pose = self.insert_pose

        pos_err_vec = g_pose[0:3] - i_pose[0:3]
        pos_err = float(np.linalg.norm(pos_err_vec))
        curr_dist_xy = float(np.linalg.norm(pos_err_vec[:2]))
        prev_dist_xy = float(np.linalg.norm(self.prev_pos_err_vec[:2]))

        q_g = g_pose[3:7]
        q_i = i_pose[3:7]
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        ori_err = float(2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0)))

        R_i = quat2mat(q_i)
        delta_p_local = (R_i.T @ pos_err_vec.reshape(3, 1)).reshape(-1)
        err_x = float(np.abs(delta_p_local[0]))
        err_y = float(np.abs(delta_p_local[1]))
        err_z = float(np.abs(delta_p_local[2]))

        force_norm = float(np.abs(self.vise_touch))
        force_eef_norm = float(np.linalg.norm(self.xwrench_clean))

        r_xy_progress = 80.0 * (prev_dist_xy - curr_dist_xy)

        dynamic_force_threshold = 15.0 + 30.0 * np.clip(1.0 - (curr_dist_xy / 0.05), 0.0, 1.0)

        is_near_hole = float(curr_dist_xy < 0.02)
        dynamic_ori_coef = 20.0 + 40.0 * is_near_hole
        r_ori_progress = dynamic_ori_coef * (self.prev_ori_err - ori_err)

        raw_force_penalty = -0.02 * max(force_eef_norm - dynamic_force_threshold, 0.0)

        is_searching_blindly = float(curr_dist_xy > 0.015)
        penalty_scale = 1.0 - 0.9 * is_searching_blindly
        r_force_penalty = penalty_scale * raw_force_penalty

        is_deep_enough = err_z < 0.002
        is_y_aligned = err_y < 0.003
        is_x_in_slot = err_x < 0.003
        is_ori_correct = ori_err < 0.1

        is_success = bool(is_deep_enough and is_y_aligned and is_x_in_slot and is_ori_correct)
        r_success = 300.0 if is_success else 0.0

        is_far_z = err_z > 0.08
        r_z_approach = 50.0 * (self.prev_err_z - err_z) * float(is_far_z)

        is_in_chamfer = (err_x < 0.005) and (err_y < 0.05)
        is_close_z = err_z < 0.08
        r_depth_insert = 500.0 * (self.prev_err_z - err_z) * float(is_in_chamfer and is_close_z)
        r_depth_progress = r_z_approach + r_depth_insert

        self.prev_err_z = err_z
        self.prev_pos_err_vec = pos_err_vec.astype(np.float32, copy=True)
        self.prev_pos_err = pos_err
        self.prev_ori_err = ori_err

        reward = (
            r_xy_progress
            + r_ori_progress
            + r_force_penalty
            + r_success
            + self.r_step
            + r_depth_progress
        )
        reward = float(np.clip(reward, -100.0, 400.0))

        info = {
            "is_success": is_success,
            "pos_err": pos_err,
            "dist_xy": curr_dist_xy,
            "ori_err": ori_err,
            "force_norm": force_norm,
            "penalty_scale": penalty_scale,
            "r_z_approach": r_z_approach,
            "r_components": (
                self.r_step,
                r_xy_progress,
                r_ori_progress,
                r_force_penalty,
                r_depth_progress,
            ),
        }
        return reward, is_success, info

    @property
    def xwrench_clean(self):
        return -(self.xwrench_eef_left - self.wrench_bias)


EnvTcnHf1 = Env
