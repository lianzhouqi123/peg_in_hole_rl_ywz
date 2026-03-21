from developsuit.envs.pibot_base_env.pibotenv_left import PiBotEnv
from developsuit.utils.transform_utils import quat2axisangle, axisangle2quat, quat2mat, mat2eul
from collections import deque
import numpy as np
import torch

class CartesianAdmittanceController:
    """笛卡尔空间导纳控制器（严格对齐论文逻辑）"""

    def __init__(self,
                 md=np.diag([3.0, 3.0, 3.0, 2.0, 2.0, 2.0]),
                 dd=np.diag([300.0, 300.0, 300.0, 250.0, 250.0, 250.0]),
                 kd=np.diag([200.0, 200.0, 200.0, 200.0, 200.0, 200.0]),
                 dt=0.01):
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
        self.x_c_dot[0:3] = np.clip(self.x_c_dot[0:3], -0.5, 0.5)
        self.x_c_dot[3:6] = np.clip(self.x_c_dot[3:6], -1.0, 1.0)
        self.x_c += self.x_c_dot * self.dt
        return self.x_c.copy()

    def reset(self):
        self.x_c = np.zeros(6)
        self.x_c_dot = np.zeros(6)


class Env(PiBotEnv):
    def __init__(self, show_mode="no_show", timestep_control=0.01, step_max=500, config={}):
        self.config = config
        self.history_len = self.config.get('history_len', 5)
        super(Env, self).__init__(show_mode=show_mode, timestep_control=timestep_control, config=config)
        self.eef_dn_controller = CartesianAdmittanceController(dt=timestep_control)

        self.alpha = 0.1
        self.step_max = self.config.get('step_max', step_max)
        self.dxd_filtered, self.dxd_prev = None, None
        self.wrench_bias = np.zeros(6)
        self.xd = np.zeros(6)
        self.dxd = np.zeros(6)
        self.prev_ori_err = 0.0
        self.prev_pos_err = 0.0
        self.prev_pos_err_vec = np.zeros(3, dtype=np.float32)
        self.i_step = 0

        self.if_touch = True
        self.de = 0.06
        self.fd_grp = 45
        self.touch_threshold = 5.0

        self.kin_obs_dim = 12
        self.force_obs_dim = 6
        self.single_obs_dim = self.kin_obs_dim + self.force_obs_dim # 🌟 恢复为 18 维 (12维运动学 + 6维力)
        self.obs_dim = self.single_obs_dim * self.history_len # 90
        self.action_dim = 12
        self.obs_history = deque(maxlen=self.history_len)

        action_min = np.array([-0.05] * 6 + [100.0] * 6, dtype=np.float32)
        action_max = np.array([0.05] * 6 + [300.0] * 6, dtype=np.float32)
        self.action_range = (action_min, action_max)

        self.scale_pos = 10.0
        self.scale_ori = 10.0
        self.scale_vel = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.scale_wrench = np.array([1 / 50.0, 1 / 50.0, 1 / 50.0, 1 / 2.0, 1 / 2.0, 1 / 2.0], dtype=np.float32)
        self.penalty_reward = -50.0
        self.r_step = -0.05
        self.prev_err_z = 0.0

        # ==========================================
        # 🌟 初始化 Numpy 版本的随机化参数
        # ==========================================
        self.noise_v_linear = self.config.get("noise_v_linear", 0.005)
        self.noise_v_angular = self.config.get("noise_v_angular", 0.01)

        self.obs_noise_range = self.config.get('obs_noise_range', 0.0)
        self.obs_pos_noise = np.zeros(3)
        self.camera_jitter_pos = self.config.get('camera_jitter_pos', 0.0)
        self.obs_ori_noise_range = self.config.get('obs_ori_noise_range', 0.0)
        self.camera_jitter_ori = self.config.get('camera_jitter_ori', 0.0)
        self.obs_ori_noise = np.zeros(3)

        self.wrench_noise_std = np.array(self.config.get('wrench_noise_std', [0.5, 0.5, 0.5, 0.02, 0.02, 0.02]), dtype=np.float32)
        self.wrench_drift_range = np.array(self.config.get('wrench_drift_range', [1.0, 1.0, 1.0, 0.05, 0.05, 0.05]), dtype=np.float32)
        self.wrench_drift = np.zeros(6)
        self.noisy_xwrench = np.zeros(6)
        self.ctrl_alpha = self.config.get('ctrl_alpha', 0.12)
        self.ctrl_f_ext_filtered = np.zeros(6)

        self.max_delay_steps = self.config.get('max_delay_steps', 0)
        self.action_history = np.zeros((self.max_delay_steps + 1, self.action_dim), dtype=np.float32)
        self.delay_steps = 0

    def _safe_quat2axisangle(self, quat):
        """严格对齐 PyTorch 版的高精度角轴转换，彻底消除四元数双覆盖跳变隐患"""
        quat = np.array(quat, dtype=np.float64)
        if quat[0] < 0:
            quat = -quat
        norm = np.linalg.norm(quat)
        quat = quat / (norm + 1e-8)
        w = np.clip(quat[0], -1.0, 1.0)
        vec = quat[1:4]
        angle = 2.0 * np.arccos(w)
        sin_half = np.sqrt(np.clip(1.0 - w * w, 1e-8, 1.0))
        if sin_half < 1e-6:
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis = vec / sin_half
        return axis * angle

    def reset(self, if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False):
        # 1. 先关闭基类里的速度噪声注入，由当前子类统一对齐 Warp 版逻辑
        noise_v_linear = self.noise_v_linear
        noise_v_angular = self.noise_v_angular
        self.noise_v_linear = 0.0
        self.noise_v_angular = 0.0
        try:
            super().reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm)
        finally:
            self.noise_v_linear = noise_v_linear
            self.noise_v_angular = noise_v_angular

        current_pose = self.xpose[0]
        pos = current_pose[0:3]
        quat = current_pose[3:7]
        rotvec = self._safe_quat2axisangle(quat)

        self.xd = np.hstack((pos, rotvec))
        self.dxd = np.zeros(6, dtype=np.float32)
        self.dxd_filtered = np.zeros(6, dtype=np.float32)
        self.dxd_prev = np.zeros(6)
        self.eef_dn_controller.reset()
        self.eef_dn_controller.x_c = self.xd.copy()
        self.eef_dn_controller.Kd = np.diag(np.array([200.0] * 6, dtype=np.float32))
        self.eef_dn_controller.Dd = np.diag(np.array([300.0, 300.0, 300.0, 250.0, 250.0, 250.0], dtype=np.float32))

        self.wrench_bias = np.zeros(6)
        for _ in range(10):
            curr_joints = self.arm_qpos[:6].copy()
            self.ctrl_touch(curr_joints, de=self.de, fd=self.fd_grp)
            self.physics_step()
            self.wrench_bias += self.xwrench_eef_left_raw.copy()
        self.wrench_bias /= 10.0

        # ==========================================
        # 🌟 每次 Reset 时生成与 Warp 版一致的随机误差
        # ==========================================
        self.obs_pos_noise = np.random.uniform(-self.obs_noise_range, self.obs_noise_range, size=3)
        self.obs_ori_noise = np.random.uniform(-self.obs_ori_noise_range, self.obs_ori_noise_range, size=3)
        self.ctrl_f_ext_filtered = self.xwrench_clean.copy()
        self.delay_steps = np.random.randint(0, self.max_delay_steps + 1)
        self.action_history.fill(0.0)

        if self.noise_v_angular > 0.0 or self.noise_v_linear > 0.0:
            noise_linear = np.random.uniform(-self.noise_v_linear, self.noise_v_linear, size=3)
            noise_angular = np.random.uniform(-self.noise_v_angular, self.noise_v_angular, size=3)
            noise_dxd = np.concatenate([noise_linear, noise_angular]).astype(np.float32)
            self.dxd = noise_dxd.copy()
            self.dxd_filtered = noise_dxd.copy()
            self.eef_dn_controller.x_c_dot = noise_dxd.copy()

            jac = self.left_site_jac_physics
            jac_t = jac.T
            lambda_sq = 1e-4
            A = jac_t @ jac + lambda_sq * np.eye(6, dtype=np.float32)
            B = jac_t @ noise_dxd
            noise_dq = np.linalg.solve(A, B)
            noise_dq = np.nan_to_num(noise_dq, nan=0.0).astype(np.float32, copy=False)

            current_qvel_left = np.array(self.physics.bind(self.arm.joint_lefts).qvel).reshape([-1])
            self.physics.bind(self.arm.joint_lefts).qvel[:] = current_qvel_left + noise_dq
            self.physics.forward()
        else:
            self.dxd = np.zeros(6, dtype=np.float32)
            self.dxd_filtered = np.zeros(6, dtype=np.float32)
            self.eef_dn_controller.x_c_dot = np.zeros(6, dtype=np.float32)

        # 记录初始位姿误差
        self.prev_pos_err_vec = (self.grasp_pose[0:3] - self.insert_pose[0:3]).astype(np.float32, copy=False)
        self.prev_pos_err = np.linalg.norm(self.prev_pos_err_vec)

        q_g = self.grasp_pose[3:7]
        q_i = self.insert_pose[3:7]
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        self.prev_ori_err = 2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0))
        self.prev_err_z = abs(self.grasp_pose[2] - self.insert_pose[2])

        initial_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(initial_frame.copy())

        self.i_step = 0

    def step(self, action, if_change_k=True):
        action = np.asarray(action, dtype=np.float32).reshape([-1])

        # ==========================================
        # 🌟 Numpy 版：动作延迟队列操作
        # ==========================================
        # 将历史记录向右平移 (挤出最老的)
        self.action_history[1:] = self.action_history[:-1].copy()
        # 将新动作放入索引 0
        self.action_history[0] = action
        # 提取经过网络延迟后的动作
        delayed_action = self.action_history[self.delay_steps]

        dxd = delayed_action[0:6]
        k = delayed_action[6:12]
        self.dxd_filtered = self.alpha * dxd + (1 - self.alpha) * self.dxd_filtered
        ddxd = (self.dxd_filtered - self.dxd_prev) / self.timestep_control
        self.dxd_prev = self.dxd_filtered.copy()

        prev_xd = self.xd.copy()
        prev_dxd = self.dxd.copy()
        prev_dxd_filtered = self.dxd_filtered.copy() if self.dxd_filtered is not None else np.zeros(6)
        prev_dxd_prev = self.dxd_prev.copy() if self.dxd_prev is not None else np.zeros(6)
        prev_xc = self.eef_dn_controller.x_c.copy()
        prev_xc_dot = self.eef_dn_controller.x_c_dot.copy()
        prev_kd = self.eef_dn_controller.Kd.copy()
        prev_dd = self.eef_dn_controller.Dd.copy()

        self.xd = self.xd + self.dxd * self.timestep_control
        self.dxd = dxd

        # ==========================================
        # 🌟 使用与 Warp 版一致的控制器力输入
        # ==========================================
        current_noisy_wrench = self.xwrench_clean
        self.ctrl_f_ext_filtered = self.ctrl_alpha * current_noisy_wrench + (1 - self.ctrl_alpha) * self.ctrl_f_ext_filtered

        m_diag = np.diag(self.eef_dn_controller.Md)
        k_safe = np.maximum(k, 1e-3)
        d_diag = 3.5 * np.sqrt(m_diag * k_safe)

        if if_change_k:
            self.eef_dn_controller.Kd = np.diag(k_safe)
            self.eef_dn_controller.Dd = np.diag(d_diag)

        xc = self.eef_dn_controller.forward(
            x_d=self.xd,
            F_ext=self.ctrl_f_ext_filtered,
            x_d_dot=dxd,
            x_d_ddot=ddxd
        )

        pos_c = xc[0:3]
        rotvec_c = xc[3:6]
        quat_c = axisangle2quat(rotvec_c)
        pose_d = np.hstack((pos_c, quat_c))

        nearest_q = self.ikine_analytical_left(pose_d)
        ik_fail = nearest_q is None

        if ik_fail:
            self.xd = prev_xd
            self.dxd = prev_dxd
            self.dxd_filtered = prev_dxd_filtered
            self.dxd_prev = prev_dxd_prev
            self.eef_dn_controller.x_c = prev_xc
            self.eef_dn_controller.x_c_dot = prev_xc_dot
            self.eef_dn_controller.Kd = prev_kd
            self.eef_dn_controller.Dd = prev_dd
            nearest_q = self.arm_qpos[:6].copy()

        q7 = self.arm_qpos[6:7].copy()
        target_joints = np.hstack((nearest_q, q7))
        self.ctrl_touch(target_joints, self.de, self.fd_grp)
        self.physics_step()

        self.obs_history.append(self._get_single_frame())

        next_obs = self.get_observation()
        reward, is_success, info = self.get_reward()

        current_pos_err = np.linalg.norm(self.grasp_pose[0:3] - self.insert_pose[0:3])
        is_nan = np.isnan(current_pos_err)
        runaway_fail = current_pos_err > 0.15
        drop_fail = np.mean(self.left_touch_force) < self.touch_threshold
        fail = ik_fail or drop_fail or runaway_fail or is_nan

        if fail:
            reward = self.penalty_reward

        reward = np.nan_to_num(reward, nan=self.penalty_reward)
        is_success = bool(is_success and (not fail))

        info['ik_fail'] = ik_fail
        info['drop_fail'] = drop_fail
        info['runaway_fail'] = runaway_fail
        info['xwrench'] = self.xwrench_eef_left
        info['k'] = k

        self.i_step += 1
        time_limit = (not (is_success or fail)) and (self.i_step >= self.step_max - 1)
        done = is_success or fail or time_limit
        info['time_limit'] = time_limit

        return next_obs, reward, done, info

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

    def _get_single_frame(self):
        grasp_pose = self.grasp_pose
        insert_pose = self.insert_pose

        true_pos_err = grasp_pose[0:3] - insert_pose[0:3]
        obs_pos_err = true_pos_err + self.obs_pos_noise
        obs_pos_err += np.random.uniform(-self.camera_jitter_pos, self.camera_jitter_pos, size=3)

        rot_g = quat2mat(grasp_pose[3:7])
        rot_i = quat2mat(insert_pose[3:7])
        rot_err = rot_i.T @ rot_g
        true_euler_err, _ = mat2eul(rot_err)
        obs_euler_err = true_euler_err + self.obs_ori_noise
        obs_euler_err += np.random.uniform(-self.camera_jitter_ori, self.camera_jitter_ori, size=3)

        current_vel = self.xvel_left
        f_ext_noisy = self.xwrench_clean

        obs_pos_err_scaled = obs_pos_err * self.scale_pos
        obs_euler_err_scaled = obs_euler_err * self.scale_ori
        current_vel_scaled = current_vel * self.scale_vel
        f_ext_scaled = f_ext_noisy * self.scale_wrench

        single_obs = np.concatenate([
            obs_pos_err_scaled,
            obs_euler_err_scaled,
            current_vel_scaled,
            f_ext_scaled
        ]).astype(np.float32, copy=False)

        single_obs = np.nan_to_num(single_obs, nan=0.0)
        return np.clip(single_obs, -5.0, 5.0)

    def get_observation(self):
        if len(self.obs_history) == 0:
            current_frame = self._get_single_frame()
            for _ in range(self.history_len):
                self.obs_history.append(current_frame.copy())

        return np.concatenate(list(self.obs_history), axis=0)

    def get_reward(self):
        grasp_pose = self.grasp_pose
        insert_pose = self.insert_pose

        pos_err_vec = grasp_pose[0:3] - insert_pose[0:3]
        pos_err = np.linalg.norm(pos_err_vec)
        curr_dist_xy = np.linalg.norm(pos_err_vec[:2])
        prev_dist_xy = np.linalg.norm(self.prev_pos_err_vec[:2])

        q_g = np.array([grasp_pose[3], grasp_pose[4], grasp_pose[5], grasp_pose[6]])
        q_i = np.array([insert_pose[3], insert_pose[4], insert_pose[5], insert_pose[6]])
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        ori_err = 2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0))

        R_i = quat2mat(q_i)
        delta_p_local = R_i.T @ pos_err_vec.reshape(3, 1)
        delta_p_local = delta_p_local.reshape(-1)

        err_x = abs(delta_p_local[0])
        err_y = abs(delta_p_local[1])
        err_z = abs(delta_p_local[2])

        surface_force = float(np.abs(self.vise_touch))
        force_eef_norm = float(np.linalg.norm(self.xwrench_clean))

        r_xy_progress = 200.0 * (prev_dist_xy - curr_dist_xy)
        r_ori_progress = 30.0 * (self.prev_ori_err - ori_err)

        dynamic_force_threshold = 15.0 + 30.0 * np.clip(1.0 - (curr_dist_xy / 0.05), 0.0, 1.0)
        raw_force_penalty = -0.05 * max(force_eef_norm - dynamic_force_threshold, 0.0)
        is_searching_blindly = float(curr_dist_xy > 0.015)
        penalty_scale = 1.0 - 0.9 * is_searching_blindly
        r_force_penalty = penalty_scale * raw_force_penalty

        is_deep_enough = err_z < 0.002
        is_y_aligned = err_y < 0.003
        is_x_in_slot = err_x < 0.003
        is_ori_correct = ori_err < 0.1
        is_success = is_deep_enough and is_y_aligned and is_x_in_slot and is_ori_correct
        r_success = 300.0 if is_success else 0.0

        is_far_z = err_z > 0.08
        r_z_approach = 100.0 * (self.prev_err_z - err_z) * float(is_far_z)

        is_close_z = err_z < 0.08
        r_depth_insert = 1000.0 * (self.prev_err_z - err_z) * float(is_y_aligned and is_x_in_slot and is_close_z)
        r_depth_progress = r_z_approach + r_depth_insert

        self.prev_err_z = err_z
        self.prev_pos_err_vec = pos_err_vec.astype(np.float32, copy=True)
        self.prev_pos_err = pos_err
        self.prev_ori_err = ori_err

        reward = r_xy_progress + r_ori_progress + r_force_penalty + r_success + self.r_step + r_depth_progress
        reward = float(np.clip(reward, -100.0, 400.0))

        info = {
            'is_success': is_success,
            'pos_err': pos_err,
            'dist_xy': curr_dist_xy,
            'ori_err': ori_err,
            'force_norm': surface_force,
            'penalty_scale': penalty_scale,
            'r_z_approach': r_z_approach,
            'r_components': (self.r_step, r_xy_progress, r_ori_progress, r_force_penalty, r_depth_progress)
        }

        return reward, is_success, info

    @property
    def xwrench_clean(self):
        return - (self.xwrench_eef_left - self.wrench_bias)


EnvTcn4 = Env
