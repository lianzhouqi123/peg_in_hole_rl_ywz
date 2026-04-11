from collections import deque

import numpy as np
from dm_control.rl.control import PhysicsError

from developsuit.envs.pibot_base_env.pibotenv_FC_HF import PiBotEnv
from developsuit.utils.transform_utils import axisangle2quat, mat2eul, quat2axisangle, quat2mat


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

        # 1. 计算原始位置误差 (虚拟弹簧的拉伸量)
        e = self.x_c - x_d
        
        # ==========================================
        # 🌟 改进 1：抗积分饱和 (Anti-Windup) / 弹簧限幅
        # ==========================================
        # 限制虚拟弹簧的最大拉伸长度，防止误差累积导致力矩爆炸
        max_trans_err = 0.015  # 最大允许平移误差 1.5 厘米
        max_rot_err = 0.15     # 最大允许旋转误差约 8.5 度

        e_trans = e[0:3]
        e_rot = e[3:6]

        trans_norm = np.linalg.norm(e_trans)
        if trans_norm > max_trans_err:
            # 等比例缩放误差向量
            e_trans = e_trans * (max_trans_err / trans_norm)
            # 🌟 极其关键：把外部跑偏的 x_d 强行拉回来！
            x_d[0:3] = self.x_c[0:3] - e_trans 

        rot_norm = np.linalg.norm(e_rot)
        if rot_norm > max_rot_err:
            e_rot = e_rot * (max_rot_err / rot_norm)
            x_d[3:6] = self.x_c[3:6] - e_rot
            
        # 重新拼接修正后的误差
        e = np.concatenate([e_trans, e_rot])
        # ==========================================

        de = self.x_c_dot - x_d_dot
        
        # 计算导纳加速度
        dde = self.Md_inv @ (F_ext - self.Dd @ de - self.Kd @ e)
        ddxc = x_d_ddot + dde

        self.x_c_dot += ddxc * self.dt
        
        # ==========================================
        # 🌟 改进 2：收紧极限速度 (治疗 XY 乒乓效应)
        # ==========================================
        # 原本的 0.5 m/s (50cm/s) 在精密装配中太狂暴了
        # 将平移速度限制在 5cm/s，旋转速度限制在 0.2 rad/s
        self.x_c_dot[0:3] = np.clip(self.x_c_dot[0:3], -0.05, 0.05)
        self.x_c_dot[3:6] = np.clip(self.x_c_dot[3:6], -0.2, 0.2)
        
        self.x_c += self.x_c_dot * self.dt
        
        # 🌟 改进 3：返回 x_c 的同时，返回被限幅拉回来的 x_d
        return self.x_c.copy(), x_d.copy()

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
        self.touch_threshold = 1.0
        self.drop_fail_window = 5
        self.touch_fail_history = deque(maxlen=self.drop_fail_window)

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
        self.prev_z = 0.0
        self.prev_fz = 0.0
        self.prev_vz = 0.0
        self.contact_ready_steps = 0
        self.insertion_event_cooldown = 0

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
        self.reset_retry_limit = max(1, int(self.config.get("reset_retry_limit", 3)))

        self._safe_snapshot = None
        self.last_reset_failed = False
        self.last_reset_failure_reason = ""

    def _capture_runtime_snapshot(self):
        return {
            "physics_state": self.physics.get_state(),
            "physics_ctrl": self.physics.data.ctrl.copy(),
            "qacc_warmstart": self.physics.data.qacc_warmstart.copy(),
            "arm_control_flag": bool(self.arm_control_flag),
            "controller_integral": self.controller.integral.copy(),
            "wrench_eef_left": self.wrench_eef_left.copy(),
            "xwrench_eef_left": self.xwrench_eef_left.copy(),
            "zk_omega": float(np.asarray(self.zk_controller.omega).item()),
            "zk_T_touch_old": float(np.asarray(self.zk_controller.T_touch_old).item()),
            "zk_flag_touch_current": bool(np.asarray(self.zk_controller.flag_touch_current).item()),
            "zk_T_touch_filtered": float(np.asarray(self.zk_controller.T_touch_filtered).item()),
            "zk_ddq_last": float(np.asarray(getattr(self.zk_controller, "ddq_last", 0.0)).item()),
            "xd": self.xd.copy(),
            "dxd": self.dxd.copy(),
            "dxd_prev": self.dxd_prev.copy(),
            "wrench_bias": self.wrench_bias.copy(),
            "last_action_dxd": self.last_action_dxd.copy(),
            "last_action_k": self.last_action_k.copy(),
            "prev_pos_err": float(self.prev_pos_err),
            "prev_pos_err_vec": self.prev_pos_err_vec.copy(),
            "prev_ori_err": float(self.prev_ori_err),
            "prev_err_z": float(self.prev_err_z),
            "prev_z": float(self.prev_z),
            "prev_fz": float(self.prev_fz),
            "prev_vz": float(self.prev_vz),
            "contact_ready_steps": int(self.contact_ready_steps),
            "insertion_event_cooldown": int(self.insertion_event_cooldown),
            "i_step": int(self.i_step),
            "obs_pos_noise": self.obs_pos_noise.copy(),
            "obs_ori_noise": self.obs_ori_noise.copy(),
            "ctrl_f_ext_filtered": self.ctrl_f_ext_filtered.copy(),
            "delay_steps": int(self.delay_steps),
            "action_history": self.action_history.copy(),
            "touch_fail_history": list(self.touch_fail_history),
            "obs_history": [frame.copy() for frame in self.obs_history],
            "eef_x_c": self.eef_dn_controller.x_c.copy(),
            "eef_x_c_dot": self.eef_dn_controller.x_c_dot.copy(),
            "eef_Kd": self.eef_dn_controller.Kd.copy(),
            "eef_Dd": self.eef_dn_controller.Dd.copy(),
        }

    def _restore_runtime_snapshot(self, snapshot):
        self.physics.set_state(snapshot["physics_state"])
        self.physics.data.ctrl[:] = snapshot["physics_ctrl"]
        self.physics.data.qacc_warmstart[:] = snapshot["qacc_warmstart"]

        self.arm_control_flag = snapshot["arm_control_flag"]
        self.controller.integral[:] = snapshot["controller_integral"]
        self.wrench_eef_left[:] = snapshot["wrench_eef_left"]
        self.xwrench_eef_left[:] = snapshot["xwrench_eef_left"]

        self.zk_controller.omega = snapshot["zk_omega"]
        self.zk_controller.T_touch_old = snapshot["zk_T_touch_old"]
        self.zk_controller.flag_touch_current = snapshot["zk_flag_touch_current"]
        self.zk_controller.T_touch_filtered = snapshot["zk_T_touch_filtered"]
        self.zk_controller.ddq_last = snapshot["zk_ddq_last"]

        self.xd = snapshot["xd"].copy()
        self.dxd = snapshot["dxd"].copy()
        self.dxd_prev = snapshot["dxd_prev"].copy()
        self.wrench_bias = snapshot["wrench_bias"].copy()
        self.last_action_dxd = snapshot["last_action_dxd"].copy()
        self.last_action_k = snapshot["last_action_k"].copy()
        self.prev_pos_err = float(snapshot["prev_pos_err"])
        self.prev_pos_err_vec = snapshot["prev_pos_err_vec"].copy()
        self.prev_ori_err = float(snapshot["prev_ori_err"])
        self.prev_err_z = float(snapshot["prev_err_z"])
        self.prev_z = float(snapshot["prev_z"])
        self.prev_fz = float(snapshot["prev_fz"])
        self.prev_vz = float(snapshot["prev_vz"])
        self.contact_ready_steps = int(snapshot["contact_ready_steps"])
        self.insertion_event_cooldown = int(snapshot["insertion_event_cooldown"])
        self.i_step = int(snapshot["i_step"])
        self.obs_pos_noise = snapshot["obs_pos_noise"].copy()
        self.obs_ori_noise = snapshot["obs_ori_noise"].copy()
        self.ctrl_f_ext_filtered = snapshot["ctrl_f_ext_filtered"].copy()
        self.delay_steps = int(snapshot["delay_steps"])
        self.action_history = snapshot["action_history"].copy()
        self.touch_fail_history = deque(snapshot["touch_fail_history"], maxlen=self.drop_fail_window)
        self.obs_history = deque(
            (frame.copy() for frame in snapshot["obs_history"]),
            maxlen=self.history_len,
        )

        self.eef_dn_controller.x_c = snapshot["eef_x_c"].copy()
        self.eef_dn_controller.x_c_dot = snapshot["eef_x_c_dot"].copy()
        self.eef_dn_controller.Kd = snapshot["eef_Kd"].copy()
        self.eef_dn_controller.Dd = snapshot["eef_Dd"].copy()

        self.physics.forward()

    @staticmethod
    def _all_finite(value):
        return np.all(np.isfinite(np.asarray(value)))

    def _build_failure_info(
        self,
        *,
        physics_error_fail=False,
        physics_error_stage="",
        physics_error_msg="",
        invalid_action_fail=False,
        reset_fail=False,
    ):
        pos_err = 99.0
        dist_xy = 99.0
        ori_err = 99.0
        force_norm = 0.0

        try:
            g_pose = self.grasp_pose
            i_pose = self.insert_pose
            pos_err_vec = g_pose[0:3] - i_pose[0:3]
            pos_err = float(np.linalg.norm(pos_err_vec))
            dist_xy = float(np.linalg.norm(pos_err_vec[:2]))
            cos_half_theta = np.abs(np.dot(g_pose[3:7], i_pose[3:7]))
            ori_err = float(2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0)))
            force_norm = float(np.abs(self.vise_touch))
        except Exception:
            pass

        safe_k = self.last_action_k.copy()
        info = {
            "is_success": False,
            "ik_fail": False,
            "drop_fail": False,
            "runaway_fail": False,
            "invalid_action_fail": invalid_action_fail,
            "physics_error_fail": physics_error_fail,
            "reset_fail": reset_fail,
            "physics_error_stage": physics_error_stage,
            "physics_error_msg": physics_error_msg,
            "time_limit": False,
            "pos_err": pos_err,
            "dist_xy": dist_xy,
            "ori_err": ori_err,
            "force_norm": force_norm,
            "penalty_scale": 1.0,
            "r_z_approach": 0.0,
            "r_components": (0.0, 0.0, 0.0, 0.0, 0.0),
            "k": safe_k.copy(),
            "k_target": safe_k.copy(),
            "k_applied_final": safe_k.copy(),
            "k_applied_min": safe_k.copy(),
            "k_applied_max": safe_k.copy(),
        }
        return info

    def _rollback_and_fail_step(self, snapshot, stage, exc=None, invalid_action_fail=False):
        recovered = False
        physics_error_msg = "" if exc is None else str(exc)

        for candidate in (snapshot, self._safe_snapshot):
            if candidate is None:
                continue
            try:
                self._restore_runtime_snapshot(candidate)
                self._safe_snapshot = self._capture_runtime_snapshot()
                recovered = True
                break
            except PhysicsError:
                continue

        if not recovered:
            try:
                self.physics_create()
                self._reset_impl(if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False)
                self._safe_snapshot = self._capture_runtime_snapshot()
                recovered = True
            except PhysicsError as recovery_exc:
                physics_error_msg = f"{physics_error_msg} | recovery_failed: {recovery_exc}".strip(" |")

        print(
            f"\n⚠️ [Env Physics Guard] stage={stage} 触发保护，"
            f"已{'恢复到安全状态' if recovered else '尽力恢复但未完全成功'}。"
            f"原因: {physics_error_msg or 'non-finite state detected'}"
        )

        next_obs = self.get_observation()
        info = self._build_failure_info(
            physics_error_fail=not invalid_action_fail,
            physics_error_stage=stage,
            physics_error_msg=physics_error_msg,
            invalid_action_fail=invalid_action_fail,
        )
        return next_obs, float(self.penalty_reward), True, info

    def _reset_impl(self, if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False):
        # 这步会调用父类重置物理状态 (如果 if_reset_data=True，应该产生 self.sampled_idx)
        super().reset(
            if_reset_data=if_reset_data,
            if_vise_open_rdm=if_vise_open_rdm,
            if_vise_base_rdm=if_vise_base_rdm,
        )

        current_pose = self.grasp_pose
        pos = current_pose[0:3]
        quat = current_pose[3:7]
        rotvec = quat2axisangle(quat).astype(np.float32, copy=False)
        new_xd = np.concatenate([pos, rotvec]).astype(np.float32, copy=False)

        loaded_wrench_bias = False
        if if_reset_data and hasattr(self, "is_state_pool") and self.is_state_pool:
            if hasattr(self, "sampled_idx") and "wrench_bias" in self.state_pool:
                self.wrench_bias = self.state_pool["wrench_bias"][self.sampled_idx].numpy()
                loaded_wrench_bias = True
            elif "wrench_bias" in self.state_pool:
                print("警告: 状态池包含 wrench_bias，但 sampled_idx 未暴露，跳过对齐加载。")
        elif if_reset_data and hasattr(self, "reset_data") and self.reset_data is not None and "wrench_bias" in self.reset_data:
            self.wrench_bias = self.reset_data["wrench_bias"][:].astype(np.float32, copy=True)
            loaded_wrench_bias = True

        self.xd = new_xd.copy()
        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)
        self.eef_dn_controller.reset()
        self.eef_dn_controller.x_c = self.xd.copy()

        self.eef_dn_controller.Kd = np.diag(self.default_kd)
        self.eef_dn_controller.Dd = np.diag(self.default_dd)
        self.last_action_dxd.fill(0.0)
        self.last_action_k = self.default_kd.copy()

        self.obs_pos_noise = np.random.uniform(-self.obs_noise_range, self.obs_noise_range, size=3).astype(np.float32)
        self.obs_ori_noise = np.random.uniform(-self.obs_ori_noise_range, self.obs_ori_noise_range, size=3).astype(np.float32)
        self.ctrl_f_ext_filtered = np.nan_to_num(self.xwrench_clean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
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

        if not loaded_wrench_bias:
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
        self.touch_fail_history.clear()

        self.i_step = 0

        self.prev_z = self.grasp_pose[2]
        self.prev_fz = float(self.ctrl_f_ext_filtered[2])
        self.prev_vz = float(self.eef_dn_controller.x_c_dot[2])
        self.contact_ready_steps = 0
        self.insertion_event_cooldown = 0

    def reset(self, if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False):
        noise_v_linear = self.noise_v_linear
        noise_v_angular = self.noise_v_angular
        self.noise_v_linear = 0.0
        self.noise_v_angular = 0.0
        try:
            self.last_reset_failed = False
            self.last_reset_failure_reason = ""

            for attempt in range(self.reset_retry_limit):
                try:
                    self._reset_impl(
                        if_reset_data=if_reset_data,
                        if_vise_open_rdm=if_vise_open_rdm,
                        if_vise_base_rdm=if_vise_base_rdm,
                    )
                    self._safe_snapshot = self._capture_runtime_snapshot()
                    self.last_reset_failed = False
                    self.last_reset_failure_reason = ""
                    return
                except PhysicsError as exc:
                    self.last_reset_failed = True
                    self.last_reset_failure_reason = str(exc)
                    print(
                        f"\n⚠️ [Env Physics Guard] reset 尝试 {attempt + 1}/{self.reset_retry_limit} 失败，"
                        f"已跳过当前坏状态并准备重试。原因: {exc}"
                    )
                    self.physics_create()

            print(
                "\n⚠️ [Env Physics Guard] 离线状态连续触发 PhysicsError，"
                "本次 reset 已回退到干净初始状态，训练将继续。"
            )
            self.physics_create()
            try:
                self._reset_impl(
                    if_reset_data=False,
                    if_vise_open_rdm=if_vise_open_rdm,
                    if_vise_base_rdm=if_vise_base_rdm,
                )
                self._safe_snapshot = self._capture_runtime_snapshot()
            except PhysicsError as fallback_exc:
                self.last_reset_failure_reason = f"{self.last_reset_failure_reason} | fallback_failed: {fallback_exc}".strip(" |")
                if self._safe_snapshot is not None:
                    print(
                        "\n⚠️ [Env Physics Guard] 干净初始状态恢复也失败，"
                        "已回退到上一个安全快照。"
                    )
                    self._restore_runtime_snapshot(self._safe_snapshot)
                else:
                    raise
        finally:
            self.noise_v_linear = noise_v_linear
            self.noise_v_angular = noise_v_angular

    def step_physics_only(self):
        target_joints = self.arm_qpos.copy()
        self.ctrl_touch(target_joints, self.de, self.fd_grp)
        self.physics_step()

    def step(self, action, if_change_k=True):
        action = np.asarray(action, dtype=np.float32)
        step_snapshot = self._capture_runtime_snapshot()

        # ==========================================
        # 🌟 终极防爆盾：环境级动作合法性保护
        # 拦截由于网络梯度爆炸导致的 NaN 或 Inf 动作
        # ==========================================
        if np.isnan(action).any() or np.isinf(action).any():
            return self._rollback_and_fail_step(
                step_snapshot,
                stage="invalid_action",
                invalid_action_fail=True,
            )
        # ==========================================

        if action.ndim > 1:
            action = action.reshape(-1)
        else:
            action = action.copy()
        action = np.clip(action, self.action_range[0], self.action_range[1])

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
        applied_k_min = np.full(6, np.inf, dtype=np.float32)
        applied_k_max = np.full(6, -np.inf, dtype=np.float32)
        applied_k_final = self.last_action_k.copy()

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

            if not self._all_finite(interp_dxd) or not self._all_finite(interp_k):
                return self._rollback_and_fail_step(step_snapshot, stage="interp_action", invalid_action_fail=True)

            current_noisy_wrench = np.nan_to_num(
                self.xwrench_clean,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(np.float32, copy=False)
            self.ctrl_f_ext_filtered = (
                self.ctrl_alpha * current_noisy_wrench
                + (1.0 - self.ctrl_alpha) * self.ctrl_f_ext_filtered
            )
            if not self._all_finite(self.ctrl_f_ext_filtered):
                return self._rollback_and_fail_step(step_snapshot, stage="filtered_wrench")

            m_diag = np.diag(self.eef_dn_controller.Md)
            k_safe = np.maximum(interp_k, 1e-3)
            d_diag = 3.5 * np.sqrt(m_diag * k_safe)
            applied_k_min = np.minimum(applied_k_min, k_safe)
            applied_k_max = np.maximum(applied_k_max, k_safe)
            applied_k_final = k_safe.copy()

            if if_change_k:
                self.eef_dn_controller.Kd = np.diag(k_safe)
                self.eef_dn_controller.Dd = np.diag(d_diag)
            
            xc, self.xd = self.eef_dn_controller.forward(
                x_d=self.xd,
                F_ext=self.ctrl_f_ext_filtered,
                x_d_dot=interp_dxd,
                x_d_ddot=ddxd,
            )
            if not self._all_finite(xc) or not self._all_finite(self.xd):
                return self._rollback_and_fail_step(step_snapshot, stage="admittance_state")

            pos_c = xc[0:3]
            rotvec_c = xc[3:6]
            quat_c = axisangle2quat(rotvec_c)
            pose_d = np.concatenate([pos_c, quat_c]).astype(np.float32, copy=False)
            if not self._all_finite(pose_d):
                return self._rollback_and_fail_step(step_snapshot, stage="pose_target")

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
            elif not self._all_finite(nearest_q):
                return self._rollback_and_fail_step(step_snapshot, stage="ik_output")

            q7 = self.arm_qpos[6:7].copy()
            target_joints = np.concatenate([nearest_q, q7]).astype(np.float32, copy=False)
            if not self._all_finite(target_joints):
                return self._rollback_and_fail_step(step_snapshot, stage="target_joints")
            self.ctrl_touch(target_joints, self.de, self.fd_grp)
            try:
                self.physics_step()
            except PhysicsError as exc:
                return self._rollback_and_fail_step(step_snapshot, stage="physics_step", exc=exc)

            accumulated_ik_fail = accumulated_ik_fail or ik_fail
            self.touch_fail_history.append(np.mean(self.left_touch_force) < self.touch_threshold)
            accumulated_drop_fail = accumulated_drop_fail or (
                len(self.touch_fail_history) == self.drop_fail_window and all(self.touch_fail_history)
            )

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
        info["k"] = k_target.copy()
        info["k_target"] = k_target.copy()
        info["k_applied_final"] = applied_k_final.copy()
        info["k_applied_min"] = applied_k_min.copy()
        info["k_applied_max"] = applied_k_max.copy()

        self.i_step += 1
        time_limit = (not (is_success or fail)) and (self.i_step >= self.step_max - 1)
        done = is_success or fail or time_limit
        info["time_limit"] = time_limit
        info["physics_error_fail"] = False
        info["reset_fail"] = False

        self._safe_snapshot = self._capture_runtime_snapshot()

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

        # 基础几何量:
        # 这里只用于成功判定和日志统计，不作为盲搜阶段的 shaping 依据。
        pos_err_vec = g_pose[0:3] - i_pose[0:3]
        pos_err = float(np.linalg.norm(pos_err_vec))
        curr_dist_xy = float(np.linalg.norm(pos_err_vec[:2]))

        q_g = g_pose[3:7]
        q_i = i_pose[3:7]
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        ori_err = float(2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0)))

        R_i = quat2mat(q_i)
        delta_p_local = (R_i.T @ pos_err_vec.reshape(3, 1)).reshape(-1)
        err_x = float(np.abs(delta_p_local[0]))
        err_y = float(np.abs(delta_p_local[1]))
        err_z = float(np.abs(delta_p_local[2]))

        # 成功判定:
        # 保留原来的几何判定，避免“没有明显盲搜过程，但其实已经对准并直接插入”
        # 的回合被漏判。也就是说，reward 的 shaping 可以是传感器驱动的，
        # 但最终 success 仍沿用更稳妥的任务完成定义。
        is_deep_enough = err_z < 0.002
        is_y_aligned = err_y < 0.003
        is_x_in_slot = err_x < 0.003
        is_ori_correct = ori_err < 0.1
        is_success = bool(is_deep_enough and is_y_aligned and is_x_in_slot and is_ori_correct)

        # 真机可观测信号:
        # current_z: 末端当前高度
        # current_fz: 滤波后的末端 Z 向受力
        # current_vz: 控制器内部的末端 Z 向速度估计
        # 后续 shaping reward 只依赖这些可部署到真机的量。
        current_z = float(g_pose[2])
        current_fz = float(self.ctrl_f_ext_filtered[2])
        current_vz = float(self.eef_dn_controller.x_c_dot[2])
        force_norm = float(np.abs(self.vise_touch))
        force_eef_norm = float(np.linalg.norm(self.ctrl_f_ext_filtered[0:3]))

        # 真机可观测事件型奖励参数直接内嵌在 reward 中，避免训练 config 过度膨胀。
        contact_fz_thresh = 4.0
        contact_ready_steps_req = 3
        contact_vz_max = 0.010
        event_dz_thresh = 0.0008
        event_dz_clip = 0.0025
        event_vz_max = 0.012
        release_fz_thresh = 2.0
        release_fz_clip = 8.0
        sign_flip_prev_thresh = 5.0
        sign_flip_curr_thresh = 1.5
        insert_progress_scale = 4000.0
        fz_release_scale = 2.0
        event_bonus = 18.0
        sign_flip_bonus = 8.0
        event_cooldown_steps = 4
        jam_fz_thresh = 10.0
        jam_dz_thresh = 0.0002
        jam_scale = 0.12
        force_guard_thresh = 35.0
        force_guard_scale = 0.03
        success_bonus = 260.0

        # Z 方向位移增量:
        # 定义为上一时刻高度减当前高度，> 0 代表末端向下走了。
        # 这里不用绝对 Z 做奖励，而用相邻时刻差分，是为了捕捉“突然下落”的插入特征。
        delta_z = float(self.prev_z - current_z)

        # 接触力释放量:
        # 只看正向接触部分的变化。盲搜卡在孔口时，通常会存在持续的上顶接触力；
        # 一旦姿态/位置刚好允许插入，这个接触力会突然减小。
        # 因此 prev_contact_fz - current_contact_fz 可以作为“接触释放”的直接证据。
        prev_contact_fz = max(self.prev_fz, 0.0)
        current_contact_fz = max(current_fz, 0.0)
        fz_release = float(np.clip(prev_contact_fz - current_contact_fz, 0.0, release_fz_clip))

        # 接触准备态:
        # 只有连续若干步都处在“有接触且竖直速度不大”的状态，才允许触发插入事件奖励。
        # 这一步是为了过滤惯性造成的瞬时 Z 下落 / Fz 波动假阳性。
        contact_ready = self.contact_ready_steps >= contact_ready_steps_req

        # 运动稳定门控:
        # 如果前后两步的 |vz| 很大，那么当前的 Z 下落和 Fz 变化可能主要来自惯性或控制冲击，
        # 而不是“孔口放行”的真实插入特征，因此不应给事件奖励。
        motion_stable = max(abs(self.prev_vz), abs(current_vz)) < event_vz_max

        # 力符号翻转:
        # 一类更强的插入证据是 Fz 从明显的正向顶压，转成明显的负向拉/下向分量。
        # 这常出现在“原本被孔口/上表面顶住，后来突然掉入/插入”的瞬间。
        sign_flip = bool(
            (self.prev_fz > sign_flip_prev_thresh)
            and (current_fz < -sign_flip_curr_thresh)
        )

        # 插入事件判定:
        # 同时要求:
        # 1. 当前不在事件冷却期，避免一段连续插入被重复刷分
        # 2. 前面已经积累了稳定接触历史
        # 3. 当前运动足够平稳，不像是惯性伪信号
        # 4. 本步有明显的向下位移
        # 5. 并且伴随接触力释放或符号翻转
        # 满足这些条件时，才认为“这一步很像真实的插入机会被抓住了”。
        insertion_event = bool(
            (self.insertion_event_cooldown <= 0)
            and contact_ready
            and motion_stable
            and (delta_z > event_dz_thresh)
            and (
                (fz_release > release_fz_thresh)
                or sign_flip
            )
        )

        r_insert_progress = 0.0
        r_fz_release = 0.0
        r_event_bonus = 0.0
        if insertion_event:
            # 插入进展奖励:
            # 只在确认是“插入事件”时，才按 Z 下落幅度给奖励。
            # 同时对单步位移做 clip，防止偶发的大跳变把奖励拉爆。
            clipped_dz = min(delta_z, event_dz_clip)
            r_insert_progress = insert_progress_scale * clipped_dz

            # 接触释放奖励:
            # 奖励“接触力突然减小”这个物理特征，让策略更愿意去寻找
            # 会导致孔口放行的姿态/位置，而不是一味硬顶。
            r_fz_release = fz_release_scale * fz_release

            # 事件 bonus:
            # 给一次性的稀疏额外奖励，明确告诉策略“刚才抓到了一个高价值瞬间”。
            r_event_bonus = event_bonus
            if sign_flip:
                # 如果还伴随力符号翻转，说明这次事件更像“真正放进去”而不是轻微松动，
                # 因此再给一小笔额外奖励。
                r_event_bonus += sign_flip_bonus
            self.insertion_event_cooldown = event_cooldown_steps
        else:
            # 冷却计时递减:
            # 防止连续几步都对同一次插入过程重复记事件奖励。
            self.insertion_event_cooldown = max(self.insertion_event_cooldown - 1, 0)

        # 顶压无进展惩罚:
        # 如果已经稳定接触、Fz 也不小，但本步几乎没有向下进展，
        # 那大概率是在“硬顶/卡住”，这时给 jam penalty，
        # 避免策略学成靠高刚度和大力顶压去赌成功。
        is_pressing_without_progress = (
            (not is_success)
            and contact_ready
            and (current_contact_fz > jam_fz_thresh)
            and (delta_z < jam_dz_thresh)
        )
        jam_excess = max(current_contact_fz - jam_fz_thresh, 0.0)
        r_jam_penalty = -jam_scale * jam_excess if is_pressing_without_progress else 0.0

        # 全局力保护惩罚:
        # 即使不满足 jam 条件，只要整体接触力过大，也做一个温和惩罚，
        # 防止策略为了刷事件奖励而把动作推到过激接触区。
        guard_force_excess = float(np.clip(force_eef_norm - force_guard_thresh, 0.0, 100.0))
        r_force_guard = -force_guard_scale * guard_force_excess

        # 成功奖励:
        # 一旦满足原任务成功标准，给出显式终局奖励，确保“真正装进去”始终是最高价值目标。
        r_success = success_bonus if is_success else 0.0

        # 最终 reward:
        # 由“插入事件奖励 + 接触释放奖励 + 事件 bonus + 卡死/过力惩罚 + 成功奖励 + 时间惩罚”组成。
        reward = (
            r_insert_progress
            + r_fz_release
            + r_event_bonus
            + r_jam_penalty
            + r_force_guard
            + r_success
            + self.r_step
        )
        reward = float(np.clip(reward, -120.0, 400.0))

        # 更新接触准备计数:
        # 只有当前接触力足够大且竖直速度不大，才认为系统正处于“稳定接触搜索”阶段。
        # 否则逐步衰减，避免很早之前的一次接触影响当前事件判断。
        stable_contact_now = bool(
            (current_contact_fz > contact_fz_thresh)
            and (abs(current_vz) < contact_vz_max)
        )
        if stable_contact_now:
            self.contact_ready_steps = min(self.contact_ready_steps + 1, contact_ready_steps_req + 5)
        else:
            self.contact_ready_steps = max(self.contact_ready_steps - 1, 0)

        # 状态缓存更新:
        # 保存本步的 Z / Fz / vz 和几何误差，供下一步做差分与日志统计。
        self.prev_z = current_z
        self.prev_fz = current_fz
        self.prev_vz = current_vz
        self.prev_err_z = err_z
        self.prev_pos_err_vec = pos_err_vec.astype(np.float32, copy=True)
        self.prev_pos_err = pos_err
        self.prev_ori_err = ori_err

        # 训练诊断信息:
        # 保留 reward 分量和关键事件变量，方便后续判断策略到底是在“找插入事件”
        # 还是又退化成“保守不动 / 一味顶压”。
        info = {
            "is_success": is_success,
            "pos_err": pos_err,
            "dist_xy": curr_dist_xy,
            "ori_err": ori_err,
            "force_norm": force_norm,
            "penalty_scale": 1.0,
            "r_z_approach": r_insert_progress,
            "r_components": (
                self.r_step,
                r_insert_progress,
                r_fz_release,
                r_force_guard,
                r_jam_penalty + r_event_bonus,
            ),
            "reward_dbg_fz": current_fz,
            "reward_dbg_vz": current_vz,
            "reward_dbg_delta_z": delta_z,
            "reward_dbg_fz_release": fz_release,
            "reward_dbg_contact_ready": float(contact_ready),
            "reward_dbg_insert_event": float(insertion_event),
        }
        return reward, is_success, info

    @property
    def xwrench_clean(self):
        return -(self.xwrench_eef_left - self.wrench_bias)
