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

        # ==========================================
        # 1. 基础全局误差与姿态误差 (World Frame)
        # ==========================================
        pos_err_vec = g_pose[0:3] - i_pose[0:3]
        pos_err = float(np.linalg.norm(pos_err_vec))
        curr_dist_xy = float(np.linalg.norm(pos_err_vec[:2]))
        prev_dist_xy = float(np.linalg.norm(self.prev_pos_err_vec[:2]))

        q_g = g_pose[3:7]
        q_i = i_pose[3:7]
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        ori_err = float(2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0)))

        # ==========================================
        # 2. 将误差向量转换到虎钳的局部坐标系 (Local Frame)
        # ==========================================
        R_i = quat2mat(q_i)
        delta_p_local = (R_i.T @ pos_err_vec.reshape(3, 1)).reshape(-1)
        err_x = float(np.abs(delta_p_local[0]))
        err_y = float(np.abs(delta_p_local[1]))
        err_z = float(np.abs(delta_p_local[2]))

        # ==========================================
        # 3. 接触力惩罚 (修改：加入惩罚上限，防止残差网络因过度恐惧接触而往上拉)
        # ==========================================
        force_norm = float(np.abs(self.vise_touch))
        force_eef_norm = float(np.linalg.norm(self.xwrench_clean))

        r_xy_progress = 80.0 * (prev_dist_xy - curr_dist_xy)

        dynamic_force_threshold = 15.0 + 30.0 * np.clip(1.0 - (curr_dist_xy / 0.05), 0.0, 1.0)
        is_near_hole = float(curr_dist_xy < 0.02)
        dynamic_ori_coef = 20.0 + 40.0 * is_near_hole
        r_ori_progress = dynamic_ori_coef * (self.prev_ori_err - ori_err)

        # 🌟 修改点 1：对超出阈值的受力进行惩罚，但最大只惩罚到超出 50N 的部分！
        # 否则 SAC 会觉得“插孔过程受力 100N 扣分太多，不如悬停在外面得 0 分”
        force_exceed = np.clip(force_eef_norm - dynamic_force_threshold, 0.0, 50.0)
        raw_force_penalty = -0.02 * force_exceed

        is_searching_blindly = float(curr_dist_xy > 0.015)
        penalty_scale = 1.0 - 0.9 * is_searching_blindly
        r_force_penalty = penalty_scale * raw_force_penalty


        # ==========================================
        # 4. 成功判定与专属深度奖励 (保持不变)
        # ==========================================
        is_deep_enough = err_z < 0.002
        is_y_aligned = err_y < 0.003
        is_x_in_slot = err_x < 0.003
        is_ori_correct = ori_err < 0.1

        is_success = bool(is_deep_enough and is_y_aligned and is_x_in_slot and is_ori_correct)
        r_success = 300.0 if is_success else 0.0

        is_in_chamfer = (err_x < 0.015) and (err_y < 0.015)
        r_z_approach = 40.0 * (self.prev_err_z - err_z) * float(not is_in_chamfer)
        
        # 🚨 修改点：提升孔内的 Z 轴推进奖励 (从 200 提升到 300)
        # 让网络知道：“只要往下走，给的奖励绝对比接触力扣的分多得多！”
        r_depth_insert = 300.0 * (self.prev_err_z - err_z) * float(is_in_chamfer)
        r_depth_progress = r_z_approach + r_depth_insert


        # ==========================================
        # 5. 反卡死惩罚 (修复漏洞版)
        # ==========================================
        current_vel_norm = float(np.linalg.norm(self.eef_dn_controller.x_c_dot[0:3]))
        
        # 🚨 修改点：只要还没满足成功的深度条件 (err_z > 0.002)，并且速度极慢，就算卡死！
        # 绝对不给它在孔内部悬停的机会
        is_stuck = (err_z > 0.002) and (current_vel_norm < 0.005)
        
        # 加大惩罚，逼迫残差网络：“既然找不到阻力最小的方向，就算硬蹭也要往下蹭！”
        r_stuck_penalty = -3.0 if is_stuck else 0.0

        # ==========================================
        # 6. 状态更新与奖励合并
        # ==========================================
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
            + r_stuck_penalty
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
