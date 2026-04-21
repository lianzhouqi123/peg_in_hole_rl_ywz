from __future__ import annotations

from collections import deque
import threading
import time

import numpy as np

from developsuit.controllers import CartesianAdmittanceController
from developsuit.utils.transform_utils import mat2eul, mat2quat_wxyz, quat2mat_wxyz

from .base_env import BaseEnv, _translate_pose_along_local_z_wxyz


def _normalize_quat_wxyz(quat) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat))
    if np.isclose(quat_norm, 0.0):
        raise ValueError("Quaternion norm must be non-zero.")

    quat = quat / quat_norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def _rotvec_to_quat_wxyz(rotvec) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rotvec))
    if np.isclose(angle, 0.0):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    axis = rotvec / angle
    half_angle = 0.5 * angle
    sin_half = np.sin(half_angle)
    quat = np.array(
        [
            np.cos(half_angle),
            axis[0] * sin_half,
            axis[1] * sin_half,
            axis[2] * sin_half,
        ],
        dtype=np.float64,
    )
    return _normalize_quat_wxyz(quat)


def _quat_wxyz_to_rotvec(quat) -> np.ndarray:
    quat = _normalize_quat_wxyz(quat)
    xyz = quat[1:]
    xyz_norm = float(np.linalg.norm(xyz))
    if np.isclose(xyz_norm, 0.0):
        return np.zeros(3, dtype=np.float64)

    angle = 2.0 * np.arctan2(xyz_norm, quat[0])
    axis = xyz / xyz_norm
    return axis * angle


def _pose_wxyz_to_state(pose_wxyz) -> np.ndarray:
    pose_wxyz = np.asarray(pose_wxyz, dtype=np.float64).reshape(7)
    state = np.empty(6, dtype=np.float64)
    state[:3] = pose_wxyz[:3]
    state[3:] = _quat_wxyz_to_rotvec(pose_wxyz[3:])
    return state


def _state_to_pose_wxyz(state) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64).reshape(6)
    pose = np.empty(7, dtype=np.float64)
    pose[:3] = state[:3]
    pose[3:] = _rotvec_to_quat_wxyz(state[3:])
    return pose


def _rotate_vec_to_local(rot_world_from_local, vec_world) -> np.ndarray:
    rot_world_from_local = np.asarray(
        rot_world_from_local,
        dtype=np.float64,
    ).reshape(3, 3)
    vec_world = np.asarray(vec_world, dtype=np.float64).reshape(3)
    return rot_world_from_local.T @ vec_world


def _rotate_vec_to_world(rot_world_from_local, vec_local) -> np.ndarray:
    rot_world_from_local = np.asarray(
        rot_world_from_local,
        dtype=np.float64,
    ).reshape(3, 3)
    vec_local = np.asarray(vec_local, dtype=np.float64).reshape(3)
    return rot_world_from_local @ vec_local


def _rotate_spatial_to_local(rot_world_from_local, spatial_world) -> np.ndarray:
    spatial_world = np.asarray(spatial_world, dtype=np.float64).reshape(6)
    spatial_local = np.empty(6, dtype=np.float64)
    spatial_local[:3] = _rotate_vec_to_local(
        rot_world_from_local,
        spatial_world[:3],
    )
    spatial_local[3:] = _rotate_vec_to_local(
        rot_world_from_local,
        spatial_world[3:],
    )
    return spatial_local


def _rotate_spatial_to_world(rot_world_from_local, spatial_local) -> np.ndarray:
    spatial_local = np.asarray(spatial_local, dtype=np.float64).reshape(6)
    spatial_world = np.empty(6, dtype=np.float64)
    spatial_world[:3] = _rotate_vec_to_world(
        rot_world_from_local,
        spatial_local[:3],
    )
    spatial_world[3:] = _rotate_vec_to_world(
        rot_world_from_local,
        spatial_local[3:],
    )
    return spatial_world


def _relative_pose_wxyz_to_current_local_state(
    current_pose_wxyz,
    reference_pose_wxyz,
) -> np.ndarray:
    """
    将当前位姿表示成“相对于参考位姿”的 6 维状态，并表达在当前局部系下。

    这里对齐 `env_warp_fc_tcnhf2.py` 的观测语义：
    - 前 3 维：`current_pos - reference_pos`，再旋转到当前 EEF 局部系
    - 后 3 维：`R_ref^T @ R_cur` 的欧拉角误差，再按训练环境同样方式
      旋转到当前 EEF 局部系
    """
    current_pose_wxyz = np.asarray(current_pose_wxyz, dtype=np.float64).reshape(7)
    reference_pose_wxyz = np.asarray(reference_pose_wxyz, dtype=np.float64).reshape(7)

    rot_cur = quat2mat_wxyz(current_pose_wxyz[3:])
    pos_err_world = current_pose_wxyz[:3] - reference_pose_wxyz[:3]
    pos_err_local = _rotate_vec_to_local(rot_cur, pos_err_world)

    rot_ref = quat2mat_wxyz(reference_pose_wxyz[3:])
    rot_err = rot_ref.T @ rot_cur
    euler_err, _ = mat2eul(rot_err)
    euler_err_local = _rotate_vec_to_local(rot_cur, euler_err)

    state = np.empty(6, dtype=np.float64)
    state[:3] = pos_err_local
    state[3:] = np.asarray(euler_err_local, dtype=np.float64).reshape(3)
    return state


def _parse_optional_positive_float(value, name: str) -> float | None:
    if value is None:
        return None

    parsed = float(value)
    if parsed <= 0.0:
        raise ValueError(f"`{name}` must be positive when provided.")
    return parsed


def _parse_nonnegative_float(value, name: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise ValueError(f"`{name}` must be non-negative, got {parsed}.")
    return parsed


def _parse_nonnegative_vector(value, name: str, size: int) -> np.ndarray:
    parsed = np.asarray(value, dtype=np.float64)
    if parsed.ndim == 0:
        parsed = np.full(size, float(parsed), dtype=np.float64)
    else:
        parsed = parsed.reshape(-1)
        if parsed.size != size:
            raise ValueError(
                f"`{name}` must have exactly {size} elements, got {parsed.size}."
            )
    if np.any(parsed < 0.0):
        raise ValueError(f"`{name}` must be non-negative, got {parsed}.")
    return parsed


def _parse_execution_error_compensation_vector(value, name: str) -> np.ndarray:
    parsed = np.asarray(value, dtype=np.float64)
    if parsed.ndim == 0:
        parsed = np.full(6, float(parsed), dtype=np.float64)
    else:
        parsed = parsed.reshape(-1)
        if parsed.size == 3:
            parsed = np.concatenate(
                [parsed, np.zeros(3, dtype=np.float64)],
                axis=0,
            )
        elif parsed.size != 6:
            raise ValueError(
                f"`{name}` must have exactly 3 or 6 elements, got {parsed.size}."
            )
    if np.any(parsed < 0.0):
        raise ValueError(f"`{name}` must be non-negative, got {parsed}.")
    return parsed


class Env(BaseEnv):
    """
    Minimal real-robot counterpart of the reference `env_fc_tcnhf1.py`.

    The reference project binds this env to a MuJoCo simulator and implements a
    full RL loop. Here we only build the initializer and shared state holders on
    top of `BaseEnv`, which is the real-robot communication entry point of this
    repository.
    """

    def __init__(
        self,
        get_data_path,
        config=None,
        base_pose=None,
        *,
        show_mode: str = "real",
        timestep_control: float = 0.01,
        step_max: int = 500,
        **kwargs,
    ) -> None:
        config = {} if config is None else dict(config)
        self.config = config
        self.show_mode = show_mode
        admittance_config = dict(config.get("admittance_controller", {}))

        self.admittance_dt = float(config.get("admittance_dt", timestep_control))
        self.rl_dt = float(config.get("rl_dt", self.admittance_dt))
        if self.admittance_dt <= 0.0:
            raise ValueError("`admittance_dt` must be positive.")
        if self.rl_dt <= 0.0:
            raise ValueError("`rl_dt` must be positive.")

        rl_micro_steps_float = self.rl_dt / self.admittance_dt
        self.rl_micro_steps = int(round(rl_micro_steps_float))
        if self.rl_micro_steps <= 0 or not np.isclose(
            rl_micro_steps_float,
            self.rl_micro_steps,
            atol=1e-9,
        ):
            raise ValueError(
                "`rl_dt / admittance_dt` must be a positive integer ratio for the "
                "real-robot env skeleton."
            )

        super().__init__(
            get_data_path=get_data_path,
            config=config,
            base_pose=base_pose,
            **kwargs,
        )

        self.history_len = int(config.get("history_len", 5))
        self.step_max = int(config.get("step_max", step_max))
        self.i_step = 0

        self.kin_obs_dim = int(config.get("kin_obs_dim", 12))
        self.force_obs_dim = int(config.get("force_obs_dim", 6))
        self.single_obs_dim = self.kin_obs_dim + self.force_obs_dim
        self.obs_dim = self.single_obs_dim * self.history_len
        self.action_dim = int(config.get("action_dim", 6))
        self.control_action_dim = 6
        if self.action_dim < self.control_action_dim:
            raise ValueError(
                "`action_dim` must be at least 6 so the env can decode 6D velocity commands."
            )
        self.k_action_dim = 6 if self.action_dim >= 12 else 0
        self.aux_action_dim = max(
            0,
            self.action_dim - self.control_action_dim - self.k_action_dim,
        )
        self.obs_history = deque(maxlen=self.history_len)

        self.xd = np.zeros(6, dtype=np.float64)
        self.dxd = np.zeros(6, dtype=np.float64)
        self.dxd_prev = np.zeros(6, dtype=np.float64)
        # Bias is defined in the TCP frame because the sensor is rigidly attached
        # to the tool. World/base outputs are produced by rotating this clean TCP
        # wrench into the requested frame on demand.
        self.wrench_bias_tcp = np.zeros(6, dtype=np.float64)
        # Backward-compatible alias. The stored values are now TCP-frame bias.
        self.wrench_bias = self.wrench_bias_tcp
        self.ctrl_f_ext_filtered = np.zeros(6, dtype=np.float64)

        self.default_kd = np.asarray(
            admittance_config.get(
                "kd",
                config.get(
                    "default_kd",
                    [200.0, 200.0, 200.0, 200.0, 200.0, 200.0],
                ),
            ),
            dtype=np.float64,
        ).reshape(6)
        self.default_dd = np.asarray(
            admittance_config.get(
                "dd",
                config.get(
                    "default_dd",
                    [300.0, 300.0, 300.0, 250.0, 250.0, 250.0],
                ),
            ),
            dtype=np.float64,
        ).reshape(6)
        self.default_md = np.asarray(
            admittance_config.get(
                "md",
                config.get("default_md", [3.0, 3.0, 3.0, 2.0, 2.0, 2.0]),
            ),
            dtype=np.float64,
        ).reshape(6)
        self.admittance_max_translational_error_m = float(
            admittance_config.get(
                "max_translational_error_m",
                config.get("max_translational_error_m", 0.015),
            )
        )
        self.admittance_max_rotational_error_rad = float(
            admittance_config.get(
                "max_rotational_error_rad",
                config.get("max_rotational_error_rad", 0.15),
            )
        )
        self.admittance_max_translational_speed_mps = float(
            admittance_config.get(
                "max_translational_speed_mps",
                config.get("max_translational_speed_mps", 0.05),
            )
        )
        self.admittance_max_rotational_speed_radps = float(
            admittance_config.get(
                "max_rotational_speed_radps",
                config.get("max_rotational_speed_radps", 0.2),
            )
        )
        self.last_action_dxd = np.zeros(6, dtype=np.float64)
        self.last_action_k = self.default_kd.copy()
        self.if_change_k_by_action = bool(config.get("if_change_k_by_action", True))
        self.admittance_action_damping_scale = float(
            config.get("admittance_action_damping_scale", 3.5)
        )
        compensation_gain_cfg = config.get(
            "execution_error_compensation_gain_xyz",
            config.get("execution_error_compensation_gain", 0.0),
        )
        self.execution_error_compensation_gain_xyz = (
            _parse_execution_error_compensation_vector(
                compensation_gain_cfg,
                "execution_error_compensation_gain_xyz",
            )
        )
        compensation_max_cfg = config.get(
            "execution_error_compensation_max_mps_xyz",
            config.get("execution_error_compensation_max_mps", 0.0),
        )
        self.execution_error_compensation_max_mps_xyz = (
            _parse_execution_error_compensation_vector(
                compensation_max_cfg,
                "execution_error_compensation_max_mps_xyz",
            )
        )
        self.execution_error_compensation_gain_6d = (
            self.execution_error_compensation_gain_xyz
        )
        self.execution_error_compensation_max_6d = (
            self.execution_error_compensation_max_mps_xyz
        )
        self.execution_error_compensation_clip_to_action_range = bool(
            config.get("execution_error_compensation_clip_to_action_range", True)
        )
        self.step_dry_run_no_servo = bool(
            config.get("step_dry_run_no_servo", False)
        )
        self.step_dry_run_print_action = bool(
            config.get(
                "step_dry_run_print_action",
                self.step_dry_run_no_servo,
            )
        )
        self.step_wait_mode = str(
            config.get("step_wait_mode", "")
        ).strip().lower()
        if not self.step_wait_mode:
            legacy_wait_for_rl_window = bool(
                config.get("step_wait_for_rl_window", True)
            )
            self.step_wait_mode = (
                "full_window" if legacy_wait_for_rl_window else "none"
            )
        valid_wait_modes = {"none", "applied_once", "full_window"}
        if self.step_wait_mode not in valid_wait_modes:
            raise ValueError(
                "`step_wait_mode` must be one of "
                f"{sorted(valid_wait_modes)}, got {self.step_wait_mode!r}."
            )
        self.step_wait_for_rl_window = self.step_wait_mode == "full_window"

        self.scale_pos = float(config.get("scale_pos", 10.0))
        self.scale_ori = float(config.get("scale_ori", 10.0))
        self.scale_vel = np.asarray(
            config.get("scale_vel", [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
            dtype=np.float64,
        ).reshape(6)
        self.scale_wrench = np.asarray(
            config.get(
                "scale_wrench",
                [1 / 30.0, 1 / 30.0, 1 / 30.0, 1 / 10.0, 1 / 10.0, 1 / 10.0],
            ),
            dtype=np.float64,
        ).reshape(6)
        self.vise_pose_w = np.asarray(
            config.get("vise_pose_w", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        ).reshape(7)
        self.vise_pose_w[3:] = _normalize_quat_wxyz(self.vise_pose_w[3:])

        default_action_min = np.full(self.action_dim, -0.05, dtype=np.float64)
        default_action_max = np.full(self.action_dim, 0.05, dtype=np.float64)
        if self.k_action_dim == 6:
            default_action_min[6:12] = 100.0
            default_action_max[6:12] = 300.0
        self.action_min = np.asarray(
            config.get("action_min", default_action_min),
            dtype=np.float64,
        ).reshape(self.action_dim)
        self.action_max = np.asarray(
            config.get("action_max", default_action_max),
            dtype=np.float64,
        ).reshape(self.action_dim)
        self.action_range = (self.action_min, self.action_max)

        self.eef_dn_controller = CartesianAdmittanceController(
            md=np.diag(self.default_md),
            dd=np.diag(self.default_dd),
            kd=np.diag(self.default_kd),
            dt=self.admittance_dt,
            max_translational_error_m=self.admittance_max_translational_error_m,
            max_rotational_error_rad=self.admittance_max_rotational_error_rad,
            max_translational_speed_mps=self.admittance_max_translational_speed_mps,
            max_rotational_speed_radps=self.admittance_max_rotational_speed_radps,
        )

        self.ctrl_alpha = float(config.get("ctrl_alpha", 1.0))
        self.stop_wrench_norm_threshold = _parse_optional_positive_float(
            config.get("stop_wrench_norm_threshold", None),
            "stop_wrench_norm_threshold",
        )
        self.stop_vise_eef_world_z_diff_threshold = _parse_optional_positive_float(
            config.get("stop_vise_eef_world_z_diff_threshold", None),
            "stop_vise_eef_world_z_diff_threshold",
        )
        self.stop_vise_eef_world_x_diff_threshold = _parse_optional_positive_float(
            config.get("stop_vise_eef_world_x_diff_threshold", None),
            "stop_vise_eef_world_x_diff_threshold",
        )
        self.stop_vise_eef_world_y_diff_threshold = _parse_optional_positive_float(
            config.get("stop_vise_eef_world_y_diff_threshold", None),
            "stop_vise_eef_world_y_diff_threshold",
        )
        self.command_speed = int(config.get("command_speed", 20))
        self.command_block = bool(config.get("command_block", True))
        self.command_prune_by_limits = bool(config.get("command_prune_by_limits", True))
        self.command_trajectory_connect = int(config.get("command_trajectory_connect", 0))
        self.command_follow = bool(config.get("command_follow", True))
        self.command_expand = float(config.get("command_expand", 0.0))
        self.command_timeout_sec = float(config.get("command_timeout_sec", 10.0))
        self.command_interval_sec = float(config.get("command_interval_sec", 0.01))
        self.command_position_tolerance = float(
            config.get("command_position_tolerance", 0.05)
        )
        self.command_stable_reads = int(config.get("command_stable_reads", 2))
        self.command_fk_validation_position_tolerance = float(
            config.get("command_fk_validation_position_tolerance", 1e-6)
        )
        self.command_fk_validation_rotation_tolerance = float(
            config.get("command_fk_validation_rotation_tolerance", 1e-6)
        )
        self.command_transport = str(config.get("command_transport", "canfd")).lower()
        if self.command_transport != "canfd":
            raise ValueError(
                "Only `command_transport='canfd'` is supported in the real-robot RL env."
            )
        self.bias_estimation_duration_sec = float(
            config.get("bias_estimation_duration_sec", 1.0)
        )
        self.bias_estimation_interval_sec = float(
            config.get("bias_estimation_interval_sec", 0.01)
        )
        self.servo_dt_clip_sec = float(
            config.get("servo_dt_clip_sec", max(self.admittance_dt * 1.5, 0.015))
        )
        if self.servo_dt_clip_sec <= 0.0:
            raise ValueError("`servo_dt_clip_sec` must be positive.")
        self.servo_wait_timeout_sec = float(
            config.get("servo_wait_timeout_sec", max(1.0, self.rl_dt * 5.0))
        )
        if self.servo_wait_timeout_sec <= 0.0:
            raise ValueError("`servo_wait_timeout_sec` must be positive.")
        self._controller_initialized = False
        self._last_control_tick = None
        self._next_control_tick = None
        self._servo_lock = threading.Lock()
        self._servo_condition = threading.Condition(self._servo_lock)
        self._servo_stop_event = threading.Event()
        self._servo_thread = None
        self._servo_running = False
        self._target_velocity_cmd = np.zeros(6, dtype=np.float64)
        self._target_kd = self.default_kd.copy()
        self._target_dd = self.default_dd.copy()
        self._if_change_k_active = bool(self.if_change_k_by_action)
        self._target_velocity_seq = 0
        self._latest_applied_target_seq = 0
        self._latest_applied_target_iteration = 0
        self._servo_iteration = 0
        self._servo_dt_records = deque(
            maxlen=max(1000, self.rl_micro_steps * max(self.step_max, 100))
        )
        self._latest_servo_info = self._build_servo_info(
            servo_iteration=0,
            applied_target_seq=0,
            applied_target_iteration=0,
            target_velocity_cmd=np.zeros(6, dtype=np.float64),
            raw_target_velocity_cmd=np.zeros(6, dtype=np.float64),
            execution_velocity_compensation=np.zeros(6, dtype=np.float64),
            command_pose_w=None,
            actual_pose_w=None,
            actual_twist_w=None,
            actual_qpos_6d=np.zeros(6, dtype=np.float64),
            target_joint_6d=np.zeros(6, dtype=np.float64),
            actual_qvel_6d=np.zeros(6, dtype=np.float64),
            actual_qvel_time_sec=0.0,
            actual_pose_time_sec=0.0,
            actual_pose_fd_linear_w=np.zeros(3, dtype=np.float64),
            actual_pose_fd_dt_sec=0.0,
            pose_minus_qvel_time_sec=np.nan,
            wrench_world=np.zeros(6, dtype=np.float64),
            ik_fail=False,
            raw_dt=0.0,
            control_dt=0.0,
            error=None,
            desired_state_raw=np.zeros(6, dtype=np.float64),
            desired_state_limited=np.zeros(6, dtype=np.float64),
            controller_state=np.zeros(6, dtype=np.float64),
            controller_twist=np.zeros(6, dtype=np.float64),
            k_target=self.default_kd.copy(),
            k_applied=self.default_kd.copy(),
            if_change_k=self._if_change_k_active,
            target_translation_clip_m=0.0,
            target_rotation_clip_rad=0.0,
            translational_speed_clip_active=False,
            rotational_speed_clip_active=False,
        )
        self._last_actual_pose_w = None
        self._last_actual_pose_time_sec = None
        self._warned_missing_qvel_feedback = False
        self._latest_feedback_state_for_compensation = None

        self.real_robot_mode = True
        self.reference_backend = "mujoco"
        self.runtime_backend = "ros_real_robot"

    def reset(
        self,
        target_joint_6d=None,
        target_pose_b=None,
        *,
        reset_joint_pose=True,
        reset_gripper=True,
        joint_distance_threshold=1,
        d6_tcp_m=0.1612,
        prune_by_limits=True,
        speed=20,
        block=True,
        trajectory_connect=0,
        dof=None,
        fk_validation_position_tolerance=1e-6,
        fk_validation_rotation_tolerance=1e-6,
        timeout_sec=10.0,
        interval_sec=0.05,
        position_tolerance=0.01,
        stable_reads=2,
        capture_wrench_bias: bool = False,
        return_observation: bool = True,
    ):
        self.stop_servo()
        reset_result = super().reset(
            target_joint_6d=target_joint_6d,
            target_pose_b=target_pose_b,
            reset_joint_pose=reset_joint_pose,
            reset_gripper=reset_gripper,
            joint_distance_threshold=joint_distance_threshold,
            d6_tcp_m=d6_tcp_m,
            prune_by_limits=prune_by_limits,
            speed=speed,
            block=block,
            trajectory_connect=trajectory_connect,
            dof=dof,
            fk_validation_position_tolerance=fk_validation_position_tolerance,
            fk_validation_rotation_tolerance=fk_validation_rotation_tolerance,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )

        self._sync_controller_state_from_robot(reset_timing=True)
        self.last_action_dxd.fill(0.0)
        self.last_action_k = self.default_kd.copy()
        self.eef_dn_controller.set_gains(dd=self.default_dd, kd=self.default_kd)
        with self._servo_condition:
            self._target_kd = self.default_kd.copy()
            self._target_dd = self.default_dd.copy()
            self._if_change_k_active = bool(self.if_change_k_by_action)
        self.i_step = 0

        if capture_wrench_bias:
            self.measure_wrench_tcp_bias()
        else:
            self.wrench_bias_tcp.fill(0.0)

        initial_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(initial_frame.copy())

        if return_observation:
            return self.get_observation()
        return reset_result

    def _clip_velocity_action(self, velocity_cmd: np.ndarray) -> np.ndarray:
        """将 6 维速度动作裁剪到环境允许的控制范围。"""
        velocity_cmd = np.asarray(velocity_cmd, dtype=np.float64).reshape(
            self.control_action_dim
        )
        action_lower = (
            self.action_min[: self.control_action_dim]
            if self.action_min.size >= self.control_action_dim
            else -np.inf
        )
        action_upper = (
            self.action_max[: self.control_action_dim]
            if self.action_max.size >= self.control_action_dim
            else np.inf
        )
        return np.clip(velocity_cmd, action_lower, action_upper)

    def _clip_k_action(self, k_target: np.ndarray) -> np.ndarray:
        """将动作中的 6 维刚度目标裁剪到环境允许范围。"""
        k_target = np.asarray(k_target, dtype=np.float64).reshape(6)
        if self.k_action_dim != 6:
            return self.default_kd.copy()

        k_lower = self.action_min[6:12]
        k_upper = self.action_max[6:12]
        return np.clip(k_target, k_lower, k_upper)

    def _compute_dd_from_k(self, k_target: np.ndarray) -> np.ndarray:
        """根据刚度目标构造与参考环境一致风格的阻尼参数。"""
        k_safe = np.maximum(np.asarray(k_target, dtype=np.float64).reshape(6), 1e-3)
        md_diag = np.diag(self.eef_dn_controller.Md).astype(np.float64, copy=False)
        return self.admittance_action_damping_scale * np.sqrt(md_diag * k_safe)

    def _set_target_admittance(self, k_target: np.ndarray, *, if_change_k: bool) -> np.ndarray:
        """
        更新后台导纳控制线程将要使用的目标增益。

        返回值是实际要应用到控制器的刚度向量：
        - 若 `if_change_k=True`，返回动作提供的 `k_target`
        - 若 `if_change_k=False`，返回默认刚度 `default_kd`
        """
        if bool(if_change_k):
            applied_k = np.maximum(np.asarray(k_target, dtype=np.float64).reshape(6), 1e-3)
            applied_dd = self._compute_dd_from_k(applied_k)
        else:
            applied_k = self.default_kd.copy()
            applied_dd = self.default_dd.copy()

        with self._servo_condition:
            self._target_kd = applied_k.copy()
            self._target_dd = applied_dd.copy()
            self._if_change_k_active = bool(if_change_k)
            self._servo_condition.notify_all()

        return applied_k

    def _set_target_control_action(
        self,
        velocity_cmd: np.ndarray,
        *,
        k_target: np.ndarray,
        if_change_k: bool,
    ) -> tuple[int, np.ndarray]:
        """
        原子更新一步控制所需的速度目标和导纳目标。

        这样可以保证后台 servo 线程在同一个目标序号下读取到一致的
        `velocity_cmd` 与 `Kd/Dd` 配置，避免它们跨周期错位。
        """
        velocity_cmd = self._clip_velocity_action(velocity_cmd)

        if bool(if_change_k):
            applied_k = np.maximum(np.asarray(k_target, dtype=np.float64).reshape(6), 1e-3)
            applied_dd = self._compute_dd_from_k(applied_k)
        else:
            applied_k = self.default_kd.copy()
            applied_dd = self.default_dd.copy()

        with self._servo_condition:
            self._target_velocity_cmd = velocity_cmd.copy()
            self._target_kd = applied_k.copy()
            self._target_dd = applied_dd.copy()
            self._if_change_k_active = bool(if_change_k)
            self._target_velocity_seq += 1
            target_seq = int(self._target_velocity_seq)
            self._servo_condition.notify_all()

        return target_seq, applied_k

    def parse_action(self, action) -> dict:
        """
        解析策略输出的动作向量。

        约定如下：
        - 前 6 维：机械臂末端 6 维速度指令
        - 第 7~12 维：导纳刚度 `Kd` 的目标值
        - 剩余维度：保留附加动作，本环境当前不直接使用，但会原样保留在 info 中
        """
        action_array = np.asarray(action, dtype=np.float64).reshape(-1)
        if action_array.size < self.control_action_dim:
            raise ValueError("`action` must contain at least 6 velocity elements.")
        if np.any(~np.isfinite(action_array)):
            raise ValueError("`action` contains NaN or Inf values.")

        raw_velocity_cmd = action_array[: self.control_action_dim].copy()
        velocity_cmd = self._clip_velocity_action(raw_velocity_cmd)

        if self.k_action_dim == 6 and action_array.size >= 12:
            raw_k_target = action_array[6:12].copy()
            k_target = self._clip_k_action(raw_k_target)
            aux_action = action_array[12:].copy()
        else:
            raw_k_target = self.default_kd.copy()
            k_target = self.default_kd.copy()
            aux_action = action_array[self.control_action_dim :].copy()

        return {
            "raw_action": action_array.copy(),
            "raw_velocity_cmd": raw_velocity_cmd,
            "velocity_cmd": velocity_cmd,
            "raw_k_target": raw_k_target,
            "k_target": k_target,
            "aux_action": aux_action,
        }

    def step(self, action, if_change_k: bool | None = None):
        if not self._controller_initialized:
            self.reset(capture_wrench_bias=False)

        parsed_action = self.parse_action(action)
        velocity_cmd = parsed_action["velocity_cmd"]
        use_action_k = (
            self.if_change_k_by_action if if_change_k is None else bool(if_change_k)
        )
        loop_start_tick = time.perf_counter()

        if self.step_dry_run_no_servo:
            target_seq, applied_k = self._set_target_control_action(
                velocity_cmd,
                k_target=parsed_action["k_target"],
                if_change_k=use_action_k,
            )
            applied_iteration = 0
            target_iteration = 0
            servo_info = self.get_latest_servo_info()

            if self.step_dry_run_print_action:
                print(
                    "[RLEnv.step][dry_run] "
                    f"raw_action={np.array2string(parsed_action['raw_action'], precision=4)} "
                    f"velocity_cmd={np.array2string(parsed_action['velocity_cmd'], precision=4)} "
                    f"k_target={np.array2string(parsed_action['k_target'], precision=4)} "
                    f"k_applied={np.array2string(applied_k, precision=4)} "
                    f"if_change_k={use_action_k}"
                )
        else:
            self.start_servo(sync_from_robot=False)
            target_seq, applied_k = self._set_target_control_action(
                velocity_cmd,
                k_target=parsed_action["k_target"],
                if_change_k=use_action_k,
            )
            if self.step_wait_mode == "full_window":
                applied_iteration = self._wait_for_target_velocity_applied(
                    target_seq,
                    timeout_sec=self.servo_wait_timeout_sec,
                )
                target_iteration = applied_iteration + self.rl_micro_steps - 1
                self._wait_for_servo_iteration(
                    target_iteration,
                    timeout_sec=self.servo_wait_timeout_sec,
                )
            elif self.step_wait_mode == "applied_once":
                applied_iteration = self._wait_for_target_velocity_applied(
                    target_seq,
                    timeout_sec=self.servo_wait_timeout_sec,
                )
                target_iteration = applied_iteration
            else:
                latest_servo_info = self.get_latest_servo_info()
                applied_iteration = int(
                    latest_servo_info.get("applied_target_iteration", 0)
                )
                target_iteration = int(
                    latest_servo_info.get("servo_iteration", applied_iteration)
                )
            servo_info = self.get_latest_servo_info()

        self.last_action_dxd = velocity_cmd.copy()
        self.last_action_k = parsed_action["k_target"].copy()
        self.i_step += 1

        current_frame = self._get_single_frame()
        self.obs_history.append(current_frame.copy())
        next_obs = self.get_observation()

        if self.step_dry_run_no_servo or self.step_wait_mode != "full_window":
            microstep_dt = np.asarray([], dtype=np.float64)
            microstep_dt_raw = np.asarray([], dtype=np.float64)
        else:
            microstep_dt, microstep_dt_raw = self._collect_servo_dt_samples(
                start_iteration=applied_iteration,
                end_iteration=target_iteration,
            )

        reward = 0.0
        time_limit = self.i_step >= self.step_max
        actual_pose_w = np.asarray(
            servo_info["actual_pose_w"],
            dtype=np.float64,
        ).reshape(7)
        actual_twist_w = np.asarray(
            servo_info["actual_twist_w"],
            dtype=np.float64,
        ).reshape(6)
        wrench_world = np.asarray(
            servo_info["wrench_world"],
            dtype=np.float64,
        ).reshape(6)
        wrench_world_norm = float(np.linalg.norm(wrench_world))
        vise_eef_world_x_diff = float(
            np.abs(float(self.vise_pose_w[0]) - float(actual_pose_w[0]))
        )
        vise_eef_world_y_diff = float(
            np.abs(float(self.vise_pose_w[1]) - float(actual_pose_w[1]))
        )
        vise_eef_world_z_diff = float(
            np.abs(float(self.vise_pose_w[2]) - float(actual_pose_w[2]))
        )
        wrench_limit_stop = bool(
            self.stop_wrench_norm_threshold is not None
            and wrench_world_norm > self.stop_wrench_norm_threshold
        )
        vise_eef_world_x_diff_stop = bool(
            self.stop_vise_eef_world_x_diff_threshold is not None
            and vise_eef_world_x_diff < self.stop_vise_eef_world_x_diff_threshold
        )
        vise_eef_world_y_diff_stop = bool(
            self.stop_vise_eef_world_y_diff_threshold is not None
            and vise_eef_world_y_diff < self.stop_vise_eef_world_y_diff_threshold
        )
        vise_eef_world_z_diff_stop = bool(
            self.stop_vise_eef_world_z_diff_threshold is not None
            and vise_eef_world_z_diff < self.stop_vise_eef_world_z_diff_threshold
        )
        vise_eef_world_pos_thresholds_enabled = [
            self.stop_vise_eef_world_x_diff_threshold is not None,
            self.stop_vise_eef_world_y_diff_threshold is not None,
            self.stop_vise_eef_world_z_diff_threshold is not None,
        ]
        vise_eef_world_pos_stop = bool(
            any(vise_eef_world_pos_thresholds_enabled)
            and (not vise_eef_world_pos_thresholds_enabled[0] or vise_eef_world_x_diff_stop)
            and (not vise_eef_world_pos_thresholds_enabled[1] or vise_eef_world_y_diff_stop)
            and (not vise_eef_world_pos_thresholds_enabled[2] or vise_eef_world_z_diff_stop)
        )
        done = bool(
            servo_info["ik_fail"]
            or servo_info["servo_error"] is not None
            or wrench_limit_stop
            or vise_eef_world_pos_stop
            or time_limit
        )
        applied_k_info = np.asarray(
            servo_info.get("k_applied", applied_k),
            dtype=np.float64,
        ).reshape(6)
        info = {
            "raw_action": parsed_action["raw_action"],
            "raw_velocity_cmd": parsed_action["raw_velocity_cmd"],
            "raw_k_target": parsed_action["raw_k_target"],
            "ik_fail": bool(servo_info["ik_fail"]),
            "servo_error": servo_info["servo_error"],
            "time_limit": time_limit,
            "wrench_limit_stop": wrench_limit_stop,
            "vise_eef_world_pos_stop": vise_eef_world_pos_stop,
            "vise_eef_world_x_diff_stop": vise_eef_world_x_diff_stop,
            "vise_eef_world_y_diff_stop": vise_eef_world_y_diff_stop,
            "vise_eef_world_z_diff_stop": vise_eef_world_z_diff_stop,
            "wrench_world_norm": wrench_world_norm,
            "vise_eef_world_x_diff": vise_eef_world_x_diff,
            "vise_eef_world_y_diff": vise_eef_world_y_diff,
            "vise_eef_world_z_diff": vise_eef_world_z_diff,
            "stop_wrench_norm_threshold": self.stop_wrench_norm_threshold,
            "stop_vise_eef_world_x_diff_threshold": self.stop_vise_eef_world_x_diff_threshold,
            "stop_vise_eef_world_y_diff_threshold": self.stop_vise_eef_world_y_diff_threshold,
            "stop_vise_eef_world_z_diff_threshold": self.stop_vise_eef_world_z_diff_threshold,
            "velocity_cmd": velocity_cmd.copy(),
            "applied_velocity_cmd": np.asarray(
                servo_info.get("target_velocity_cmd", velocity_cmd),
                dtype=np.float64,
            ).reshape(6),
            "raw_target_velocity_cmd": np.asarray(
                servo_info.get("raw_target_velocity_cmd", velocity_cmd),
                dtype=np.float64,
            ).reshape(6),
            "execution_velocity_compensation": np.asarray(
                servo_info.get(
                    "execution_velocity_compensation",
                    np.zeros(6, dtype=np.float64),
                ),
                dtype=np.float64,
            ).reshape(6),
            "dry_run_no_servo": bool(self.step_dry_run_no_servo),
            "step_wait_mode": self.step_wait_mode,
            "step_wait_for_rl_window": bool(self.step_wait_for_rl_window),
            "if_change_k": bool(use_action_k),
            "k": parsed_action["k_target"].copy(),
            "k_target": parsed_action["k_target"].copy(),
            "k_applied_final": applied_k_info.copy(),
            "k_applied_min": applied_k_info.copy(),
            "k_applied_max": applied_k_info.copy(),
            "desired_state_raw_w": np.asarray(
                servo_info.get("desired_state_raw_w", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "desired_state_limited_w": np.asarray(
                servo_info.get(
                    "desired_state_limited_w",
                    np.zeros(6, dtype=np.float64),
                ),
                dtype=np.float64,
            ).reshape(6),
            "controller_state_w": np.asarray(
                servo_info.get("controller_state_w", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "controller_twist_w": np.asarray(
                servo_info.get("controller_twist_w", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "target_translation_clip_m": float(
                servo_info.get("target_translation_clip_m", 0.0)
            ),
            "target_rotation_clip_rad": float(
                servo_info.get("target_rotation_clip_rad", 0.0)
            ),
            "translational_speed_clip_active": bool(
                servo_info.get("translational_speed_clip_active", False)
            ),
            "rotational_speed_clip_active": bool(
                servo_info.get("rotational_speed_clip_active", False)
            ),
            "aux_action": parsed_action["aux_action"],
            "target_velocity_seq": target_seq,
            "applied_target_iteration": int(applied_iteration),
            "servo_iteration": int(servo_info["servo_iteration"]),
            "command_pose_w": (
                None
                if servo_info["command_pose_w"] is None
                else np.asarray(servo_info["command_pose_w"], dtype=np.float64).copy()
            ),
            "actual_pose_w": np.asarray(
                actual_pose_w,
                dtype=np.float64,
            ).reshape(7),
            "actual_twist_w": np.asarray(
                actual_twist_w,
                dtype=np.float64,
            ).reshape(6),
            "actual_qpos_6d": np.asarray(
                servo_info.get("actual_qpos_6d", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "target_joint_6d": np.asarray(
                servo_info.get("target_joint_6d", np.zeros(6, dtype=np.float64)),
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_6d": np.asarray(
                servo_info["actual_qvel_6d"],
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_time_sec": float(
                servo_info.get("actual_qvel_time_sec", 0.0)
            ),
            "actual_pose_time_sec": float(
                servo_info.get("actual_pose_time_sec", 0.0)
            ),
            "actual_pose_fd_linear_w": np.asarray(
                servo_info.get(
                    "actual_pose_fd_linear_w",
                    np.zeros(3, dtype=np.float64),
                ),
                dtype=np.float64,
            ).reshape(3),
            "actual_pose_fd_dt_sec": float(
                servo_info.get("actual_pose_fd_dt_sec", 0.0)
            ),
            "pose_minus_qvel_time_sec": float(
                servo_info.get("pose_minus_qvel_time_sec", float("nan"))
            ),
            "wrench_world": np.asarray(
                wrench_world,
                dtype=np.float64,
            ).reshape(6),
            "command_transport": self.command_transport,
            "command_block": self.command_block,
            "command_follow": self.command_follow,
            "command_expand": self.command_expand,
            "command_trajectory_connect": self.command_trajectory_connect,
            "servo_running": self.servo_running,
            "microstep_dt": microstep_dt,
            "microstep_dt_raw": microstep_dt_raw,
            "servo_control_dt_sec": float(servo_info["control_dt_sec"]),
            "servo_raw_dt_sec": float(servo_info["raw_dt_sec"]),
            "step_wall_time_sec": float(time.perf_counter() - loop_start_tick),
        }
        return next_obs, reward, done, info

    def run_async_policy_loop(
        self,
        *,
        policy,
        total_steps: int,
        result_queue,
        stop_event,
        if_change_k: bool | None = None,
        policy_period_sec: float | None = None,
    ) -> None:
        """
        以固定 `rl_dt` 节拍运行异步策略循环。

        这个循环只负责：
        - 按节拍读取观测
        - 调用 `policy.act(...)` 计算动作
        - 调用 `env.step(action)` 非阻塞地下发最新动作

        导纳 / servo 的细粒度积分仍由后台 servo 线程按 `admittance_dt`
        独立执行。调用方通过 `result_queue` 获取每步的原始执行结果。
        """
        total_steps = int(total_steps)
        if total_steps < 0:
            raise ValueError("`total_steps` must be non-negative.")

        if policy_period_sec is None:
            policy_period_sec = self.rl_dt
        else:
            policy_period_sec = float(policy_period_sec)

        if policy_period_sec <= 0.0:
            raise ValueError("`policy_period_sec` must be positive.")

        loop_start_tick = time.perf_counter()
        next_policy_tick = loop_start_tick

        try:
            for step_idx in range(total_steps):
                if stop_event.is_set():
                    result_queue.put(
                        {
                            "type": "stopped",
                            "step_idx": step_idx,
                        }
                    )
                    return

                sleep_sec = next_policy_tick - time.perf_counter()
                if sleep_sec > 0.0:
                    stop_event.wait(timeout=sleep_sec)
                    if stop_event.is_set():
                        result_queue.put(
                            {
                                "type": "stopped",
                                "step_idx": step_idx,
                            }
                        )
                        return

                tick_start = time.perf_counter()
                schedule_lag_sec = max(0.0, tick_start - next_policy_tick)

                obs = self.get_observation(flatten=True)
                infer_start = time.perf_counter()
                action_info = policy.act(obs, return_info=True)
                infer_time_sec = time.perf_counter() - infer_start

                step_start = time.perf_counter()
                next_obs, reward, done, info = self.step(
                    action_info["raw_action"],
                    if_change_k=if_change_k,
                )
                step_wall_time_sec = time.perf_counter() - step_start

                result_queue.put(
                    {
                        "type": "step",
                        "step_idx": step_idx + 1,
                        "obs": obs,
                        "action_info": action_info,
                        "policy_timing": dict(action_info.get("timing", {})),
                        "next_obs": next_obs,
                        "reward": reward,
                        "done": done,
                        "info": info,
                        "loop_elapsed_sec": float(step_start - loop_start_tick),
                        "schedule_lag_sec": schedule_lag_sec,
                        "infer_time_sec": infer_time_sec,
                        "step_wall_time_sec": step_wall_time_sec,
                    }
                )

                next_policy_tick += policy_period_sec
                now_after_step = time.perf_counter()
                if next_policy_tick <= now_after_step:
                    missed_ticks = (
                        int((now_after_step - next_policy_tick) // policy_period_sec) + 1
                    )
                    next_policy_tick += missed_ticks * policy_period_sec

                if done:
                    result_queue.put(
                        {
                            "type": "done",
                            "step_idx": step_idx + 1,
                            "info": info,
                            "loop_elapsed_sec": float(step_start - loop_start_tick),
                        }
                    )
                    return

            result_queue.put(
                {
                    "type": "finished",
                    "step_idx": total_steps,
                }
            )
        except Exception as exc:
            result_queue.put(
                {
                    "type": "error",
                    "error": exc,
                    "step_idx": None,
                }
            )

    def _wrench_tcp_to_world(self, wrench_tcp) -> np.ndarray:
        """Rotate a TCP-frame wrench into the world frame without point shift."""
        wrench_tcp = np.asarray(wrench_tcp, dtype=np.float64).reshape(6)
        tcp_pose_b, _ = self.get_tcp_pose_base_state()
        rot_base_from_tcp = quat2mat_wxyz(tcp_pose_b[3:])

        wrench_base = np.empty(6, dtype=np.float64)
        wrench_base[:3] = rot_base_from_tcp @ wrench_tcp[:3]
        wrench_base[3:] = rot_base_from_tcp @ wrench_tcp[3:]

        wrench_world = np.empty(6, dtype=np.float64)
        wrench_world[:3] = self.rot_world_from_base @ wrench_base[:3]
        wrench_world[3:] = self.rot_world_from_base @ wrench_base[3:]
        return wrench_world

    def _get_wrench_world_filtered_clean(self) -> np.ndarray:
        wrench_tcp, _ = self.get_wrench_tcp_filtered_state()
        wrench_tcp = np.asarray(wrench_tcp, dtype=np.float64).reshape(6)
        wrench_tcp_clean = wrench_tcp - self.wrench_bias_tcp
        return self._wrench_tcp_to_world(wrench_tcp_clean)

    def measure_wrench_tcp_bias(
        self,
        duration_sec: float | None = None,
        sample_interval_sec: float | None = None,
        *,
        reset_controller_timing: bool = True,
    ) -> dict:
        """
        让机械臂保持静止一段时间，估计 TCP 系滤波六维力偏置。

        该函数不会主动移动机械臂，只是在当前位置持续读取
        `get_wrench_tcp_filtered_state()`，并以时间平均值作为 `self.wrench_bias_tcp`。
        """
        was_servo_running = self.servo_running
        if was_servo_running:
            self.stop_servo()

        duration_sec = (
            self.bias_estimation_duration_sec
            if duration_sec is None
            else float(duration_sec)
        )
        sample_interval_sec = (
            self.bias_estimation_interval_sec
            if sample_interval_sec is None
            else float(sample_interval_sec)
        )

        if duration_sec <= 0.0:
            raise ValueError("`duration_sec` must be positive.")
        if sample_interval_sec <= 0.0:
            raise ValueError("`sample_interval_sec` must be positive.")

        self._sync_controller_state_from_robot(reset_timing=reset_controller_timing)
        self.last_action_dxd.fill(0.0)
        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)

        samples = []
        timestamps = []
        start_time = time.perf_counter()
        next_sample_time = start_time

        while True:
            now = time.perf_counter()
            elapsed = now - start_time
            if elapsed >= duration_sec and samples:
                break

            wrench_tcp, wrench_time = self.get_wrench_tcp_filtered_state()
            samples.append(np.asarray(wrench_tcp, dtype=np.float64).reshape(6))
            timestamps.append(np.asarray(wrench_time, dtype=np.float64).copy())

            next_sample_time += sample_interval_sec
            sleep_sec = next_sample_time - time.perf_counter()
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)
            else:
                next_sample_time = time.perf_counter()

        samples_array = np.asarray(samples, dtype=np.float64)
        bias_mean = np.mean(samples_array, axis=0)
        bias_std = np.std(samples_array, axis=0)
        self.wrench_bias_tcp[:] = bias_mean
        self.ctrl_f_ext_filtered = self.wrench_world_filtered_clean.copy()

        if was_servo_running:
            self.start_servo(sync_from_robot=True)

        bias_world_at_capture = self._wrench_tcp_to_world(bias_mean)

        return {
            "wrench_bias": bias_mean.copy(),
            "wrench_bias_std": bias_std.copy(),
            "wrench_bias_tcp": bias_mean.copy(),
            "wrench_bias_tcp_std": bias_std.copy(),
            "wrench_bias_world_at_capture": bias_world_at_capture.copy(),
            "num_samples": int(samples_array.shape[0]),
            "duration_sec": float(time.perf_counter() - start_time),
            "sample_interval_sec": sample_interval_sec,
            "timestamps": timestamps,
            "samples": samples_array,
        }

    def measure_wrench_world_bias(
        self,
        duration_sec: float | None = None,
        sample_interval_sec: float | None = None,
        *,
        reset_controller_timing: bool = True,
    ) -> dict:
        """
        Backward-compatible wrapper.

        The bias is now estimated and stored in the TCP frame, which matches the
        sensor mounting. Returned `wrench_bias` values are therefore TCP-frame
        bias; use `wrench_bias_world_at_capture` if you need the same bias
        expressed in the world frame at the capture pose.
        """
        return self.measure_wrench_tcp_bias(
            duration_sec=duration_sec,
            sample_interval_sec=sample_interval_sec,
            reset_controller_timing=reset_controller_timing,
        )

    def stop_and_hold(
        self,
        *,
        speed: int | None = None,
        timeout_sec: float = 3.0,
        interval_sec: float = 0.05,
        position_tolerance: float = 0.05,
        stable_reads: int = 2,
    ):
        """
        发送当前位置保持命令，尽量让机械臂在退出前稳定停住。

        这不是底层急停，只是读取当前关节反馈后，再用阻塞模式重发一次
        “保持当前位置”的关节命令。
        """
        self.stop_servo()

        if self.node is None or self._commander is None:
            return None

        current_qpos, _ = self.get_qpos_state()
        current_qpos = np.asarray(current_qpos, dtype=np.float64).reshape(self.arm_joint_num)

        self.last_action_dxd.fill(0.0)
        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)
        self._sync_controller_state_from_robot(reset_timing=True)

        return self.move_arm_joints(
            target_joint=current_qpos,
            speed=self.command_speed if speed is None else int(speed),
            block=True,
            trajectory_connect=0,
            dof=self.arm_joint_num,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )

    def _sync_controller_state_from_robot(self, *, reset_timing: bool) -> None:
        current_pose_w, _ = self.get_eef_pose_world_state()
        current_twist_w, _ = self.get_eef_vel_world()
        current_state = _pose_wxyz_to_state(current_pose_w)
        current_twist_w = np.asarray(current_twist_w, dtype=np.float64).reshape(6)

        self.xd = current_state.copy()
        self.dxd.fill(0.0)
        self.dxd_prev.fill(0.0)
        self.ctrl_f_ext_filtered.fill(0.0)
        self.eef_dn_controller.reset(x_c=current_state, x_c_dot=current_twist_w)
        self._controller_initialized = True

        if reset_timing:
            now = time.perf_counter()
            self._last_control_tick = now
            self._next_control_tick = now + self.admittance_dt

    def _copy_feedback_state(self, feedback_state: dict | None) -> dict | None:
        if feedback_state is None:
            return None
        copied = {}
        for key, value in feedback_state.items():
            if isinstance(value, np.ndarray):
                copied[key] = value.copy()
            else:
                copied[key] = value
        return copied

    def _compute_execution_velocity_compensation(
        self,
        *,
        feedback_state: dict | None,
        previous_command_pose_w,
    ) -> np.ndarray:
        compensation = np.zeros(6, dtype=np.float64)
        if (
            feedback_state is None
            or previous_command_pose_w is None
            or np.all(self.execution_error_compensation_gain_xyz <= 0.0)
            or np.all(self.execution_error_compensation_max_mps_xyz <= 0.0)
        ):
            return compensation

        previous_command_pose_w = np.asarray(
            previous_command_pose_w,
            dtype=np.float64,
        ).reshape(7)
        actual_pose_w = np.asarray(
            feedback_state["actual_pose_w"],
            dtype=np.float64,
        ).reshape(7)
        command_pose_pos_err_w = previous_command_pose_w[:3] - actual_pose_w[:3]
        rot_command_world_from_local = quat2mat_wxyz(previous_command_pose_w[3:])
        rot_actual_world_from_local = quat2mat_wxyz(actual_pose_w[3:])
        rot_err_world = (
            rot_command_world_from_local @ rot_actual_world_from_local.T
        )
        command_pose_rot_err_w = _quat_wxyz_to_rotvec(mat2quat_wxyz(rot_err_world))
        command_pose_err_w = np.concatenate(
            [command_pose_pos_err_w, command_pose_rot_err_w],
            axis=0,
        )
        compensation = (
            self.execution_error_compensation_gain_xyz * command_pose_err_w
        )
        compensation = np.clip(
            compensation,
            -self.execution_error_compensation_max_mps_xyz,
            self.execution_error_compensation_max_mps_xyz,
        )
        return compensation

    def _policy_velocity_local_to_world(
        self,
        velocity_cmd_local,
        *,
        feedback_state: dict | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        velocity_cmd_local = np.asarray(
            velocity_cmd_local,
            dtype=np.float64,
        ).reshape(6)
        if feedback_state is None:
            return velocity_cmd_local.copy(), np.eye(3, dtype=np.float64)

        actual_pose_w = np.asarray(
            feedback_state["actual_pose_w"],
            dtype=np.float64,
        ).reshape(7)
        rot_world_from_local = quat2mat_wxyz(actual_pose_w[3:])
        velocity_cmd_world = _rotate_spatial_to_world(
            rot_world_from_local,
            velocity_cmd_local,
        )
        return velocity_cmd_world, rot_world_from_local

    def _sleep_until(self, deadline: float, *, stop_event=None) -> bool:
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return True
            if remaining > 0.002:
                wait_sec = remaining - 0.001
            else:
                wait_sec = min(remaining, 0.001)

            if stop_event is None:
                time.sleep(wait_sec)
            else:
                stop_event.wait(wait_sec)

    @staticmethod
    def _scalarize_time_value(time_value) -> float:
        time_array = np.atleast_1d(np.asarray(time_value, dtype=np.float64)).reshape(-1)
        if time_array.size == 0:
            return 0.0
        return float(time_array[0])

    def _compute_pose_fd_linear_velocity(
        self,
        pose_w,
        pose_time_sec: float,
    ) -> tuple[np.ndarray, float]:
        pose_w = np.asarray(pose_w, dtype=np.float64).reshape(7)
        pose_time_sec = float(pose_time_sec)
        fd_linear_w = np.zeros(3, dtype=np.float64)
        fd_dt_sec = 0.0

        last_pose_w = self._last_actual_pose_w
        last_pose_time_sec = self._last_actual_pose_time_sec
        if (
            last_pose_w is not None
            and last_pose_time_sec is not None
            and pose_time_sec > last_pose_time_sec + 1e-9
        ):
            fd_dt_sec = pose_time_sec - last_pose_time_sec
            fd_linear_w = (pose_w[:3] - last_pose_w[:3]) / fd_dt_sec

        if pose_time_sec > 0.0:
            self._last_actual_pose_w = pose_w.copy()
            self._last_actual_pose_time_sec = pose_time_sec

        return fd_linear_w, fd_dt_sec

    def _read_actual_feedback_state(self) -> dict:
        actual_pose_w, actual_pose_time = self.get_eef_pose_world_state()
        actual_pose_time_sec = self._scalarize_time_value(actual_pose_time)

        qpos_6d, _ = self.get_qpos_state_6d()
        actual_qvel_6d, actual_qvel_time = self.get_qvel_state_6d()
        actual_qvel_time_sec = self._scalarize_time_value(actual_qvel_time)
        actual_twist_w, _ = self.get_eef_vel_world(
            q_6d=qpos_6d,
            qvel_6d=actual_qvel_6d,
        )

        actual_pose_fd_linear_w, actual_pose_fd_dt_sec = (
            self._compute_pose_fd_linear_velocity(
                actual_pose_w,
                actual_pose_time_sec,
            )
        )

        if actual_qvel_time_sec <= 0.0 and not self._warned_missing_qvel_feedback:
            print(
                "Warning: `/left/rm_driver/udp_joint_speed` has not produced a valid "
                "timestamp yet. `actual_twist_w` may stay zero because it is computed "
                "from qvel feedback via the Jacobian."
            )
            self._warned_missing_qvel_feedback = True

        pose_minus_qvel_time_sec = float("nan")
        if actual_pose_time_sec > 0.0 and actual_qvel_time_sec > 0.0:
            pose_minus_qvel_time_sec = actual_pose_time_sec - actual_qvel_time_sec

        return {
            "actual_pose_w": np.asarray(actual_pose_w, dtype=np.float64).reshape(7),
            "actual_twist_w": np.asarray(actual_twist_w, dtype=np.float64).reshape(6),
            "actual_qpos_6d": np.asarray(qpos_6d, dtype=np.float64).reshape(6),
            "actual_qvel_6d": np.asarray(actual_qvel_6d, dtype=np.float64).reshape(6),
            "actual_qvel_time_sec": float(actual_qvel_time_sec),
            "actual_pose_time_sec": float(actual_pose_time_sec),
            "actual_pose_fd_linear_w": np.asarray(
                actual_pose_fd_linear_w,
                dtype=np.float64,
            ).reshape(3),
            "actual_pose_fd_dt_sec": float(actual_pose_fd_dt_sec),
            "pose_minus_qvel_time_sec": float(pose_minus_qvel_time_sec),
        }

    def start_servo(self, *, sync_from_robot: bool = True) -> None:
        if sync_from_robot or not self._controller_initialized:
            self._sync_controller_state_from_robot(reset_timing=True)

        with self._servo_condition:
            thread_alive = self._servo_thread is not None and self._servo_thread.is_alive()
            if thread_alive:
                return

            self._servo_stop_event.clear()
            self._servo_running = True
            self._target_velocity_cmd.fill(0.0)
            self._target_velocity_seq += 1
            self._latest_applied_target_seq = self._target_velocity_seq
            self._latest_applied_target_iteration = 0
            self._servo_iteration = 0
            self._servo_dt_records.clear()
            self._last_actual_pose_w = None
            self._last_actual_pose_time_sec = None
            feedback_state = self._read_actual_feedback_state()
            self._latest_feedback_state_for_compensation = self._copy_feedback_state(
                feedback_state
            )
            self._latest_servo_info = self._build_servo_info(
                servo_iteration=0,
                applied_target_seq=self._latest_applied_target_seq,
                applied_target_iteration=0,
                target_velocity_cmd=self._target_velocity_cmd.copy(),
                raw_target_velocity_cmd=self._target_velocity_cmd.copy(),
                execution_velocity_compensation=np.zeros(6, dtype=np.float64),
                command_pose_w=_state_to_pose_wxyz(self.xd),
                actual_pose_w=feedback_state["actual_pose_w"],
                actual_twist_w=feedback_state["actual_twist_w"],
                actual_qpos_6d=feedback_state["actual_qpos_6d"],
                target_joint_6d=np.zeros(6, dtype=np.float64),
                actual_qvel_6d=feedback_state["actual_qvel_6d"],
                actual_qvel_time_sec=feedback_state["actual_qvel_time_sec"],
                actual_pose_time_sec=feedback_state["actual_pose_time_sec"],
                actual_pose_fd_linear_w=feedback_state["actual_pose_fd_linear_w"],
                actual_pose_fd_dt_sec=feedback_state["actual_pose_fd_dt_sec"],
                pose_minus_qvel_time_sec=feedback_state["pose_minus_qvel_time_sec"],
                wrench_world=self.ctrl_f_ext_filtered.copy(),
                ik_fail=False,
                raw_dt=0.0,
                control_dt=0.0,
                error=None,
                desired_state_raw=self.xd.copy(),
                desired_state_limited=self.xd.copy(),
                controller_state=self.eef_dn_controller.x_c.copy(),
                controller_twist=self.eef_dn_controller.x_c_dot.copy(),
                k_target=self._target_kd.copy(),
                k_applied=np.diag(self.eef_dn_controller.Kd).copy(),
                if_change_k=self._if_change_k_active,
                target_translation_clip_m=0.0,
                target_rotation_clip_rad=0.0,
                translational_speed_clip_active=False,
                rotational_speed_clip_active=False,
            )
            self._servo_thread = threading.Thread(
                target=self._servo_loop,
                name="rl_env_servo",
                daemon=True,
            )
            self._servo_thread.start()

    def stop_servo(self, *, timeout_sec: float = 1.0) -> None:
        with self._servo_condition:
            self._target_velocity_cmd.fill(0.0)
            self._target_velocity_seq += 1
            thread = self._servo_thread
            self._servo_stop_event.set()
            self._servo_condition.notify_all()

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_sec)

        with self._servo_condition:
            if thread is None or not thread.is_alive():
                self._servo_thread = None
                self._servo_running = False
            self._servo_condition.notify_all()

    def set_target_velocity(self, velocity_cmd) -> int:
        velocity_cmd = np.asarray(velocity_cmd, dtype=np.float64).reshape(
            self.control_action_dim
        )
        if np.any(~np.isfinite(velocity_cmd)):
            raise ValueError("`velocity_cmd` contains NaN or Inf values.")

        velocity_cmd = self._clip_velocity_action(velocity_cmd)

        with self._servo_condition:
            self._target_velocity_cmd = velocity_cmd.copy()
            self._target_velocity_seq += 1
            target_seq = int(self._target_velocity_seq)
            self._servo_condition.notify_all()
            return target_seq

    def get_latest_servo_info(self) -> dict:
        with self._servo_condition:
            return self._copy_servo_info(self._latest_servo_info)

    @property
    def servo_running(self) -> bool:
        with self._servo_condition:
            return bool(self._servo_running)

    def _servo_loop(self) -> None:
        last_tick = time.perf_counter()
        next_tick = last_tick + self.admittance_dt

        try:
            while not self._servo_stop_event.is_set():
                if not self._sleep_until(next_tick, stop_event=self._servo_stop_event):
                    break

                tick = time.perf_counter()
                raw_dt = max(tick - last_tick, 1e-6)
                control_dt = min(raw_dt, self.servo_dt_clip_sec)
                self.eef_dn_controller.dt = control_dt

                with self._servo_condition:
                    target_velocity_cmd_local = self._target_velocity_cmd.copy()
                    target_seq = int(self._target_velocity_seq)
                    target_kd = self._target_kd.copy()
                    target_dd = self._target_dd.copy()
                    if_change_k_active = bool(self._if_change_k_active)
                    feedback_state_for_transform = self._copy_feedback_state(
                        self._latest_feedback_state_for_compensation
                    )
                    previous_command_pose_w = (
                        None
                        if self._latest_servo_info.get("command_pose_w") is None
                        else np.asarray(
                            self._latest_servo_info["command_pose_w"],
                            dtype=np.float64,
                        ).copy()
                    )

                target_velocity_cmd_world, rot_world_from_local = (
                    self._policy_velocity_local_to_world(
                        target_velocity_cmd_local,
                        feedback_state=feedback_state_for_transform,
                    )
                )
                execution_velocity_compensation_world = (
                    self._compute_execution_velocity_compensation(
                        feedback_state=self._latest_feedback_state_for_compensation,
                        previous_command_pose_w=previous_command_pose_w,
                    )
                )
                execution_velocity_compensation_local = _rotate_spatial_to_local(
                    rot_world_from_local,
                    execution_velocity_compensation_world,
                )
                compensated_target_velocity_cmd_local = (
                    target_velocity_cmd_local + execution_velocity_compensation_local
                )
                if self.execution_error_compensation_clip_to_action_range:
                    compensated_target_velocity_cmd_local = self._clip_velocity_action(
                        compensated_target_velocity_cmd_local
                    )
                compensated_target_velocity_cmd = _rotate_spatial_to_world(
                    rot_world_from_local,
                    compensated_target_velocity_cmd_local,
                )
                self.eef_dn_controller.set_gains(kd=target_kd, dd=target_dd)

                desired_acc = (
                    compensated_target_velocity_cmd - self.dxd_prev
                ) / control_dt
                self.dxd_prev = compensated_target_velocity_cmd.copy()
                raw_target_state = self.xd + compensated_target_velocity_cmd * control_dt
                self.xd = raw_target_state.copy()

                wrench_world = self._get_wrench_world_filtered_clean()
                self.ctrl_f_ext_filtered = (
                    self.ctrl_alpha * wrench_world
                    + (1.0 - self.ctrl_alpha) * self.ctrl_f_ext_filtered
                )

                ik_fail = False
                error_message = None
                command_pose_w = None
                target_joint_6d = np.zeros(6, dtype=np.float64)
                limited_target = raw_target_state.copy()

                try:
                    compliant_state, limited_target = self.eef_dn_controller.forward(
                        x_d=self.xd,
                        F_ext=self.ctrl_f_ext_filtered,
                        x_d_dot=compensated_target_velocity_cmd,
                        x_d_ddot=desired_acc,
                    )
                    self.xd = limited_target.copy()
                    self.dxd = compensated_target_velocity_cmd.copy()
                    command_pose_w = _state_to_pose_wxyz(compliant_state)

                    command_pose_b = self.pose_world_to_base_wxyz(command_pose_w)
                    command_tcp_pose_b = _translate_pose_along_local_z_wxyz(
                        command_pose_b,
                        -self.tcp_to_eef_offset_z_m,
                    )
                    target_joint_6d, _ = self._resolve_target_joint_6d_for_base_pose(
                        target_pose_b=command_tcp_pose_b,
                        prune_by_limits=self.command_prune_by_limits,
                        fk_validation_position_tolerance=(
                            self.command_fk_validation_position_tolerance
                        ),
                        fk_validation_rotation_tolerance=(
                            self.command_fk_validation_rotation_tolerance
                        ),
                    )
                    self.move_arm_joints_canfd_6d(
                        target_joint_6d,
                        follow=self.command_follow,
                        expand=self.command_expand,
                    )
                except RuntimeError as exc:
                    ik_fail = True
                    error_message = str(exc)
                    self.dxd.fill(0.0)
                    self.dxd_prev.fill(0.0)
                    with self._servo_condition:
                        self._target_velocity_cmd.fill(0.0)
                        self._target_velocity_seq += 1
                    self._sync_controller_state_from_robot(reset_timing=False)
                    target_velocity_cmd_local = np.zeros(6, dtype=np.float64)
                    target_velocity_cmd_world = np.zeros(6, dtype=np.float64)
                    compensated_target_velocity_cmd = np.zeros(6, dtype=np.float64)
                    compensated_target_velocity_cmd_local = np.zeros(
                        6,
                        dtype=np.float64,
                    )
                    execution_velocity_compensation_world = np.zeros(
                        6,
                        dtype=np.float64,
                    )
                    execution_velocity_compensation_local = np.zeros(
                        6,
                        dtype=np.float64,
                    )
                    command_pose_w = None

                feedback_state = self._read_actual_feedback_state()
                self._latest_feedback_state_for_compensation = self._copy_feedback_state(
                    feedback_state
                )
                actual_pose_w = feedback_state["actual_pose_w"]
                actual_twist_w = feedback_state["actual_twist_w"]
                controller_state = self.eef_dn_controller.x_c.copy()
                controller_twist = self.eef_dn_controller.x_c_dot.copy()
                target_translation_clip_m = float(
                    np.linalg.norm(raw_target_state[:3] - limited_target[:3])
                )
                target_rotation_clip_rad = float(
                    np.linalg.norm(raw_target_state[3:] - limited_target[3:])
                )
                translational_speed_clip_active = bool(
                    np.any(
                        np.abs(controller_twist[:3])
                        >= (
                            self.admittance_max_translational_speed_mps
                            - 1e-6
                        )
                    )
                )
                rotational_speed_clip_active = bool(
                    np.any(
                        np.abs(controller_twist[3:])
                        >= (
                            self.admittance_max_rotational_speed_radps
                            - 1e-6
                        )
                    )
                )
                servo_info = self._build_servo_info(
                    servo_iteration=0,
                    applied_target_seq=target_seq,
                    applied_target_iteration=0,
                    target_velocity_cmd=compensated_target_velocity_cmd,
                    raw_target_velocity_cmd=target_velocity_cmd_local,
                    execution_velocity_compensation=execution_velocity_compensation_world,
                    command_pose_w=command_pose_w,
                    actual_pose_w=actual_pose_w,
                    actual_twist_w=actual_twist_w,
                    actual_qpos_6d=feedback_state["actual_qpos_6d"],
                    target_joint_6d=target_joint_6d,
                    actual_qvel_6d=feedback_state["actual_qvel_6d"],
                    actual_qvel_time_sec=feedback_state["actual_qvel_time_sec"],
                    actual_pose_time_sec=feedback_state["actual_pose_time_sec"],
                    actual_pose_fd_linear_w=feedback_state["actual_pose_fd_linear_w"],
                    actual_pose_fd_dt_sec=feedback_state["actual_pose_fd_dt_sec"],
                    pose_minus_qvel_time_sec=feedback_state["pose_minus_qvel_time_sec"],
                    wrench_world=self.ctrl_f_ext_filtered.copy(),
                    ik_fail=ik_fail,
                    raw_dt=raw_dt,
                    control_dt=control_dt,
                    error=error_message,
                    desired_state_raw=raw_target_state,
                    desired_state_limited=limited_target,
                    controller_state=controller_state,
                    controller_twist=controller_twist,
                    k_target=target_kd,
                    k_applied=np.diag(self.eef_dn_controller.Kd).copy(),
                    if_change_k=if_change_k_active,
                    target_translation_clip_m=target_translation_clip_m,
                    target_rotation_clip_rad=target_rotation_clip_rad,
                    translational_speed_clip_active=translational_speed_clip_active,
                    rotational_speed_clip_active=rotational_speed_clip_active,
                )

                with self._servo_condition:
                    self._servo_iteration += 1
                    servo_iteration = int(self._servo_iteration)
                    self._latest_applied_target_seq = target_seq
                    self._latest_applied_target_iteration = servo_iteration
                    servo_info["servo_iteration"] = servo_iteration
                    servo_info["applied_target_seq"] = target_seq
                    servo_info["applied_target_iteration"] = servo_iteration
                    self._latest_servo_info = servo_info
                    self._servo_dt_records.append(
                        (servo_iteration, float(control_dt), float(raw_dt))
                    )
                    self._servo_condition.notify_all()

                self.last_action_dxd = target_velocity_cmd_local.copy()
                last_tick = tick
                next_tick += self.admittance_dt
                if next_tick <= tick:
                    missed_steps = int((tick - next_tick) // self.admittance_dt) + 1
                    next_tick += missed_steps * self.admittance_dt
        except Exception as exc:
            with self._servo_condition:
                latest_info = self._copy_servo_info(self._latest_servo_info)
                latest_info["servo_error"] = str(exc)
                latest_info["ik_fail"] = True
                self._latest_servo_info = latest_info
                self._servo_running = False
                self._servo_condition.notify_all()
        finally:
            with self._servo_condition:
                self._servo_running = False
                self._servo_thread = None
                self._servo_condition.notify_all()

    def _wait_for_target_velocity_applied(
        self,
        target_seq: int,
        *,
        timeout_sec: float,
    ) -> int:
        deadline = time.perf_counter() + timeout_sec
        with self._servo_condition:
            while True:
                if self._latest_applied_target_seq >= target_seq:
                    return int(self._latest_applied_target_iteration)
                if not self._servo_running:
                    raise RuntimeError("Servo loop is not running.")

                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise TimeoutError(
                        "Timed out while waiting for the servo loop to apply "
                        "the target velocity."
                    )
                self._servo_condition.wait(timeout=remaining)

    def _wait_for_servo_iteration(
        self,
        target_iteration: int,
        *,
        timeout_sec: float,
    ) -> None:
        deadline = time.perf_counter() + timeout_sec
        with self._servo_condition:
            while True:
                if self._servo_iteration >= target_iteration:
                    return
                if not self._servo_running:
                    raise RuntimeError("Servo loop is not running.")

                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise TimeoutError(
                        "Timed out while waiting for the servo loop to reach "
                        f"iteration {target_iteration}."
                    )
                self._servo_condition.wait(timeout=remaining)

    def _collect_servo_dt_samples(
        self,
        *,
        start_iteration: int,
        end_iteration: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._servo_condition:
            control_dt = [
                record[1]
                for record in self._servo_dt_records
                if start_iteration <= record[0] <= end_iteration
            ]
            raw_dt = [
                record[2]
                for record in self._servo_dt_records
                if start_iteration <= record[0] <= end_iteration
            ]

        return (
            np.asarray(control_dt, dtype=np.float64),
            np.asarray(raw_dt, dtype=np.float64),
        )

    def _build_servo_info(
        self,
        *,
        servo_iteration: int,
        applied_target_seq: int,
        applied_target_iteration: int,
        target_velocity_cmd,
        raw_target_velocity_cmd,
        execution_velocity_compensation,
        command_pose_w,
        actual_pose_w,
        actual_twist_w,
        actual_qpos_6d,
        target_joint_6d,
        actual_qvel_6d,
        actual_qvel_time_sec: float,
        actual_pose_time_sec: float,
        actual_pose_fd_linear_w,
        actual_pose_fd_dt_sec: float,
        pose_minus_qvel_time_sec: float,
        wrench_world,
        ik_fail: bool,
        raw_dt: float,
        control_dt: float,
        error: str | None,
        desired_state_raw,
        desired_state_limited,
        controller_state,
        controller_twist,
        k_target,
        k_applied,
        if_change_k: bool,
        target_translation_clip_m: float,
        target_rotation_clip_rad: float,
        translational_speed_clip_active: bool,
        rotational_speed_clip_active: bool,
    ) -> dict:
        return {
            "servo_iteration": int(servo_iteration),
            "applied_target_seq": int(applied_target_seq),
            "applied_target_iteration": int(applied_target_iteration),
            "target_velocity_cmd": np.asarray(
                target_velocity_cmd,
                dtype=np.float64,
            ).reshape(6),
            "raw_target_velocity_cmd": np.asarray(
                raw_target_velocity_cmd,
                dtype=np.float64,
            ).reshape(6),
            "execution_velocity_compensation": np.asarray(
                execution_velocity_compensation,
                dtype=np.float64,
            ).reshape(6),
            "command_pose_w": (
                None
                if command_pose_w is None
                else np.asarray(command_pose_w, dtype=np.float64).reshape(7)
            ),
            "actual_pose_w": (
                np.zeros(7, dtype=np.float64)
                if actual_pose_w is None
                else np.asarray(actual_pose_w, dtype=np.float64).reshape(7)
            ),
            "actual_twist_w": (
                np.zeros(6, dtype=np.float64)
                if actual_twist_w is None
                else np.asarray(actual_twist_w, dtype=np.float64).reshape(6)
            ),
            "actual_qpos_6d": np.asarray(
                actual_qpos_6d,
                dtype=np.float64,
            ).reshape(6),
            "target_joint_6d": np.asarray(
                target_joint_6d,
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_6d": np.asarray(
                actual_qvel_6d,
                dtype=np.float64,
            ).reshape(6),
            "actual_qvel_time_sec": float(actual_qvel_time_sec),
            "actual_pose_time_sec": float(actual_pose_time_sec),
            "actual_pose_fd_linear_w": np.asarray(
                actual_pose_fd_linear_w,
                dtype=np.float64,
            ).reshape(3),
            "actual_pose_fd_dt_sec": float(actual_pose_fd_dt_sec),
            "pose_minus_qvel_time_sec": float(pose_minus_qvel_time_sec),
            "wrench_world": np.asarray(wrench_world, dtype=np.float64).reshape(6),
            "desired_state_raw_w": np.asarray(
                desired_state_raw,
                dtype=np.float64,
            ).reshape(6),
            "desired_state_limited_w": np.asarray(
                desired_state_limited,
                dtype=np.float64,
            ).reshape(6),
            "controller_state_w": np.asarray(
                controller_state,
                dtype=np.float64,
            ).reshape(6),
            "controller_twist_w": np.asarray(
                controller_twist,
                dtype=np.float64,
            ).reshape(6),
            "k_target": np.asarray(k_target, dtype=np.float64).reshape(6),
            "k_applied": np.asarray(k_applied, dtype=np.float64).reshape(6),
            "if_change_k": bool(if_change_k),
            "target_translation_clip_m": float(target_translation_clip_m),
            "target_rotation_clip_rad": float(target_rotation_clip_rad),
            "translational_speed_clip_active": bool(
                translational_speed_clip_active
            ),
            "rotational_speed_clip_active": bool(rotational_speed_clip_active),
            "ik_fail": bool(ik_fail),
            "raw_dt_sec": float(raw_dt),
            "control_dt_sec": float(control_dt),
            "servo_error": error,
        }

    def _copy_servo_info(self, servo_info: dict) -> dict:
        copied = {}
        for key, value in servo_info.items():
            if isinstance(value, np.ndarray):
                copied[key] = value.copy()
            else:
                copied[key] = value
        return copied

    def _get_single_frame(self) -> np.ndarray:
        pose_w, _ = self.get_eef_pose_world_state()
        eef_rot_world_from_local = quat2mat_wxyz(pose_w[3:])
        vise_pose_w = np.asarray(self.vise_pose_w, dtype=np.float64).reshape(7)

        true_pos_err_world = pose_w[:3] - vise_pose_w[:3]
        obs_pos_err = _rotate_vec_to_local(
            eef_rot_world_from_local,
            true_pos_err_world,
        )
        rot_pose = quat2mat_wxyz(pose_w[3:])
        rot_vise = quat2mat_wxyz(vise_pose_w[3:])
        rot_err = rot_vise.T @ rot_pose
        obs_euler_err, _ = mat2eul(rot_err)
        obs_euler_err = _rotate_vec_to_local(
            eef_rot_world_from_local,
            obs_euler_err,
        )
        # 训练环境里观测速度使用的是导纳控制器内部状态 `x_c_dot`，
        # 而不是由当前关节速度经雅可比映射得到的末端实测速度。
        # 同时，`env_warp_fc_tcnhf2.py` 会把速度表达在当前 EEF 局部系，
        # 因此这里也在取观测时做同样的坐标变换。
        twist_world = np.asarray(
            self.eef_dn_controller.x_c_dot,
            dtype=np.float64,
        ).reshape(6)
        twist_local = _rotate_spatial_to_local(
            eef_rot_world_from_local,
            twist_world,
        )
        wrench_world = np.asarray(
            self.wrench_world_filtered_clean,
            dtype=np.float64,
        ).reshape(6)
        wrench_local = _rotate_spatial_to_local(
            eef_rot_world_from_local,
            wrench_world,
        )

        obs_pos_err_scaled = obs_pos_err * self.scale_pos
        obs_euler_err_scaled = obs_euler_err * self.scale_ori
        twist_local_scaled = twist_local * self.scale_vel
        wrench_local_scaled = wrench_local * self.scale_wrench

        single_obs = np.concatenate(
            [
                obs_pos_err_scaled,
                obs_euler_err_scaled,
                twist_local_scaled,
                wrench_local_scaled,
            ]
        ).astype(np.float64, copy=False)
        single_obs = np.nan_to_num(single_obs, nan=0.0)
        return np.clip(single_obs, -5.0, 5.0)

    def get_observation(self, *, flatten: bool = True, dtype=np.float64) -> np.ndarray:
        """
        获取当前历史观测。

        参数说明：
        - `flatten=True`：返回一维扁平向量，形状为 `[history_len * single_obs_dim]`
        - `flatten=False`：返回二维历史矩阵，形状为 `[history_len, single_obs_dim]`
        """
        if not self.obs_history:
            frame = self._get_single_frame()
            for _ in range(self.history_len):
                self.obs_history.append(frame.copy())

        obs_matrix = np.stack(list(self.obs_history), axis=0).astype(dtype, copy=False)
        if flatten:
            return obs_matrix.reshape(-1)
        return obs_matrix

    def refresh_observation_history(
        self,
        *,
        flatten: bool = True,
        dtype=np.float64,
    ) -> np.ndarray:
        """
        用当前真实状态刷新整段历史观测。

        这个方法适合真机上的“定点探测”场景：
        当机械臂被外部 blocking 位姿命令移动到一个新位置后，
        可以调用本函数把历史窗口全部重置为当前位置对应的单帧观测，
        这样策略推理就不会混入上一个探测点的旧历史。
        """
        current_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(current_frame.copy())
        return self.get_observation(flatten=flatten, dtype=dtype)

    def close(self):
        """退出前尽量保持当前位置，再关闭 ROS 资源。"""
        try:
            self.stop_servo()
            self.stop_and_hold()
        except Exception as exc:
            print(f"[RLEnv.close] stop_and_hold failed: {exc}")
        finally:
            super().close()

    @property
    def wrench_world_filtered_clean(self) -> np.ndarray:
        """当前 world 系滤波六维力减去 TCP 系静态偏置后的结果。"""
        return self._get_wrench_world_filtered_clean()

    @property
    def wrench_tcp_filtered_clean(self) -> np.ndarray:
        """当前 TCP 系滤波六维力减去 TCP 系静态偏置后的结果。"""
        wrench_tcp, _ = self.get_wrench_tcp_filtered_state()
        wrench_tcp = np.asarray(wrench_tcp, dtype=np.float64).reshape(6)
        return wrench_tcp - self.wrench_bias_tcp

    @property
    def wrench_world_flittered_clean(self) -> np.ndarray:
        """兼容旧拼写，等价于 `wrench_world_filtered_clean`。"""
        return self.wrench_world_filtered_clean
