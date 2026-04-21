import os
import queue
import sys
import threading
import time
from pathlib import Path

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
get_data_path = os.path.join(WORKSPACE_ROOT, "rm75_act", "src", "useforRL")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if get_data_path not in sys.path:
    sys.path.insert(0, get_data_path)

import numpy as np
import rclpy

from developsuit.DRL_utils import TCNActorDeployer
from developsuit.env import RLEnv_Rbf_Comp
from developsuit.utils.transform_utils import quat2mat


ACTOR_PATH = Path(PROJECT_ROOT) / "result" / "128" / "actor_best.pth"
RUN_DURATION_SEC = 10.0
IF_CHANGE_K = True
POLICY_DEVICE = "cpu"
POLICY_PERIOD_SEC = 0.010
STEP_WAIT_MODE = "applied_once"
ASYNC_STATUS_POLL_SEC = 0.2
LOG_EVERY_N_STEPS = 1

RBF_NUM_BASIS = 4
RBF_FEATURE_DIM = 6
RBF_PARAMETER_NAMES = ["kx", "ky", "krz", "dx", "dy", "drz"]


def build_placeholder_rbf_config(
    *,
    num_basis,
    parameter_names,
    feature_dim=RBF_FEATURE_DIM,
):
    num_basis = int(num_basis)
    if num_basis <= 0:
        raise ValueError("`num_basis` must be positive.")

    parameter_names = list(parameter_names)
    if not parameter_names:
        raise ValueError("`parameter_names` must not be empty.")

    centers = np.zeros((num_basis, feature_dim), dtype=np.float64)
    for basis_idx in range(1, num_basis):
        feature_idx = (basis_idx - 1) % feature_dim
        level = 3.0 + 1.5 * ((basis_idx - 1) // feature_dim)
        centers[basis_idx, feature_idx] = level

    widths = np.tile(
        np.array([[2.0, 2.0, 2.0, 1.0, 1.0, 1.0]], dtype=np.float64),
        (num_basis, 1),
    )
    weights = np.zeros(
        (num_basis, len(parameter_names)),
        dtype=np.float64,
    )

    return {
        "parameter_names": parameter_names,
        "centers": centers.tolist(),
        "widths": widths.tolist(),
        "weights": weights.tolist(),
    }


RBF_PLACEHOLDER_CONFIG = build_placeholder_rbf_config(
    num_basis=RBF_NUM_BASIS,
    parameter_names=RBF_PARAMETER_NAMES,
)


class VectorRangeTracker:
    def __init__(self):
        self._stats = {}
        self.num_samples = 0

    def update(self, name, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if name not in self._stats:
            self._stats[name] = {
                "min": values.copy(),
                "max": values.copy(),
                "absmax": np.abs(values),
            }
        else:
            stat = self._stats[name]
            stat["min"] = np.minimum(stat["min"], values)
            stat["max"] = np.maximum(stat["max"], values)
            stat["absmax"] = np.maximum(stat["absmax"], np.abs(values))
        self.num_samples += 1

    def has_data(self):
        return bool(self._stats)

    def iter_stats(self):
        for name, stat in self._stats.items():
            yield name, {key: value.copy() for key, value in stat.items()}


def print_rbf_range_summary(range_tracker):
    if range_tracker is None or not range_tracker.has_data():
        print("\nRBF 输入范围统计：暂无数据。")
        return

    print("\nRBF 输入范围统计")
    for name, stat in range_tracker.iter_stats():
        print(
            f"{name:<24} "
            f"min={format_array(stat['min'], precision=4)} | "
            f"max={format_array(stat['max'], precision=4)} | "
            f"absmax={format_array(stat['absmax'], precision=4)}"
        )


def update_rbf_range_tracker(range_tracker, step_info):
    if range_tracker is None or not bool(step_info.get("rbf_enabled", False)):
        return
    range_tracker.update("rbf_wrench_local", step_info.get("rbf_wrench_local", np.zeros(6)))
    range_tracker.update(
        "rbf_actual_twist_local",
        step_info.get("rbf_actual_twist_local", np.zeros(6)),
    )
    range_tracker.update(
        "rbf_desired_twist_local",
        step_info.get("rbf_desired_twist_local", np.zeros(6)),
    )
    range_tracker.update(
        "rbf_velocity_error_local",
        step_info.get("rbf_velocity_error_local", np.zeros(6)),
    )
    range_tracker.update("rbf_feature_z", step_info.get("rbf_feature_z", np.zeros(6)))

ENV_CONFIG = {
    "admittance_dt": 0.002,  # 导纳控制周期。后台柔顺控制线程按这个周期积分控制器状态。
    "rl_dt": POLICY_PERIOD_SEC,  # RL / 策略决策周期。主线程按这个节拍更新一次策略动作。
    "step_max": 200,  # 环境内部允许的最大 step 数，超过后会自动 done。
    "ctrl_alpha": 0.12,  # 导纳控制中外力滤波系数，对齐训练/测试环境。
    "admittance_controller": {
        "md": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        "dd": [300.0, 300.0, 300.0, 250.0, 250.0, 250.0],
        "kd": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "max_translational_error_m": 0.2,  # 柔顺状态相对目标允许的最大平移误差。
        "max_rotational_error_rad": 0.15,  # 柔顺状态相对目标允许的最大旋转误差。
        "max_translational_speed_mps": 0.05,  # 柔顺状态最大平移速度限幅。
        "max_rotational_speed_radps": 0.2,  # 柔顺状态最大旋转速度限幅。
    },
    "history_len": 8,  # TCN 历史窗口长度。
    "kin_obs_dim": 12,  # 单帧观测中的运动学维度。
    "force_obs_dim": 6,  # 单帧观测中的力觉维度。
    "action_dim": 12,  # 动作维度。前 6 维是末端期望速度，后 6 维是导纳刚度 Kd。
    'action_min': np.array([-0.01] * 6 + [50.0] * 6, dtype=np.float32),
    'action_max': np.array([0.01] * 6 + [200.0] * 6, dtype=np.float32),
    "scale_pos": 10.0,  # 位置误差观测缩放系数，对齐训练环境。
    "scale_ori": 10.0,  # 姿态误差观测缩放系数，对齐训练环境。
    "scale_vel": [2.0, 2.0, 2.0, 1.0, 1.0, 1.0],  # 速度观测缩放系数，对齐训练环境。
    "scale_wrench": [1 / 30.0, 1 / 30.0, 1 / 30.0, 1 / 10.0, 1 / 10.0, 1 / 10.0],  # 力觉观测缩放系数，对齐训练环境。
    "deterministic": True,  # 策略推理是否使用确定性输出。

    "vise_pose_w": [0.0435, -0.686, -0.203, 0.64085638,  0.29883624, 0.64085638, -0.29883624],  # 虎钳在 world 系下的位姿，[x, y, z, qw, qx, qy, qz]。

    "if_change_k_by_action": True,  # 是否允许 `step(action)` 根据动作后 6 维修改导纳刚度。
    "execution_error_compensation_gain_xyz": [0.5, 0.5, 0.5, 1, 1, 1],  # 执行误差补偿增益；前 3 维是位置，后 3 维是姿态旋转向量误差。
    "execution_error_compensation_max_mps_xyz": [0.01, 0.01, 0.005, 0.1, 0.1, 0.1],  # 执行误差补偿速度限幅；前 3 维单位 m/s，后 3 维单位 rad/s。
    "execution_error_compensation_clip_to_action_range": False,  # False 表示补偿增量不再受策略动作上下限二次裁剪。
    "rbf_admittance_compensation": {
        "enabled": True,  # 保留计算链路和日志。
        "apply_to_control": False,  # False 表示先只计算 RBF，不真的改动导纳控制参数。
        "parameter_names": RBF_PLACEHOLDER_CONFIG["parameter_names"],  # 第一版建议只开少量最关键维度。
        "feature_force_weights": [1.0, 1.0, 1.0],  # z_k 里的平移力权重。
        "feature_velocity_weights": [1.0, 1.0, 1.0],  # z_k 里的平移速度误差权重。
        "feature_torque_weights": [1.0, 1.0, 1.0],  # z_k 里的力矩权重。
        "feature_angular_velocity_weights": [1.0, 1.0, 1.0],  # z_k 里的角速度误差权重。
        "contact_force_norm_threshold": 3.0,  # 线接触/面接触时的平移力阈值；可按真机量级再调。
        "contact_torque_norm_threshold": 0.3,  # 力矩阈值。
        "contact_feature_norm_threshold": 0.0,  # 可选的特征范数阈值；0 表示只看上面两项。
        "normalize_basis": True,  # RBF 激活后是否做归一化。
        "regress_to_nominal_when_inactive": True,  # 非接触时缓慢回归 nominal K/D。
        "centers": RBF_PLACEHOLDER_CONFIG["centers"],  # 占位 RBF 中心；改 `RBF_NUM_BASIS` 会同步改变行数。
        "widths": RBF_PLACEHOLDER_CONFIG["widths"],
        "weights": RBF_PLACEHOLDER_CONFIG["weights"],  # 这里预留给后续真机数据拟合出来的 W；当前全 0 不改变导纳。
        "gamma": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 参数更新步长 Γ。
        "lambda": [0.08, 0.08, 0.08, 0.12, 0.12, 0.12],  # 接触时的回归项 Λ。
        "inactive_lambda": [0.12, 0.12, 0.12, 0.18, 0.18, 0.18],  # 非接触时的缓慢回归项。
        "delta_max": [2.0, 2.0, 2.0, 8.0, 8.0, 8.0],  # 单拍参数变化限幅。
        "theta_min": [50.0, 50.0, 50.0, 120.0, 120.0, 120.0],  # 选中参数的安全下界。
        "theta_max": [220.0, 220.0, 220.0, 600.0, 600.0, 600.0],  # 选中参数的安全上界。
    },
    "stop_wrench_norm_threshold": 50,  # 若 `wrench_world` 的范数大于该阈值，则提前停止；None 表示关闭。
    "stop_vise_eef_world_x_diff_threshold": 0.004,  # 若 world 系下 `abs(vise_x - eef_x)` 小于该阈值，则认为 x 方向已对齐。
    "stop_vise_eef_world_y_diff_threshold": 0.004,  # 若 world 系下 `abs(vise_y - eef_y)` 小于该阈值，则认为 y 方向已对齐。
    "stop_vise_eef_world_z_diff_threshold": 0.002,  # 若 world 系下 `abs(vise_z - eef_z)` 小于该阈值，则提前停止；None 表示关闭。

    "step_dry_run_no_servo": False,  # 真机运行开关。为 False 时，`step()` 会真正启动 servo 执行策略动作。
    "step_dry_run_print_action": False,  # dry-run 时是否在终端打印解析后的动作；真机模式下这个开关不生效。
    "step_wait_mode": STEP_WAIT_MODE,  # `applied_once` 表示只等待 servo 至少吃进去这次动作一次。

    "command_block": True,  # 底层关节命令是否阻塞等待执行完成。True 等待到位，False 立即返回。
    "command_trajectory_connect": 0,  # 底层轨迹拼接模式，0 表示不做轨迹连接，按单次命令下发。
    "command_follow": True,  # 是否启用底层跟随模式。
    "command_expand": 0.0,  # 命令扩展量。当前设为 0，表示不额外放大目标。
    "command_speed": 20,  # 底层运动命令速度参数。
    "joint_speed_unit": "deg/s",  # 驱动上报的关节速度单位。当前按度每秒读取后转成 rad/s。
    "servo_wait_timeout_sec": 2.0,  # 每个策略 step 等待后台 servo 执行的超时时间。
    "wrench_filter_period_sec": 0.005,  # 六维力滤波线程的更新周期。
    "wrench_filter_cutoff_hz": 10.0,  # 六维力低通滤波截止频率。
    "bias_estimation_duration_sec": 1.0,  # 力偏置估计时长。
    "bias_estimation_interval_sec": 0.01,  # 力偏置估计采样周期。
    "base_pose": np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.70710678, 0.70710678],
        dtype=float,
    ),  # world / base 坐标变换所使用的 base 位姿。
}


def format_array(values, precision=4):
    values = np.asarray(values, dtype=float)
    return np.array2string(
        values,
        precision=precision,
        suppress_small=False,
        separator=", ",
    )


def compute_total_steps(run_duration_sec, policy_period_sec):
    run_duration_sec = float(run_duration_sec)
    policy_period_sec = float(policy_period_sec)
    if run_duration_sec <= 0.0:
        raise ValueError("`run_duration_sec` must be positive.")
    if policy_period_sec <= 0.0:
        raise ValueError("`policy_period_sec` must be positive.")
    return max(1, int(np.ceil(run_duration_sec / policy_period_sec)))


def should_log_step(step_idx, *, done=False):
    log_every_n_steps = int(LOG_EVERY_N_STEPS)
    if log_every_n_steps <= 0:
        raise ValueError("`LOG_EVERY_N_STEPS` must be positive.")
    return bool(step_idx == 1 or done or step_idx % log_every_n_steps == 0)


def build_pose_diagnostics(actual_pose_w, vise_pose_w):
    actual_pose_w = np.asarray(actual_pose_w, dtype=float).reshape(7)
    vise_pose_w = np.asarray(vise_pose_w, dtype=float).reshape(7)
    delta_pos_world = actual_pose_w[0:3] - vise_pose_w[0:3]
    vise_rot = quat2mat(vise_pose_w[3:7])
    delta_pos_local = (vise_rot.T @ delta_pos_world.reshape(3, 1)).reshape(-1)
    return {
        "delta_pos_world": delta_pos_world,
        "delta_pos_local": delta_pos_local,
        "err_x": float(np.abs(delta_pos_local[0])),
        "err_y": float(np.abs(delta_pos_local[1])),
        "err_z": float(np.abs(delta_pos_local[2])),
    }


def build_policy_obs_diagnostics(
    obs,
    *,
    history_len,
    kin_obs_dim,
    force_obs_dim,
    scale_pos,
    scale_ori,
    scale_vel,
    scale_wrench,
):
    obs_matrix = np.asarray(obs, dtype=float).reshape(
        history_len,
        kin_obs_dim + force_obs_dim,
    )
    latest_frame = obs_matrix[-1]
    previous_frame = obs_matrix[-2] if history_len >= 2 else latest_frame

    pos_scaled = latest_frame[0:3]
    ori_scaled = latest_frame[3:6]
    vel_scaled = latest_frame[6:12]
    wrench_scaled = latest_frame[12:18]

    scale_vel = np.asarray(scale_vel, dtype=float).reshape(6)
    scale_wrench = np.asarray(scale_wrench, dtype=float).reshape(6)
    pos_raw = pos_scaled / float(scale_pos)
    ori_raw = ori_scaled / float(scale_ori)
    vel_raw = vel_scaled / scale_vel
    wrench_raw = wrench_scaled / scale_wrench

    return {
        "nn_obs_matrix": obs_matrix,
        "nn_obs_latest_scaled": latest_frame.copy(),
        "nn_obs_prev_scaled": previous_frame.copy(),
        "nn_obs_latest_delta_scaled": (latest_frame - previous_frame).copy(),
        "nn_obs_latest_delta_norm_scaled": float(
            np.linalg.norm(latest_frame - previous_frame)
        ),
        "nn_obs_pos_err_local_scaled": pos_scaled.copy(),
        "nn_obs_ori_err_local_scaled": ori_scaled.copy(),
        "nn_obs_vel_local_scaled": vel_scaled.copy(),
        "nn_obs_wrench_local_scaled": wrench_scaled.copy(),
        "nn_obs_pos_err_local_raw": pos_raw.copy(),
        "nn_obs_ori_err_local_raw": ori_raw.copy(),
        "nn_obs_vel_local_raw": vel_raw.copy(),
        "nn_obs_wrench_local_raw": wrench_raw.copy(),
    }


def build_real_step_info(info, done, vise_pose_w, action_info=None, obs=None):
    step_info = dict(info)
    action_info = {} if action_info is None else dict(action_info)
    velocity_cmd = np.asarray(step_info["velocity_cmd"], dtype=float).reshape(6)
    raw_velocity_cmd = np.asarray(
        step_info.get("raw_velocity_cmd", velocity_cmd),
        dtype=float,
    ).reshape(6)
    applied_velocity_cmd = np.asarray(
        step_info.get("applied_velocity_cmd", velocity_cmd),
        dtype=float,
    ).reshape(6)
    policy_raw_action = np.asarray(
        action_info.get("raw_action", step_info.get("raw_action", np.zeros(0, dtype=float))),
        dtype=float,
    ).reshape(-1)
    policy_raw_velocity_cmd = np.asarray(
        action_info.get("raw_velocity_cmd", raw_velocity_cmd),
        dtype=float,
    ).reshape(6)
    policy_velocity_cmd = np.asarray(
        action_info.get("velocity_cmd", velocity_cmd),
        dtype=float,
    ).reshape(6)
    execution_velocity_compensation = np.asarray(
        step_info.get("execution_velocity_compensation", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    actual_twist_w = np.asarray(step_info["actual_twist_w"], dtype=float).reshape(6)
    actual_qpos_6d = np.asarray(
        step_info.get("actual_qpos_6d", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    target_joint_6d = np.asarray(
        step_info.get("target_joint_6d", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    desired_state_raw_w = np.asarray(
        step_info.get("desired_state_raw_w", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    desired_state_limited_w = np.asarray(
        step_info.get("desired_state_limited_w", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    controller_state_w = np.asarray(
        step_info.get("controller_state_w", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    controller_twist_w = np.asarray(
        step_info.get("controller_twist_w", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    actual_qvel_6d = np.asarray(
        step_info.get("actual_qvel_6d", np.zeros(6, dtype=float)),
        dtype=float,
    ).reshape(6)
    actual_pose_fd_linear_w = np.asarray(
        step_info.get("actual_pose_fd_linear_w", np.zeros(3, dtype=float)),
        dtype=float,
    ).reshape(3)
    wrench_world = np.asarray(step_info["wrench_world"], dtype=float).reshape(6)
    velocity_error_w = actual_twist_w - velocity_cmd

    step_info["done"] = bool(done)
    step_info["raw_velocity_cmd"] = raw_velocity_cmd
    step_info["velocity_cmd"] = velocity_cmd
    step_info["applied_velocity_cmd"] = applied_velocity_cmd
    step_info["policy_raw_action"] = policy_raw_action
    step_info["policy_raw_velocity_cmd"] = policy_raw_velocity_cmd
    step_info["policy_velocity_cmd"] = policy_velocity_cmd
    step_info["execution_velocity_compensation"] = execution_velocity_compensation
    step_info["actual_twist_w"] = actual_twist_w
    step_info["actual_qpos_6d"] = actual_qpos_6d
    step_info["target_joint_6d"] = target_joint_6d
    step_info["desired_state_raw_w"] = desired_state_raw_w
    step_info["desired_state_limited_w"] = desired_state_limited_w
    step_info["controller_state_w"] = controller_state_w
    step_info["controller_twist_w"] = controller_twist_w
    step_info["actual_qvel_6d"] = actual_qvel_6d
    step_info["actual_pose_fd_linear_w"] = actual_pose_fd_linear_w
    step_info["wrench_world"] = wrench_world
    step_info["velocity_error_w"] = velocity_error_w
    step_info["cmd_clip_delta"] = velocity_cmd - raw_velocity_cmd
    step_info["cmd_clip_hit"] = np.abs(step_info["cmd_clip_delta"]) > 1e-9
    step_info["controller_state_error_w"] = (
        controller_state_w - desired_state_limited_w
    )
    step_info["controller_twist_error_w"] = controller_twist_w - velocity_cmd
    step_info["target_joint_delta_6d"] = target_joint_6d - actual_qpos_6d
    step_info["velocity_cmd_norm"] = float(np.linalg.norm(velocity_cmd[0:3]))
    step_info["actual_twist_norm"] = float(np.linalg.norm(actual_twist_w[0:3]))
    step_info["velocity_error_norm"] = float(np.linalg.norm(velocity_error_w[0:3]))
    step_info["controller_twist_norm"] = float(
        np.linalg.norm(controller_twist_w[0:3])
    )
    step_info["controller_twist_error_norm"] = float(
        np.linalg.norm(step_info["controller_twist_error_w"][0:3])
    )
    step_info["controller_state_error_norm"] = float(
        np.linalg.norm(step_info["controller_state_error_w"][:3])
    )
    step_info["target_joint_delta_norm"] = float(
        np.linalg.norm(step_info["target_joint_delta_6d"])
    )
    step_info["actual_qvel_norm"] = float(np.linalg.norm(actual_qvel_6d))
    step_info["actual_pose_fd_linear_norm"] = float(
        np.linalg.norm(actual_pose_fd_linear_w)
    )
    step_info["actual_qvel_time_sec"] = float(
        step_info.get("actual_qvel_time_sec", 0.0)
    )
    step_info["actual_pose_time_sec"] = float(
        step_info.get("actual_pose_time_sec", 0.0)
    )
    step_info["actual_pose_fd_dt_sec"] = float(
        step_info.get("actual_pose_fd_dt_sec", 0.0)
    )
    step_info["pose_minus_qvel_time_sec"] = float(
        step_info.get("pose_minus_qvel_time_sec", float("nan"))
    )
    step_info["target_translation_clip_m"] = float(
        step_info.get("target_translation_clip_m", 0.0)
    )
    step_info["target_rotation_clip_rad"] = float(
        step_info.get("target_rotation_clip_rad", 0.0)
    )
    step_info["translational_speed_clip_active"] = bool(
        step_info.get("translational_speed_clip_active", False)
    )
    step_info["rotational_speed_clip_active"] = bool(
        step_info.get("rotational_speed_clip_active", False)
    )
    step_info["wrench_world_norm"] = float(np.linalg.norm(wrench_world))
    command_pose_w = step_info.get("command_pose_w")
    if command_pose_w is None:
        step_info["command_pose_valid"] = False
        step_info["command_pose_pos_err_w"] = np.zeros(3, dtype=float)
        step_info["command_pose_pos_err_norm"] = 0.0
    else:
        command_pose_w = np.asarray(command_pose_w, dtype=float).reshape(7)
        step_info["command_pose_w"] = command_pose_w
        step_info["command_pose_valid"] = True
        command_pose_pos_err_w = command_pose_w[:3] - np.asarray(
            step_info["actual_pose_w"][:3],
            dtype=float,
        )
        step_info["command_pose_pos_err_w"] = command_pose_pos_err_w
        step_info["command_pose_pos_err_norm"] = float(
            np.linalg.norm(command_pose_pos_err_w)
        )
    if obs is not None:
        step_info.update(
            build_policy_obs_diagnostics(
                obs,
                history_len=ENV_CONFIG["history_len"],
                kin_obs_dim=ENV_CONFIG["kin_obs_dim"],
                force_obs_dim=ENV_CONFIG["force_obs_dim"],
                scale_pos=ENV_CONFIG["scale_pos"],
                scale_ori=ENV_CONFIG["scale_ori"],
                scale_vel=ENV_CONFIG["scale_vel"],
                scale_wrench=ENV_CONFIG["scale_wrench"],
            )
        )
    step_info.update(build_pose_diagnostics(step_info["actual_pose_w"], vise_pose_w))
    return step_info


def print_real_env_step_log(step_idx, total_steps, next_obs, step_info):
    print(f"[RealRun Step {step_idx}/{total_steps}] env.step 输出")
    print(f"done                = {step_info['done']}")
    print(f"ik_fail             = {step_info['ik_fail']}")
    print(f"servo_error         = {step_info['servo_error']}")
    print(f"dry_run_no_servo    = {step_info['dry_run_no_servo']}")
    print(f"policy_raw_action   = {format_array(step_info['policy_raw_action'], precision=4)}")
    print(
        f"policy_raw_v_cmd    = "
        f"{format_array(step_info['policy_raw_velocity_cmd'], precision=4)}"
    )
    print(f"raw_velocity_cmd    = {format_array(step_info['raw_velocity_cmd'], precision=4)}")
    print(f"velocity_cmd        = {format_array(step_info['velocity_cmd'], precision=4)}")
    print(f"cmd_clip_delta      = {format_array(step_info['cmd_clip_delta'], precision=4)}")
    print(f"cmd_clip_hit        = {step_info['cmd_clip_hit']}")
    print(
        f"nn_obs_pos_s        = "
        f"{format_array(step_info['nn_obs_pos_err_local_scaled'], precision=4)}"
    )
    print(
        f"nn_obs_ori_s        = "
        f"{format_array(step_info['nn_obs_ori_err_local_scaled'], precision=4)}"
    )
    print(
        f"nn_obs_vel_s        = "
        f"{format_array(step_info['nn_obs_vel_local_scaled'], precision=4)}"
    )
    print(
        f"nn_obs_wrench_s     = "
        f"{format_array(step_info['nn_obs_wrench_local_scaled'], precision=4)}"
    )
    print(
        f"nn_obs_delta_norm_s = "
        f"{step_info['nn_obs_latest_delta_norm_scaled']:.5f}"
    )
    print(f"k_target            = {format_array(step_info['k_target'], precision=4)}")
    print(f"k_applied_final     = {format_array(step_info['k_applied_final'], precision=4)}")
    print(f"actual_pose_w       = {format_array(step_info['actual_pose_w'], precision=5)}")
    print(f"actual_twist_w      = {format_array(step_info['actual_twist_w'], precision=5)}")
    print(f"actual_qvel_6d      = {format_array(step_info['actual_qvel_6d'], precision=5)}")
    print(
        f"actual_pose_fd_v_w  = "
        f"{format_array(step_info['actual_pose_fd_linear_w'], precision=5)}"
    )
    print(f"velocity_error_w    = {format_array(step_info['velocity_error_w'], precision=5)}")
    print(f"velocity_cmd_norm   = {step_info['velocity_cmd_norm']:.5f}")
    print(f"actual_twist_norm   = {step_info['actual_twist_norm']:.5f}")
    print(f"actual_qvel_norm    = {step_info['actual_qvel_norm']:.5f}")
    print(f"actual_pose_fd_norm = {step_info['actual_pose_fd_linear_norm']:.5f}")
    print(f"velocity_error_norm = {step_info['velocity_error_norm']:.5f}")
    print(f"actual_qvel_time_s  = {step_info['actual_qvel_time_sec']:.6f}")
    print(f"actual_pose_time_s  = {step_info['actual_pose_time_sec']:.6f}")
    print(f"pose_fd_dt_s        = {step_info['actual_pose_fd_dt_sec']:.6f}")
    print(f"pose_minus_qvel_ms  = {step_info['pose_minus_qvel_time_sec'] * 1000.0:.3f}")
    print(f"wrench_world        = {format_array(step_info['wrench_world'], precision=5)}")
    print(f"wrench_world_norm   = {step_info['wrench_world_norm']:.5f}")
    print(f"delta_pos_world     = {format_array(step_info['delta_pos_world'], precision=5)}")
    print(f"delta_pos_local     = {format_array(step_info['delta_pos_local'], precision=5)}")
    print(f"err_x               = {step_info['err_x']:.5f}")
    print(f"err_y               = {step_info['err_y']:.5f}")
    print(f"err_z               = {step_info['err_z']:.5f}")
    print(f"servo_iteration     = {step_info['servo_iteration']}")
    print(f"servo_control_dt_s  = {step_info['servo_control_dt_sec']:.4f}")
    print(f"servo_raw_dt_s      = {step_info['servo_raw_dt_sec']:.4f}")
    print(f"step_wall_time_s    = {step_info['step_wall_time_sec']:.4f}")
    print(f"next_obs_shape      = {tuple(np.asarray(next_obs).shape)}")


def print_real_step_summary(step_idx, total_steps, step_info, *, loop_elapsed_sec=None):
    xy_err = float(np.linalg.norm(np.asarray(step_info["delta_pos_world"][:2], dtype=float)))
    z_err_world = float(step_info["delta_pos_world"][2])
    nn_v_xyz = np.asarray(step_info["policy_raw_velocity_cmd"][:3], dtype=float)
    raw_cmd_v_xyz = np.asarray(step_info["raw_velocity_cmd"][:3], dtype=float)
    cmd_v_xyz = np.asarray(step_info["velocity_cmd"][:3], dtype=float)
    actual_v_xyz = np.asarray(step_info["actual_twist_w"][:3], dtype=float)
    fd_v_xyz = np.asarray(step_info["actual_pose_fd_linear_w"], dtype=float)
    cmd_clip_hit_xyz = np.asarray(step_info["cmd_clip_hit"][:3], dtype=bool)
    time_prefix = ""
    if loop_elapsed_sec is not None:
        time_prefix = f" t={float(loop_elapsed_sec):.3f}s"
    print(
        f"[RealSummary Step {step_idx}/{total_steps}{time_prefix}] "
        f"xy_err={xy_err:.5f} | "
        f"z_err_world={z_err_world:.5f} | "
        f"nn_v_xyz={format_array(nn_v_xyz, precision=4)} | "
        f"raw_cmd_v_xyz={format_array(raw_cmd_v_xyz, precision=4)} | "
        f"cmd_v_xyz={format_array(cmd_v_xyz, precision=4)} | "
        f"cmd_clip_hit_xyz={cmd_clip_hit_xyz.tolist()} | "
        f"actual_v_xyz={format_array(actual_v_xyz, precision=4)} | "
        f"fd_v_xyz={format_array(fd_v_xyz, precision=4)} | "
        f"v_err_norm={step_info['velocity_error_norm']:.5f} | "
        f"qvel_norm={step_info['actual_qvel_norm']:.5f} | "
        f"wrench_norm={step_info['wrench_world_norm']:.5f} | "
        f"done={step_info['done']}"
    )


def print_real_controller_summary(step_idx, total_steps, step_info):
    applied_v_xyz = np.asarray(step_info["applied_velocity_cmd"][:3], dtype=float)
    comp_v_xyz = np.asarray(step_info["execution_velocity_compensation"][:3], dtype=float)
    comp_w_xyz = np.asarray(step_info["execution_velocity_compensation"][3:], dtype=float)
    ctrl_v_xyz = np.asarray(step_info["controller_twist_w"][:3], dtype=float)
    ctrl_state_xyz = np.asarray(step_info["controller_state_w"][:3], dtype=float)
    target_xyz = np.asarray(step_info["desired_state_limited_w"][:3], dtype=float)
    state_err_xyz = np.asarray(step_info["controller_state_error_w"][:3], dtype=float)
    print(
        f"[RealCtrl Step {step_idx}/{total_steps}] "
        f"applied_v_xyz={format_array(applied_v_xyz, precision=4)} | "
        f"comp_v_xyz={format_array(comp_v_xyz, precision=4)} | "
        f"comp_w_xyz={format_array(comp_w_xyz, precision=4)} | "
        f"ctrl_v_xyz={format_array(ctrl_v_xyz, precision=4)} | "
        f"ctrl_v_err_norm={step_info['controller_twist_error_norm']:.5f} | "
        f"ctrl_state_xyz={format_array(ctrl_state_xyz, precision=4)} | "
        f"target_xyz={format_array(target_xyz, precision=4)} | "
        f"ctrl_state_err_xyz={format_array(state_err_xyz, precision=4)} | "
        f"ctrl_state_err_norm={step_info['controller_state_error_norm']:.5f} | "
        f"target_clip_m={step_info['target_translation_clip_m']:.5f} | "
        f"target_clip_rad={step_info['target_rotation_clip_rad']:.5f} | "
        f"trans_speed_clip={step_info['translational_speed_clip_active']} | "
        f"rot_speed_clip={step_info['rotational_speed_clip_active']}"
    )


def print_real_rbf_summary(step_idx, total_steps, step_info):
    if not bool(step_info.get("rbf_enabled", False)):
        return
    print(
        f"[RealRBF Step {step_idx}/{total_steps}] "
        f"apply_to_control={step_info.get('rbf_apply_to_control', False)} | "
        f"contact={step_info.get('rbf_contact_active', False)} | "
        f"params={list(step_info.get('rbf_parameter_names', ()))} | "
        f"wrench_local={format_array(step_info.get('rbf_wrench_local', np.zeros(6)), precision=4)} | "
        f"vel_err_local={format_array(step_info.get('rbf_velocity_error_local', np.zeros(6)), precision=4)} | "
        f"z={format_array(step_info.get('rbf_feature_z', np.zeros(6)), precision=4)} | "
        f"delta_theta={format_array(step_info.get('rbf_delta_theta_selected', np.zeros(0)), precision=4)} | "
        f"theta_res={format_array(step_info.get('rbf_theta_residual_selected', np.zeros(0)), precision=4)} | "
        f"k_base={format_array(step_info.get('rbf_k_base', np.zeros(6)), precision=3)} | "
        f"k_apply={format_array(step_info.get('rbf_k_applied', np.zeros(6)), precision=3)}"
    )


def print_real_nn_input_summary(step_idx, total_steps, step_info):
    print(
        f"[RealNNIn Step {step_idx}/{total_steps}] "
        f"obs_delta_norm_s={step_info['nn_obs_latest_delta_norm_scaled']:.5f} | "
        f"pos_s={format_array(step_info['nn_obs_pos_err_local_scaled'], precision=4)} | "
        f"ori_s={format_array(step_info['nn_obs_ori_err_local_scaled'], precision=4)} | "
        f"vel_s={format_array(step_info['nn_obs_vel_local_scaled'], precision=4)} | "
        f"wrench_s={format_array(step_info['nn_obs_wrench_local_scaled'], precision=4)}"
    )


def print_real_execution_summary(step_idx, total_steps, step_info):
    print(
        f"[RealExec Step {step_idx}/{total_steps}] "
        f"cmd_pose_valid={step_info['command_pose_valid']} | "
        f"cmd_pose_err_xyz={format_array(step_info['command_pose_pos_err_w'], precision=4)} | "
        f"cmd_pose_err_norm={step_info['command_pose_pos_err_norm']:.5f} | "
        f"target_joint_delta_norm={step_info['target_joint_delta_norm']:.5f} | "
        f"target_joint_delta_6d={format_array(step_info['target_joint_delta_6d'], precision=4)} | "
        f"current_q_6d={format_array(step_info['actual_qpos_6d'], precision=4)} | "
        f"target_q_6d={format_array(step_info['target_joint_6d'], precision=4)}"
    )


def print_real_timing_summary(
    step_idx,
    total_steps,
    *,
    policy_period_sec,
    schedule_lag_sec,
    infer_time_sec,
    step_wall_time_sec,
    waited_for_rl_window,
    policy_timing=None,
):
    policy_timing = {} if policy_timing is None else dict(policy_timing)
    build_obs_ms = float(policy_timing.get("build_obs_tensor_sec", 0.0)) * 1000.0
    model_forward_ms = float(policy_timing.get("model_forward_sec", 0.0)) * 1000.0
    tensor_to_numpy_ms = float(policy_timing.get("tensor_to_numpy_sec", 0.0)) * 1000.0
    parse_action_ms = float(policy_timing.get("parse_action_sec", 0.0)) * 1000.0
    print(
        f"[RealTiming Step {step_idx}/{total_steps}] "
        f"policy_period_ms={policy_period_sec * 1000.0:.3f} | "
        f"schedule_lag_ms={schedule_lag_sec * 1000.0:.3f} | "
        f"infer_ms={infer_time_sec * 1000.0:.3f} | "
        f"obs_tensor_ms={build_obs_ms:.3f} | "
        f"model_forward_ms={model_forward_ms:.3f} | "
        f"tensor_to_numpy_ms={tensor_to_numpy_ms:.3f} | "
        f"parse_action_ms={parse_action_ms:.3f} | "
        f"env_step_ms={step_wall_time_sec * 1000.0:.3f} | "
        f"waited_for_rl_window={waited_for_rl_window}"
    )


def build_stop_reason(step_info):
    reasons = []
    if step_info.get("ik_fail", False):
        reasons.append("ik_fail")
    if step_info.get("servo_error") is not None:
        reasons.append(f"servo_error={step_info['servo_error']}")
    if step_info.get("wrench_limit_stop", False):
        threshold = step_info.get("stop_wrench_norm_threshold")
        reasons.append(
            "wrench_limit_stop"
            f"(norm={step_info.get('wrench_world_norm', float('nan')):.4f}, "
            f"threshold={threshold})"
        )
    if step_info.get("vise_eef_world_pos_stop", False):
        x_threshold = step_info.get("stop_vise_eef_world_x_diff_threshold")
        y_threshold = step_info.get("stop_vise_eef_world_y_diff_threshold")
        z_threshold = step_info.get("stop_vise_eef_world_z_diff_threshold")
        reasons.append(
            "vise_eef_world_pos_stop"
            f"(x_diff={step_info.get('vise_eef_world_x_diff', float('nan')):.4f}, "
            f"x_threshold={x_threshold}, "
            f"y_diff={step_info.get('vise_eef_world_y_diff', float('nan')):.4f}, "
            f"y_threshold={y_threshold}, "
            f"z_diff={step_info.get('vise_eef_world_z_diff', float('nan')):.4f}, "
            f"z_threshold={z_threshold})"
        )
    if (
        step_info.get("vise_eef_world_z_diff_stop", False)
        and not step_info.get("vise_eef_world_pos_stop", False)
    ):
        threshold = step_info.get("stop_vise_eef_world_z_diff_threshold")
        reasons.append(
            "vise_eef_world_z_diff_stop"
            f"(diff={step_info.get('vise_eef_world_z_diff', float('nan')):.4f}, "
            f"threshold={threshold})"
        )
    if step_info.get("time_limit", False):
        reasons.append("time_limit")
    if not reasons:
        reasons.append("unknown_done")
    return ", ".join(reasons)


def build_policy_from_env(env, actor_path):
    action_min, action_max = env.action_range
    return TCNActorDeployer(
        kin_dim=env.kin_obs_dim,
        force_dim=env.force_obs_dim,
        action_dim=env.action_dim,
        history_len=env.history_len,
        action_min=action_min,
        action_max=action_max,
        actor_path=actor_path,
        device=POLICY_DEVICE,
        deterministic=ENV_CONFIG["deterministic"],
    )


def main():
    print(
        "当前脚本为：\n"
        "RLEnv + TCN policy 的真机异步执行测试。\n"
        "RL 推理线程会按 `rl_dt` 固定节拍运行，\n"
        "后台 servo / 导纳线程会按 `admittance_dt` 固定节拍运行，\n"
        "两者异步并行，`env.step(action)` 只负责非阻塞地下发最新目标。\n\n"
        "！！！请确定已夹取物块，并置于虎钳上方。否则，请执行 demo_reset_pre_rl"
    )

    print(
        "\n安全提醒：\n"
        "1. 本脚本会让机械臂按策略输出真实运动。\n"
        "2. 请先确认当前初始位姿、虎钳位姿和动作范围配置正确。\n"
        "3. 如需先只看输出，请改用 demo_rl_policy_step_dryrun.py。"
    )

    user_input = input("\n是否确认启动真机策略测试？[y/N]: ").strip().lower()
    if user_input not in {"y", "yes"}:
        raise RuntimeError("Demo cancelled by user.")

    env = None
    try:
        total_steps = compute_total_steps(RUN_DURATION_SEC, POLICY_PERIOD_SEC)
        env_config = dict(ENV_CONFIG)
        env_config["step_max"] = max(int(env_config.get("step_max", 0)), total_steps)

        env = RLEnv_Rbf_Comp(get_data_path, config=env_config)
        env.reset(
            reset_joint_pose=False,
            reset_gripper=False,
            capture_wrench_bias=True,
        )

        print("\n六维力偏置对齐结果")
        print(f"wrench_bias_tcp          = {format_array(env.wrench_bias_tcp, precision=4)}")
        print(
            f"wrench_world_filtered_clean = "
            f"{format_array(env.wrench_world_filtered_clean, precision=4)}"
        )

        print("\n环境接口")
        print(f"history_len    = {env.history_len}")
        print(f"single_obs_dim = {env.single_obs_dim}")
        print(f"obs_dim        = {env.obs_dim}")
        print(f"action_dim     = {env.action_dim}")
        print(f"step_max       = {env.step_max}")
        print(f"rl_dt_s        = {env.rl_dt:.4f}")
        print(f"admittance_dt_s= {env.admittance_dt:.4f}")
        print(f"policy_hz      = {1.0 / env.rl_dt:.2f}")
        print(f"servo_hz       = {1.0 / env.admittance_dt:.2f}")
        print(f"rl_micro_steps = {env.rl_micro_steps}")
        print(f"action_min     = {format_array(env.action_range[0], precision=3)}")
        print(f"action_max     = {format_array(env.action_range[1], precision=3)}")
        print(f"ctrl_alpha     = {env.ctrl_alpha:.3f}")
        print(
            f"exec_comp     = "
            f"gain_6d:{format_array(env.execution_error_compensation_gain_xyz, precision=3)}, "
            f"max_6d:{format_array(env.execution_error_compensation_max_mps_xyz, precision=4)}, "
            f"clip_to_action_range:{env.execution_error_compensation_clip_to_action_range}"
        )
        print(
            "success_thresh = "
            f"x:{env.stop_vise_eef_world_x_diff_threshold}, "
            f"y:{env.stop_vise_eef_world_y_diff_threshold}, "
            f"z:{env.stop_vise_eef_world_z_diff_threshold}"
        )
        print(f"default_kd     = {format_array(env.default_kd, precision=3)}")
        print(f"default_dd     = {format_array(env.default_dd, precision=3)}")
        print(f"default_md     = {format_array(env.default_md, precision=3)}")
        print(
            f"rbf_enabled    = "
            f"{env.rbf_admittance_compensator.enabled}"
        )
        print(
            f"rbf_apply_ctrl = "
            f"{env.rbf_admittance_compensator.apply_to_control}"
        )
        print(
            f"rbf_num_basis  = "
            f"{env.rbf_admittance_compensator.num_basis}"
        )
        print(f"joint_speed_unit = {env.joint_speed_unit}")
        print(f"if_change_k    = {IF_CHANGE_K}")
        print(f"policy_device  = {POLICY_DEVICE}")
        print(f"deterministic  = {ENV_CONFIG['deterministic']}")
        print(f"dry_run        = {ENV_CONFIG['step_dry_run_no_servo']}")
        print(f"policy_period_s= {POLICY_PERIOD_SEC:.4f}")
        print(f"run_duration_s = {RUN_DURATION_SEC:.3f}")
        print(f"total_steps    = {total_steps}")
        print(f"log_every_n    = {LOG_EVERY_N_STEPS}")
        print(f"step_wait_mode = {env_config['step_wait_mode']}")
        print(f"auto_step_max  = {env_config['step_max']}")
        print(f"actor_path     = {ACTOR_PATH}")

        policy = build_policy_from_env(env, ACTOR_PATH)
        env.start_servo(sync_from_robot=True)
        env.set_target_velocity(np.zeros(6, dtype=float))

        print("\n异步模式")
        print("RL 线程将按固定 rl_dt 做观测、推理和非阻塞 action submit。")
        print("servo 线程将持续按固定 admittance_dt 做导纳积分、IK 和关节命令下发。")

        result_queue = queue.Queue()
        stop_event = threading.Event()
        rbf_range_tracker = VectorRangeTracker()
        worker = threading.Thread(
            target=env.run_async_policy_loop,
            kwargs={
                "policy": policy,
                "total_steps": total_steps,
                "if_change_k": IF_CHANGE_K,
                "policy_period_sec": POLICY_PERIOD_SEC,
                "result_queue": result_queue,
                "stop_event": stop_event,
            },
            name="rl_policy_async_loop",
            daemon=True,
        )

        try:
            worker.start()
            should_stop = False
            worker_error = None
            while worker.is_alive() or not result_queue.empty():
                try:
                    message = result_queue.get(timeout=ASYNC_STATUS_POLL_SEC)
                except queue.Empty:
                    continue

                message_type = message["type"]
                if message_type == "step":
                    step_idx = int(message["step_idx"])
                    next_obs = message["next_obs"]
                    reward = message["reward"]
                    done = bool(message["done"])
                    step_info = build_real_step_info(
                        info=message["info"],
                        done=done,
                        vise_pose_w=ENV_CONFIG["vise_pose_w"],
                        action_info=message.get("action_info"),
                        obs=message.get("obs"),
                    )
                    update_rbf_range_tracker(rbf_range_tracker, step_info)
                    schedule_lag_sec = float(message["schedule_lag_sec"])
                    infer_time_sec = float(message["infer_time_sec"])
                    step_wall_time_sec = float(message["step_wall_time_sec"])

                    _ = reward
                    _ = next_obs
                    _ = done

                    if should_log_step(step_idx, done=done):
                        print_real_step_summary(
                            step_idx=step_idx,
                            total_steps=total_steps,
                            step_info=step_info,
                            loop_elapsed_sec=message.get("loop_elapsed_sec"),
                        )
                        print_real_controller_summary(
                            step_idx=step_idx,
                            total_steps=total_steps,
                            step_info=step_info,
                        )
                        print_real_rbf_summary(
                            step_idx=step_idx,
                            total_steps=total_steps,
                            step_info=step_info,
                        )
                        print_real_nn_input_summary(
                            step_idx=step_idx,
                            total_steps=total_steps,
                            step_info=step_info,
                        )
                        print_real_execution_summary(
                            step_idx=step_idx,
                            total_steps=total_steps,
                            step_info=step_info,
                        )
                        print_real_timing_summary(
                            step_idx=step_idx,
                            total_steps=total_steps,
                            policy_period_sec=POLICY_PERIOD_SEC,
                            schedule_lag_sec=schedule_lag_sec,
                            infer_time_sec=infer_time_sec,
                            step_wall_time_sec=step_wall_time_sec,
                            policy_timing=message.get("policy_timing"),
                            waited_for_rl_window=(
                                step_info.get("step_wait_mode", "full_window") == "full_window"
                            ),
                        )
                        print("\n")

                elif message_type == "done":
                    done_step_idx = int(message["step_idx"])
                    step_info = build_real_step_info(
                        info=message.get("info", {}),
                        done=True,
                        vise_pose_w=ENV_CONFIG["vise_pose_w"],
                        action_info=message.get("action_info"),
                        obs=message.get("obs"),
                    )
                    if step_info.get("vise_eef_world_pos_stop", False):
                        print("成功插入虎钳")
                    stop_reason = build_stop_reason(step_info)
                    print(
                        f"达到终止条件，提前结束真机策略测试。"
                        f"step={done_step_idx}/{total_steps} | "
                        f"t={float(message.get('loop_elapsed_sec', float('nan'))):.3f}s | "
                        f"reason={stop_reason}"
                    )
                    should_stop = True
                elif message_type == "finished":
                    should_stop = True
                elif message_type == "stopped":
                    should_stop = True
                elif message_type == "error":
                    worker_error = message["error"]
                    should_stop = True

                if should_stop:
                    stop_event.set()

            worker.join(timeout=2.0)
            if worker_error is not None:
                raise RuntimeError(f"异步 RL 线程执行失败: {worker_error}") from worker_error
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C，准备停止真机策略测试。")
            stop_event.set()
            worker.join(timeout=2.0)

        print(
            "\n真机策略测试结束。\n"
            "脚本退出时会调用 `env.close()`，尽量停止 servo 并保持当前位置。"
        )
        print_rbf_range_summary(rbf_range_tracker)
    finally:
        if env is not None:
            env.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
