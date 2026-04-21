import numpy as np
from .ros_env import RosEnv
from developsuit.utils.rm75_analytical_ik_fk import (
    fk_mdh,
    jac,
    rm75_6d_analytical_ik_quat,
    rm75_6d_params,
)
from developsuit.utils.transform_utils import quat2mat_wxyz, mat2quat_wxyz


def _normalize_quat_wxyz(quat):
    quat = np.asarray(quat, dtype=float).reshape(4)
    quat_norm = np.linalg.norm(quat)
    if np.isclose(quat_norm, 0.0):
        raise ValueError("四元数不能为零。")

    quat = quat / quat_norm
    if quat[0] < 0:
        quat = -quat
    return quat


def _normalize_pose_wxyz(pose):
    pose = np.asarray(pose, dtype=float).reshape(7).copy()
    pose[3:] = _normalize_quat_wxyz(pose[3:])
    return pose


def _translate_pose_along_local_z_wxyz(pose, offset_z_m):
    """保持姿态不变，沿位姿自身局部 Z 轴平移指定距离。"""
    pose = _normalize_pose_wxyz(pose)
    rotmat = quat2mat_wxyz(pose[3:])
    translated_pose = pose.copy()
    translated_pose[:3] = pose[:3] + rotmat[:, 2] * float(offset_z_m)
    return translated_pose


def _wrapped_angle_distance(q1, q2):
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    return np.abs(np.arctan2(np.sin(q1 - q2), np.cos(q1 - q2)))


def _quat_angle_error_rad_wxyz(quat1, quat2):
    quat1 = _normalize_quat_wxyz(quat1)
    quat2 = _normalize_quat_wxyz(quat2)
    dot = float(np.clip(np.abs(np.dot(quat1, quat2)), 0.0, 1.0))
    return 2.0 * np.arccos(dot)


def _fk_pose_wxyz_from_joint6(joint_6d, *, d6_tcp_m):
    params = rm75_6d_params(tcp_offset_m=d6_tcp_m)
    transform = fk_mdh(
        np.asarray(joint_6d, dtype=float),
        params["a"],
        params["alpha"],
        params["d"],
        params["offset"],
    )
    pose = np.empty(7, dtype=float)
    pose[:3] = transform[:3, 3]
    pose[3:] = mat2quat_wxyz(transform[:3, :3])
    return pose


def _ensure_points_shape(points):
    points = np.asarray(points, dtype=float)
    squeeze_output = points.ndim == 1
    points = points.reshape(1, 3) if squeeze_output else points.reshape(-1, 3)
    return points, squeeze_output


def _mask_solutions_within_limits(solutions_6d, *, d6_tcp_m):
    solutions_6d = np.asarray(solutions_6d, dtype=float)
    joint_limits = rm75_6d_params(tcp_offset_m=d6_tcp_m)["jlim"]
    lower_limits = joint_limits[:, 0]
    upper_limits = joint_limits[:, 1]
    return np.all(
        (solutions_6d >= lower_limits) & (solutions_6d <= upper_limits),
        axis=1,
    )


def _format_array_3(values):
    values = np.asarray(values, dtype=float)
    return np.array2string(
        values,
        separator=", ",
        formatter={"float_kind": lambda x: f"{x:.3f}"},
    )


def _format_array(values):
    values = np.asarray(values, dtype=float)
    return np.array2string(
        values,
        separator=", ",
        formatter={"float_kind": lambda x: f"{x:.6f}"},
    )


def _default_base_pose_wxyz():
    """
    返回默认的 `base_pose = [p_wb, q_wb]`。

    这里严格遵循 `transform_utils` 的约定：
    `quat2mat_wxyz(q_wb)` 返回 `R_world_from_base`，即 base 的轴在 world 中的表达。

    默认坐标轴约定：
    - world: x-left, y-back, z-up
    - base : x-right, y-down, z-forward
    """
    rot_world_from_base = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=float,
    )
    return np.array(
        [0.0, 0.0, 0.0, *mat2quat_wxyz(rot_world_from_base)],
        dtype=float,
    )


class BaseEnv(RosEnv):
    def __init__(
        self,
        get_data_path,
        config=None,
        base_pose=None,
        **kwargs,
    ):
        config = {} if config is None else dict(config)
        base_pose = config.get("base_pose", base_pose)
        self.base_pose = _default_base_pose_wxyz() if base_pose is None else np.asarray(
            base_pose,
            dtype=float,
        ).reshape(7)
        self.base_pose = _normalize_pose_wxyz(self.base_pose)
        self.rot_world_from_base = quat2mat_wxyz(self.base_quat)
        self.rot_base_from_world = self.rot_world_from_base.T

        # 夹取点（eef point）相对于ros中默认定义的tcp的偏移(沿tool coordiation 的Z轴的平移量)
        tcp_to_eef_offset_z_m = float(config.get("tcp_to_eef_offset_z_m", 0.019))
        
        super().__init__(
            get_data_path=get_data_path,
            config=config,
            tcp_to_eef_offset_z_m=tcp_to_eef_offset_z_m,
            **kwargs,
        )

    def _validate_base_pose(self):
        self.base_pose[3:] = _normalize_quat_wxyz(self.base_pose[3:])

    def world_to_base(self, points_w):
        """
        将 world 坐标系中的点转换到 base 坐标系。

        `base_pose[:3]` 表示 p_wb，`base_pose[3:]` 表示 q_wb(wxyz)。
        """
        points_w, squeeze_output = _ensure_points_shape(points_w)
        points_b = (points_w - self.base_pos) @ self.rot_world_from_base

        if squeeze_output:
            return points_b.reshape(3)
        return points_b

    def base_to_world(self, points_b):
        """
        将 base 坐标系中的点转换到 world 坐标系。

        `base_pose[:3]` 表示 p_wb，`base_pose[3:]` 表示 q_wb(wxyz)。
        """
        points_b, squeeze_output = _ensure_points_shape(points_b)
        points_w = points_b @ self.rot_base_from_world + self.base_pos

        if squeeze_output:
            return points_w.reshape(3)
        return points_w

    def pose_base_to_world_wxyz(self, pose_b):
        """将 base 系下的位姿 `[x, y, z, qw, qx, qy, qz]` 转到 world 系。"""
        pose_b = _normalize_pose_wxyz(pose_b)

        pose_w = np.empty(7, dtype=float)
        pose_w[:3] = self.base_to_world(pose_b[:3])

        rot_base_from_target = quat2mat_wxyz(pose_b[3:])
        rot_world_from_target = self.rot_world_from_base @ rot_base_from_target
        pose_w[3:] = mat2quat_wxyz(rot_world_from_target)
        return pose_w

    def pose_world_to_base_wxyz(self, pose_w):
        """将 world 系下的位姿 `[x, y, z, qw, qx, qy, qz]` 转到 base 系。"""
        pose_w = _normalize_pose_wxyz(pose_w)

        pose_b = np.empty(7, dtype=float)
        pose_b[:3] = self.world_to_base(pose_w[:3])

        rot_world_from_target = quat2mat_wxyz(pose_w[3:])
        rot_base_from_target = self.rot_base_from_world @ rot_world_from_target
        pose_b[3:] = mat2quat_wxyz(rot_base_from_target)
        return pose_b

    def get_tcp_pose_world_state(self):
        """同时读取最新 world 系下的 TCP 位姿和该观测对应的时间戳。"""
        tcp_pose_b, time1 = self.get_tcp_pose_base_state()
        tcp_pose_w = self.pose_base_to_world_wxyz(tcp_pose_b)
        return tcp_pose_w, time1

    def get_eef_pose_world_state(self):
        """同时读取最新 world 系下的 EEF 位姿和该观测对应的时间戳。"""
        eef_pose_b, time1 = self.get_eef_pose_base_state()
        eef_pose_w = self.pose_base_to_world_wxyz(eef_pose_b)
        return eef_pose_w, time1

    def get_wrench_world_state(self):
        """
        读取当前 world 系下描述的六维力和对应时间戳。

        与 `get_wrench_base_state()` 一样，这里只做坐标轴旋转，不做参考点平移修正。
        """
        wrench_b, time1 = self.get_wrench_base_state()

        wrench_w = np.empty(6, dtype=float)
        wrench_w[:3] = self.rot_world_from_base @ wrench_b[:3]
        wrench_w[3:] = self.rot_world_from_base @ wrench_b[3:]
        return wrench_w, time1

    def get_wrench_world_filtered_state(self):
        """
        读取后台线程维护的低通滤波后的 world 系六维力和对应时间戳。

        与 `get_wrench_world_state()` 一样，这里只做坐标轴旋转，不做参考点平移修正。
        """
        wrench_b, time1 = self.get_wrench_base_filtered_state()

        wrench_w = np.empty(6, dtype=float)
        wrench_w[:3] = self.rot_world_from_base @ wrench_b[:3]
        wrench_w[3:] = self.rot_world_from_base @ wrench_b[3:]
        return wrench_w, time1

    def _twist_base_to_world(self, twist_b):
        """将 base 系下的 6 维 twist `[vx, vy, vz, wx, wy, wz]` 转到 world 系。"""
        twist_b = np.asarray(twist_b, dtype=float).reshape(6)
        twist_w = np.empty(6, dtype=float)
        twist_w[:3] = self.rot_world_from_base @ twist_b[:3]
        twist_w[3:] = self.rot_world_from_base @ twist_b[3:]
        return twist_w

    def _reraise_world_pose_ik_error(self, exc, *, target_pose_w, target_pose_b):
        """为 world 系入口补充 world/base 目标位姿上下文后重新抛出 IK 相关错误。"""
        message = str(exc)
        ik_error_markers = (
            "目标 base 位姿未求得可执行的 IK 解",
            "IK candidates failed FK playback validation",
        )
        if not any(marker in message for marker in ik_error_markers):
            raise exc

        raise RuntimeError(
            f"{message}\n"
            f"target_pose_w: {_format_array(target_pose_w)}\n"
            f"target_pose_b_from_world: {_format_array(target_pose_b)}"
        ) from exc

    def _resolve_target_joint_6d_for_base_pose(
        self,
        target_pose_b,
        *,
        d6_tcp_m=0.1612,
        prune_by_limits=True,
        fk_validation_position_tolerance=1e-6,
        fk_validation_rotation_tolerance=1e-6,
    ):
        """将 base 系末端目标位姿解析为最终选中的六维关节角。"""
        target_pose_b = _normalize_pose_wxyz(target_pose_b)
        target_pos_b = target_pose_b[:3]
        target_quat_b = target_pose_b[3:]

        current_joint_7d, _ = self.get_qpos_state()
        current_joint_6d = np.delete(current_joint_7d, 2)

        all_solutions_6d = rm75_6d_analytical_ik_quat(
            target_pos=target_pos_b,
            target_quat_wxyz=target_quat_b,
            tcp_offset_m=d6_tcp_m,
            prune_by_limits=False,
            q_seed=current_joint_6d,
        )
        if all_solutions_6d is None or len(all_solutions_6d) == 0:
            raise RuntimeError(
                "目标 base 位姿未求得可执行的 IK 解。\n"
                f"target_pose_b: {target_pose_b}"
            )

        all_solutions_6d = np.asarray(all_solutions_6d, dtype=float)
        all_model_poses_b = np.asarray(
            [
                _fk_pose_wxyz_from_joint6(solution_6d, d6_tcp_m=d6_tcp_m)
                for solution_6d in all_solutions_6d
            ],
            dtype=float,
        )
        fk_position_errors = np.linalg.norm(
            all_model_poses_b[:, :3] - target_pos_b.reshape(1, 3),
            axis=1,
        )
        fk_rotation_errors = np.asarray(
            [
                _quat_angle_error_rad_wxyz(model_pose_b[3:], target_quat_b)
                for model_pose_b in all_model_poses_b
            ],
            dtype=float,
        )
        fk_valid_mask = (
            (fk_position_errors <= fk_validation_position_tolerance)
            & (fk_rotation_errors <= fk_validation_rotation_tolerance)
        )
        if not np.any(fk_valid_mask):
            best_fk_index = int(
                np.argmin(
                    fk_position_errors
                    + np.maximum(fk_rotation_errors, 0.0)
                )
            )
            raise RuntimeError(
                "IK candidates failed FK playback validation.\n"
                f"target_pose_b: {target_pose_b}\n"
                f"best_candidate_joint_6d: {all_solutions_6d[best_fk_index]}\n"
                f"best_candidate_position_error_m: {fk_position_errors[best_fk_index]:.6e}\n"
                f"best_candidate_rotation_error_rad: {fk_rotation_errors[best_fk_index]:.6e}"
            )

        solution_costs = np.sum(
            _wrapped_angle_distance(all_solutions_6d, current_joint_6d),
            axis=1,
        )
        limit_mask = _mask_solutions_within_limits(
            all_solutions_6d,
            d6_tcp_m=d6_tcp_m,
        )
        selection_mask = fk_valid_mask.copy()
        if prune_by_limits and np.any(limit_mask & fk_valid_mask):
            selection_mask &= limit_mask

        best_index = int(np.argmin(np.where(selection_mask, solution_costs, np.inf)))
        target_joint_6d = np.asarray(
            all_solutions_6d[best_index],
            dtype=float,
        )
        return target_joint_6d, target_pose_b

    def _confirm_reset_if_far(
        self,
        current_joint,
        target_joint,
        *,
        joint_distance_threshold,
        reset_desc,
        reset_content=None,
        reset_content_label="重置目标",
    ):
        """若重置目标在关节空间中过远，则在终端询问是否继续。"""
        if joint_distance_threshold is None:
            return

        joint_distance_threshold = float(joint_distance_threshold)
        if joint_distance_threshold < 0.0:
            raise ValueError("`joint_distance_threshold` must be non-negative.")

        current_joint = np.asarray(current_joint, dtype=float)
        target_joint = np.asarray(target_joint, dtype=float)
        joint_deltas = _wrapped_angle_distance(target_joint, current_joint)

        if not np.any(joint_deltas > joint_distance_threshold):
            return

        current_pose, _ = self.get_tcp_pose_base_state()

        print("\n检测到本次重置在关节空间中的距离较大。")
        print(f"当前关节角 (rad): {_format_array_3(current_joint)}")
        print(f"当前末端位姿: {_format_array_3(current_pose)}")
        print(f"重置方式: {reset_desc}")
        if reset_content is not None:
            print(f"{reset_content_label}: {_format_array_3(reset_content)}")
        print(f"关节角差 (deg): {_format_array_3(np.rad2deg(joint_deltas))}")
        user_input = input(
            "\n检测到关节角差超过阈值 "
            f"{joint_distance_threshold:.4f} rad "
            f"({np.rad2deg(joint_distance_threshold):.2f} deg)。"
            "是否继续重置？[y/N]: "
        ).strip().lower()
        if user_input not in {"y", "yes"}:
            raise RuntimeError("Reset cancelled by user.")

    def _start_gripper_reset(self):
        """在机械臂重置前先开环发送一次张开夹爪命令。"""
        self.move_gripper(1, block=False)

    def tcp_jac(self, q_6d=None, *, d7_tcp_m=0.1612):
        """
        返回 TCP 点在 base 系下的 6x6 几何雅各比矩阵。

        若 `q_6d` 为 `None`，则默认读取当前机械臂的六维关节角。
        """
        if q_6d is None:
            q_6d, _ = self.get_qpos_state_6d()
        q_6d = np.asarray(q_6d, dtype=float).reshape(6)
        return jac(q_6d, tcp_offset_m=d7_tcp_m)

    def eef_jac(self, q_6d=None, *, d7_tcp_m=0.1612):
        """
        返回 EEF 点在 base 系下的 6x6 几何雅各比矩阵。

        当前假设 EEF 与 TCP 坐标系方向一致，且仅相对 TCP 沿局部 Z 轴
        偏移 `self.tcp_to_eef_offset_z_m` 米。因此 EEF 对应的 MDH 末端点可视为：
        `tcp_offset_m = d7_tcp_m + self.tcp_to_eef_offset_z_m`

        若 `q_6d` 为 `None`，则默认读取当前机械臂的六维关节角。
        """
        if q_6d is None:
            q_6d, _ = self.get_qpos_state_6d()
        q_6d = np.asarray(q_6d, dtype=float).reshape(6)
        return jac(
            q_6d,
            tcp_offset_m=d7_tcp_m + float(self.tcp_to_eef_offset_z_m),
        )

    def get_tcp_vel_base(self, q_6d=None, qvel_6d=None, *, d7_tcp_m=0.1612):
        """
        返回 TCP 点在 base 系下的 6 维速度 `[vx, vy, vz, wx, wy, wz]` 和时间戳。

        默认使用当前观测到的六维关节角速度 `qvel_6d`。
        若未给 `q_6d`，则默认读取当前机械臂的六维关节角。
        """
        if q_6d is None:
            q_6d, _ = self.get_qpos_state_6d()

        if qvel_6d is None:
            qvel_6d, time1 = self.get_qvel_state_6d()
        else:
            _, time1 = self.get_qvel_state_6d()

        q_6d = np.asarray(q_6d, dtype=float).reshape(6)
        qvel_6d = np.asarray(qvel_6d, dtype=float).reshape(6)
        tcp_twist_b = self.tcp_jac(q_6d, d7_tcp_m=d7_tcp_m) @ qvel_6d
        return tcp_twist_b, time1

    def get_eef_vel_base(self, q_6d=None, qvel_6d=None, *, d7_tcp_m=0.1612):
        """
        返回 EEF 点在 base 系下的 6 维速度 `[vx, vy, vz, wx, wy, wz]` 和时间戳。

        默认使用当前观测到的六维关节角速度 `qvel_6d`。
        若未给 `q_6d`，则默认读取当前机械臂的六维关节角。
        """
        if q_6d is None:
            q_6d, _ = self.get_qpos_state_6d()

        if qvel_6d is None:
            qvel_6d, time1 = self.get_qvel_state_6d()
        else:
            _, time1 = self.get_qvel_state_6d()

        q_6d = np.asarray(q_6d, dtype=float).reshape(6)
        qvel_6d = np.asarray(qvel_6d, dtype=float).reshape(6)
        eef_twist_b = self.eef_jac(q_6d, d7_tcp_m=d7_tcp_m) @ qvel_6d
        return eef_twist_b, time1

    def get_tcp_vel_world(self, q_6d=None, qvel_6d=None, *, d7_tcp_m=0.1612):
        """
        返回 TCP 点在 world 系下的 6 维速度 `[vx, vy, vz, wx, wy, wz]` 和时间戳。
        """
        tcp_twist_b, time1 = self.get_tcp_vel_base(
            q_6d=q_6d,
            qvel_6d=qvel_6d,
            d7_tcp_m=d7_tcp_m,
        )
        tcp_twist_w = self._twist_base_to_world(tcp_twist_b)
        return tcp_twist_w, time1

    def get_eef_vel_world(self, q_6d=None, qvel_6d=None, *, d7_tcp_m=0.1612):
        """
        返回 EEF 点在 world 系下的 6 维速度 `[vx, vy, vz, wx, wy, wz]` 和时间戳。
        """
        eef_twist_b, time1 = self.get_eef_vel_base(
            q_6d=q_6d,
            qvel_6d=qvel_6d,
            d7_tcp_m=d7_tcp_m,
        )
        eef_twist_w = self._twist_base_to_world(eef_twist_b)
        return eef_twist_w, time1

    def _print_reached_pose_world(self, *, frame_name):
        """
        打印当前末端在 world 坐标系下的实际位姿。

        参数:
        - `frame_name`: `"TCP"` 或 `"EEF"`，用于标注输出的是哪个末端坐标系
        """
        frame_name = str(frame_name).upper()
        if frame_name == "TCP":
            pose_w, _ = self.get_tcp_pose_world_state()
        elif frame_name == "EEF":
            pose_w, _ = self.get_eef_pose_world_state()
        else:
            raise ValueError(f"Unsupported frame name: {frame_name}")

        print(
            f"{frame_name} 末端已到达（world坐标系, [x, y, z, qw, qx, qy, qz]）："
            f"{_format_array(pose_w)}"
        )

    def move_arm_to_tcp_pose_base(
        self,
        target_tcp_pose_b,
        *,
        d7_tcp_m=0.1612,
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
        reached_frame_name="TCP",
    ):
        """
        给入 base 坐标系下的目标位姿，使用解析 IK 求解并执行 6 维关节控制。
        求解时始终读取当前关节角作为参考，选择距离当前姿态最近的 IK 解。

        `target_pose_b[:3]` 为目标位置，`target_pose_b[3:]` 为 wxyz 四元数。
        """
        target_joint_6d, target_tcp_pose_b = self._resolve_target_joint_6d_for_base_pose(
            target_pose_b=target_tcp_pose_b,
            d6_tcp_m=d7_tcp_m,
            prune_by_limits=prune_by_limits,
            fk_validation_position_tolerance=fk_validation_position_tolerance,
            fk_validation_rotation_tolerance=fk_validation_rotation_tolerance,
        )

        final_position, final_time = None, None
        final_position, final_time = self.move_arm_joints_6d(
            target_joint_6d=target_joint_6d,
            speed=speed,
            block=block,
            trajectory_connect=trajectory_connect,
            dof=dof,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )

        if block:
            self._print_reached_pose_world(frame_name=reached_frame_name)

        return target_joint_6d, final_position, final_time

    def move_arm_to_eef_pose_base(
        self,
        target_eef_pose_b,
        *,
        d7_tcp_m=0.1612,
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
    ):
        """
        给入 base 坐标系下的目标 EEF 位姿，并按对应 TCP 位姿执行运动。

        当前假设 EEF 与 TCP 坐标系方向一致，仅相对 TCP 沿局部 Z 轴平移
        `self.tcp_to_eef_offset_z_m` 米。因此有：
        `p_tcp = p_eef - R_eef[:, 2] * self.tcp_to_eef_offset_z_m`
        """
        target_tcp_pose_b = _translate_pose_along_local_z_wxyz(
            target_eef_pose_b,
            -self.tcp_to_eef_offset_z_m,
        )
        return self.move_arm_to_tcp_pose_base(
            target_tcp_pose_b=target_tcp_pose_b,
            d7_tcp_m=d7_tcp_m,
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
            reached_frame_name="EEF",
        )

    def move_arm_to_tcp_pose_world(
        self,
        target_tcp_pose_w,
        *,
        d7_tcp_m=0.1612,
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
    ):
        """
        给入 world 坐标系下的目标 TCP 位姿，转换到 base 系后执行运动。

        `target_tcp_pose_w[:3]` 为 world 系下描述的位置，
        `target_tcp_pose_w[3:]` 为 wxyz 四元数。
        """
        target_tcp_pose_b = self.pose_world_to_base_wxyz(target_tcp_pose_w)
        try:
            return self.move_arm_to_tcp_pose_base(
                target_tcp_pose_b=target_tcp_pose_b,
                d7_tcp_m=d7_tcp_m,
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
        except RuntimeError as exc:
            self._reraise_world_pose_ik_error(
                exc,
                target_pose_w=target_tcp_pose_w,
                target_pose_b=target_tcp_pose_b,
            )

    def move_arm_to_eef_pose_world(
        self,
        target_eef_pose_w,
        *,
        d7_tcp_m=0.1612,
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
    ):
        """
        给入 world 坐标系下的目标 EEF 位姿，转换到 base 系后执行运动。

        `target_eef_pose_w[:3]` 为 world 系下描述的位置，
        `target_eef_pose_w[3:]` 为 wxyz 四元数。
        """
        target_eef_pose_b = self.pose_world_to_base_wxyz(target_eef_pose_w)
        try:
            return self.move_arm_to_eef_pose_base(
                target_eef_pose_b=target_eef_pose_b,
                d7_tcp_m=d7_tcp_m,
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
        except RuntimeError as exc:
            self._reraise_world_pose_ik_error(
                exc,
                target_pose_w=target_eef_pose_w,
                target_pose_b=target_eef_pose_b,
            )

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
    ):
        """
        重置机械臂状态。

        默认情况下回到 7 维零位。
        若给定 `target_joint_6d`，则按六维关节角控制机械臂。
        若给定 `target_pose_b`，则按 base 坐标系下的目标末端位姿进行 IK 控制。
        重置开始前会先开环发送一次 `move_gripper(1, block=False)`。
        若 `reset_joint_pose=False`，则跳过机械臂关节重置，只进行夹爪初始化。

        `target_joint_6d` 与 `target_pose_b` 只能二选一。
        若设置 `joint_distance_threshold`，则当任一关节的环形角度差超过该阈值时，
        会在命令行询问是否继续重置。
        """
        if target_joint_6d is not None and target_pose_b is not None:
            raise ValueError(
                "`target_joint_6d` and `target_pose_b` are mutually exclusive."
            )

        current_joint_7d, _ = self.get_qpos_state()

        if reset_gripper:
            self._start_gripper_reset()

        if not reset_joint_pose:
            return current_joint_7d

        if target_joint_6d is not None:
            current_joint_6d = np.delete(current_joint_7d, 2)
            target_joint_6d = np.asarray(target_joint_6d, dtype=float)
            self._confirm_reset_if_far(
                current_joint=current_joint_6d,
                target_joint=target_joint_6d,
                joint_distance_threshold=joint_distance_threshold,
                reset_desc="target_joint_6d",
                reset_content=target_joint_6d,
                reset_content_label="将执行的目标关节角 (rad)",
            )
            self._start_gripper_reset()
            return self.move_arm_joints_6d(
                target_joint_6d=target_joint_6d,
                speed=speed,
                block=block,
                trajectory_connect=trajectory_connect,
                dof=dof,
                timeout_sec=timeout_sec,
                interval_sec=interval_sec,
                position_tolerance=position_tolerance,
                stable_reads=stable_reads,
            )

        if target_pose_b is not None:
            current_joint_6d = np.delete(current_joint_7d, 2)
            target_joint_6d, target_pose_b = self._resolve_target_joint_6d_for_base_pose(
                target_pose_b=target_pose_b,
                d6_tcp_m=d6_tcp_m,
                prune_by_limits=prune_by_limits,
                fk_validation_position_tolerance=fk_validation_position_tolerance,
                fk_validation_rotation_tolerance=fk_validation_rotation_tolerance,
            )
            self._confirm_reset_if_far(
                current_joint=current_joint_6d,
                target_joint=target_joint_6d,
                joint_distance_threshold=joint_distance_threshold,
                reset_desc="target_pose_b",
                reset_content=target_pose_b,
                reset_content_label="将执行的目标末端位姿",
            )
            self._start_gripper_reset()
            final_position, final_time = self.move_arm_joints_6d(
                target_joint_6d=target_joint_6d,
                speed=speed,
                block=block,
                trajectory_connect=trajectory_connect,
                dof=dof,
                timeout_sec=timeout_sec,
                interval_sec=interval_sec,
                position_tolerance=position_tolerance,
                stable_reads=stable_reads,
            )
            if block:
                self._print_reached_pose_world(frame_name="TCP")
            return target_joint_6d, final_position, final_time

        zero_joint = np.zeros(self.arm_joint_num, dtype=float)
        self._confirm_reset_if_far(
            current_joint=current_joint_7d,
            target_joint=zero_joint,
            joint_distance_threshold=joint_distance_threshold,
            reset_desc="zero_joint",
            reset_content=zero_joint,
            reset_content_label="将执行的目标关节角 (rad)",
        )
        self.move_arm_joints(
            target_joint=zero_joint,
            speed=speed,
            block=block,
            trajectory_connect=trajectory_connect,
            dof=self.arm_joint_num if dof is None else dof,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )
        return zero_joint

    @property
    def base_pos(self):
        """base 原点在 world 坐标系下的位置 p_wb。"""
        return self.base_pose[:3]

    @property
    def base_quat(self):
        """base 相对 world 的旋转四元数 q_wb，格式为 wxyz。"""
        return self.base_pose[3:]
