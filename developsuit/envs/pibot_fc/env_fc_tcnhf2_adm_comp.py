from collections import deque

import numpy as np

from developsuit.envs.pibot_base_env.pibotenv_FC_HF import PiBotEnv
from developsuit.utils.transform_utils import (
    axisangle2quat,
    mat2eul,
    mat2quat,
    quat2axisangle,
    quat2mat,
)


def _as_float_array(value, *, size=None, default=None, min_value=None, name="value"):
    if value is None:
        if default is None:
            raise ValueError(f"`{name}` must not be None.")
        value = default

    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        if size is None:
            array = array.reshape(1)
        else:
            array = np.full(size, float(array), dtype=np.float32)
    else:
        array = array.reshape(-1).astype(np.float32, copy=False)
        if size is not None and array.size != size:
            raise ValueError(f"`{name}` must have exactly {size} elements, got {array.size}.")

    if min_value is not None and np.any(array < min_value):
        raise ValueError(f"`{name}` must be >= {min_value}, got {array}.")
    return array.copy()


class CartesianAdmittanceController:
    """Numpy version of the Cartesian admittance controller used by the Warp env."""

    def __init__(
        self,
        md=np.diag([5.0, 5.0, 5.0, 5.0, 5.0, 5.0]),
        dd=np.diag([300.0, 300.0, 300.0, 300.0, 300.0, 300.0]),
        kd=np.diag([100.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
        dt=0.01,
        max_translational_error_m=0.015,
        max_rotational_error_rad=0.15,
        max_translational_speed_mps=0.05,
        max_rotational_speed_radps=0.2,
    ):
        self.Md = md.astype(np.float32, copy=True)
        self.Md_inv = np.linalg.inv(self.Md)
        self.Dd = dd.astype(np.float32, copy=True)
        self.Kd = kd.astype(np.float32, copy=True)
        self.dt = float(dt)
        self.x_c = np.zeros(6, dtype=np.float32)
        self.x_c_dot = np.zeros(6, dtype=np.float32)
        self.max_translational_error_m = float(max_translational_error_m)
        self.max_rotational_error_rad = float(max_rotational_error_rad)
        self.max_translational_speed_mps = float(max_translational_speed_mps)
        self.max_rotational_speed_radps = float(max_rotational_speed_radps)

    def set_gains(self, *, dd=None, kd=None):
        if dd is not None:
            dd = np.asarray(dd, dtype=np.float32)
            self.Dd = np.diag(dd) if dd.ndim == 1 else dd.astype(np.float32, copy=True)
        if kd is not None:
            kd = np.asarray(kd, dtype=np.float32)
            self.Kd = np.diag(kd) if kd.ndim == 1 else kd.astype(np.float32, copy=True)

    def forward(self, x_d, F_ext, x_d_dot=None, x_d_ddot=None):
        x_d = np.asarray(x_d, dtype=np.float32).reshape(-1)
        F_ext = np.asarray(F_ext, dtype=np.float32).reshape(-1)
        x_d_dot = (
            np.zeros(6, dtype=np.float32)
            if x_d_dot is None
            else np.asarray(x_d_dot, dtype=np.float32).reshape(-1)
        )
        x_d_ddot = (
            np.zeros(6, dtype=np.float32)
            if x_d_ddot is None
            else np.asarray(x_d_ddot, dtype=np.float32).reshape(-1)
        )

        e = self.x_c - x_d
        e_trans = e[0:3]
        e_rot = e[3:6]

        trans_norm = np.linalg.norm(e_trans)
        if trans_norm > self.max_translational_error_m:
            e_trans = e_trans * (self.max_translational_error_m / max(trans_norm, 1e-6))
            x_d[0:3] = self.x_c[0:3] - e_trans

        rot_norm = np.linalg.norm(e_rot)
        if rot_norm > self.max_rotational_error_rad:
            e_rot = e_rot * (self.max_rotational_error_rad / max(rot_norm, 1e-6))
            x_d[3:6] = self.x_c[3:6] - e_rot

        e = np.concatenate([e_trans, e_rot]).astype(np.float32, copy=False)
        de = self.x_c_dot - x_d_dot

        dde = self.Md_inv @ (F_ext - self.Dd @ de - self.Kd @ e)
        ddxc = x_d_ddot + dde

        self.x_c_dot += ddxc * self.dt
        self.x_c_dot[0:3] = np.clip(
            self.x_c_dot[0:3],
            -self.max_translational_speed_mps,
            self.max_translational_speed_mps,
        )
        self.x_c_dot[3:6] = np.clip(
            self.x_c_dot[3:6],
            -self.max_rotational_speed_radps,
            self.max_rotational_speed_radps,
        )
        self.x_c += self.x_c_dot * self.dt

        return self.x_c.copy(), x_d.copy()

    def reset(self):
        self.x_c.fill(0.0)
        self.x_c_dot.fill(0.0)


class RBFAdmittanceCompensator:
    PARAMETER_ORDER = (
        "kx",
        "ky",
        "kz",
        "krx",
        "kry",
        "krz",
        "dx",
        "dy",
        "dz",
        "drx",
        "dry",
        "drz",
    )
    PARAMETER_INDEX = {name: idx for idx, name in enumerate(PARAMETER_ORDER)}

    def __init__(self, config, *, default_kd, default_dd, md_diag, damping_scale):
        cfg = {} if config is None else dict(config)
        self.enabled = bool(cfg.get("enabled", False))
        self.apply_to_control = bool(cfg.get("apply_to_control", False))
        self.normalize_basis = bool(cfg.get("normalize_basis", True))
        self.regress_to_nominal_when_inactive = bool(
            cfg.get("regress_to_nominal_when_inactive", True)
        )

        self.parameter_names = list(cfg.get("parameter_names", ["kx", "ky", "krz", "dx", "dy", "drz"]))
        if not self.parameter_names:
            raise ValueError("`rbf_admittance_compensation.parameter_names` must not be empty.")
        invalid_names = [name for name in self.parameter_names if name not in self.PARAMETER_INDEX]
        if invalid_names:
            raise ValueError(f"Unsupported RBF parameter names: {invalid_names}")
        self.parameter_indices = np.asarray(
            [self.PARAMETER_INDEX[name] for name in self.parameter_names],
            dtype=np.int64,
        )
        self.selected_dim = len(self.parameter_names)

        self.feature_force_weights = _as_float_array(
            cfg.get("feature_force_weights", [1.0, 1.0, 1.0]),
            size=3,
            min_value=0.0,
            name="feature_force_weights",
        )
        self.feature_velocity_weights = _as_float_array(
            cfg.get("feature_velocity_weights", [1.0, 1.0, 1.0]),
            size=3,
            min_value=0.0,
            name="feature_velocity_weights",
        )
        self.feature_torque_weights = _as_float_array(
            cfg.get("feature_torque_weights", [1.0, 1.0, 1.0]),
            size=3,
            min_value=0.0,
            name="feature_torque_weights",
        )
        self.feature_angular_velocity_weights = _as_float_array(
            cfg.get("feature_angular_velocity_weights", [1.0, 1.0, 1.0]),
            size=3,
            min_value=0.0,
            name="feature_angular_velocity_weights",
        )

        self.contact_force_norm_threshold = float(cfg.get("contact_force_norm_threshold", 3.0))
        self.contact_torque_norm_threshold = float(cfg.get("contact_torque_norm_threshold", 0.3))
        self.contact_feature_norm_threshold = float(cfg.get("contact_feature_norm_threshold", 0.0))

        centers = np.asarray(cfg.get("centers", [[0.0] * 6]), dtype=np.float32)
        widths = np.asarray(cfg.get("widths", [[1.0] * 6]), dtype=np.float32)
        weights = np.asarray(cfg.get("weights", [[0.0] * self.selected_dim]), dtype=np.float32)

        if centers.ndim != 2 or centers.shape[1] != 6:
            raise ValueError("`rbf_admittance_compensation.centers` must have shape [M, 6].")
        if widths.shape != centers.shape:
            raise ValueError("`rbf_admittance_compensation.widths` must match `centers` shape.")
        if weights.ndim != 2 or weights.shape != (centers.shape[0], self.selected_dim):
            raise ValueError(
                "`rbf_admittance_compensation.weights` must have shape "
                f"[{centers.shape[0]}, {self.selected_dim}]."
            )

        self.centers = centers.astype(np.float32, copy=True)
        self.widths = np.maximum(widths.astype(np.float32, copy=True), 1e-6)
        self.weights = weights.astype(np.float32, copy=True)
        self.num_basis = int(self.centers.shape[0])

        self.gamma = _as_float_array(
            cfg.get("gamma", np.ones(self.selected_dim, dtype=np.float32)),
            size=self.selected_dim,
            min_value=0.0,
            name="gamma",
        )
        self.lambda_contact = _as_float_array(
            cfg.get("lambda", np.zeros(self.selected_dim, dtype=np.float32)),
            size=self.selected_dim,
            min_value=0.0,
            name="lambda",
        )
        self.inactive_lambda = _as_float_array(
            cfg.get("inactive_lambda", self.lambda_contact),
            size=self.selected_dim,
            min_value=0.0,
            name="inactive_lambda",
        )
        self.delta_max = _as_float_array(
            cfg.get("delta_max", np.full(self.selected_dim, 1.0, dtype=np.float32)),
            size=self.selected_dim,
            min_value=0.0,
            name="delta_max",
        )

        default_theta_min = np.array(
            [50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0],
            dtype=np.float32,
        )[self.parameter_indices]
        default_theta_max = np.array(
            [220.0, 220.0, 220.0, 220.0, 220.0, 220.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0],
            dtype=np.float32,
        )[self.parameter_indices]
        self.theta_min = _as_float_array(
            cfg.get("theta_min", default_theta_min),
            size=self.selected_dim,
            name="theta_min",
        )
        self.theta_max = _as_float_array(
            cfg.get("theta_max", default_theta_max),
            size=self.selected_dim,
            name="theta_max",
        )
        if np.any(self.theta_min > self.theta_max):
            raise ValueError("`theta_min` must be <= `theta_max` elementwise.")

        self.default_kd = np.asarray(default_kd, dtype=np.float32).reshape(6)
        self.default_dd = np.asarray(default_dd, dtype=np.float32).reshape(6)
        self.md_diag = np.asarray(md_diag, dtype=np.float32).reshape(6)
        self.damping_scale = float(damping_scale)
        self.theta_residual_selected = np.zeros(self.selected_dim, dtype=np.float32)
        self.last_info = self._build_disabled_info()

    def reset(self):
        self.theta_residual_selected.fill(0.0)
        self.last_info = self._build_disabled_info()

    def _compute_dd_from_k(self, k_vector):
        k_vector = np.maximum(np.asarray(k_vector, dtype=np.float32).reshape(6), 1e-3)
        return self.damping_scale * np.sqrt(self.md_diag * k_vector)

    def _assemble_theta(self, base_k, base_d):
        theta = np.concatenate(
            [
                np.asarray(base_k, dtype=np.float32).reshape(6),
                np.asarray(base_d, dtype=np.float32).reshape(6),
            ],
            axis=0,
        ).astype(np.float32, copy=False)
        return theta

    def _build_disabled_info(self):
        base_theta = self._assemble_theta(self.default_kd, self.default_dd)
        return {
            "rbf_enabled": bool(self.enabled),
            "rbf_apply_to_control": bool(self.apply_to_control),
            "rbf_contact_active": False,
            "rbf_parameter_names": tuple(self.parameter_names),
            "rbf_wrench_local": np.zeros(6, dtype=np.float32),
            "rbf_desired_twist_local": np.zeros(6, dtype=np.float32),
            "rbf_actual_twist_local": np.zeros(6, dtype=np.float32),
            "rbf_velocity_error_local": np.zeros(6, dtype=np.float32),
            "rbf_feature_z": np.zeros(6, dtype=np.float32),
            "rbf_basis_activation": np.zeros(self.num_basis, dtype=np.float32),
            "rbf_phi_selected": np.zeros(self.selected_dim, dtype=np.float32),
            "rbf_delta_theta_selected": np.zeros(self.selected_dim, dtype=np.float32),
            "rbf_theta_residual_selected": self.theta_residual_selected.copy(),
            "rbf_theta_base_selected": base_theta[self.parameter_indices].copy(),
            "rbf_theta_applied_selected": base_theta[self.parameter_indices].copy(),
            "rbf_k_base": self.default_kd.copy(),
            "rbf_d_base": self.default_dd.copy(),
            "rbf_k_applied": self.default_kd.copy(),
            "rbf_d_applied": self.default_dd.copy(),
        }

    def _compute_feature_z(self, wrench_local, desired_twist_local, actual_twist_local):
        wrench_local = np.asarray(wrench_local, dtype=np.float32).reshape(6)
        desired_twist_local = np.asarray(desired_twist_local, dtype=np.float32).reshape(6)
        actual_twist_local = np.asarray(actual_twist_local, dtype=np.float32).reshape(6)
        velocity_error_local = desired_twist_local - actual_twist_local

        z = np.empty(6, dtype=np.float32)
        z[:3] = (
            self.feature_force_weights * np.abs(wrench_local[:3])
            + self.feature_velocity_weights * np.abs(velocity_error_local[:3])
        )
        z[3:] = (
            self.feature_torque_weights * np.abs(wrench_local[3:])
            + self.feature_angular_velocity_weights * np.abs(velocity_error_local[3:])
        )
        return z, velocity_error_local

    def _compute_contact_active(self, wrench_local, feature_z):
        force_norm = float(np.linalg.norm(wrench_local[:3]))
        torque_norm = float(np.linalg.norm(wrench_local[3:]))
        feature_norm = float(np.linalg.norm(feature_z))
        return bool(
            force_norm > self.contact_force_norm_threshold
            or torque_norm > self.contact_torque_norm_threshold
            or (
                self.contact_feature_norm_threshold > 0.0
                and feature_norm > self.contact_feature_norm_threshold
            )
        )

    def _compute_basis_activation(self, feature_z):
        z = np.asarray(feature_z, dtype=np.float32).reshape(1, 6)
        diff = z - self.centers
        scaled = diff / self.widths
        psi = np.exp(-0.5 * np.sum(np.square(scaled), axis=1)).astype(np.float32, copy=False)
        if self.normalize_basis:
            psi_sum = float(np.sum(psi))
            if psi_sum > 1e-8:
                psi = psi / psi_sum
        return psi

    def update(self, *, base_k, base_d, wrench_local, desired_twist_local, actual_twist_local):
        base_k = np.asarray(base_k, dtype=np.float32).reshape(6)
        base_d = np.asarray(base_d, dtype=np.float32).reshape(6)
        wrench_local = np.asarray(wrench_local, dtype=np.float32).reshape(6)
        desired_twist_local = np.asarray(desired_twist_local, dtype=np.float32).reshape(6)
        actual_twist_local = np.asarray(actual_twist_local, dtype=np.float32).reshape(6)

        theta_base_full = self._assemble_theta(base_k, base_d)
        theta_base_selected = theta_base_full[self.parameter_indices]

        if not self.enabled:
            self.last_info = self._build_disabled_info()
            self.last_info["rbf_k_base"] = base_k.copy()
            self.last_info["rbf_d_base"] = base_d.copy()
            self.last_info["rbf_k_applied"] = base_k.copy()
            self.last_info["rbf_d_applied"] = base_d.copy()
            self.last_info["rbf_theta_base_selected"] = theta_base_selected.copy()
            self.last_info["rbf_theta_applied_selected"] = theta_base_selected.copy()
            return base_k.copy(), base_d.copy(), self.last_info

        feature_z, velocity_error_local = self._compute_feature_z(
            wrench_local,
            desired_twist_local,
            actual_twist_local,
        )
        contact_active = self._compute_contact_active(wrench_local, feature_z)

        psi = self._compute_basis_activation(feature_z)
        phi_selected = self.weights.T @ psi

        if contact_active:
            delta_theta_raw = self.gamma * phi_selected - self.lambda_contact * self.theta_residual_selected
        elif self.regress_to_nominal_when_inactive:
            delta_theta_raw = -self.inactive_lambda * self.theta_residual_selected
        else:
            delta_theta_raw = np.zeros(self.selected_dim, dtype=np.float32)

        delta_theta_selected = np.clip(
            delta_theta_raw,
            -self.delta_max,
            self.delta_max,
        ).astype(np.float32, copy=False)

        theta_candidate_selected = (
            theta_base_selected + self.theta_residual_selected + delta_theta_selected
        )
        theta_applied_selected = np.clip(
            theta_candidate_selected,
            self.theta_min,
            self.theta_max,
        ).astype(np.float32, copy=False)
        self.theta_residual_selected = (theta_applied_selected - theta_base_selected).astype(
            np.float32,
            copy=False,
        )

        theta_applied_full = theta_base_full.copy()
        theta_applied_full[self.parameter_indices] = theta_applied_selected
        k_applied = theta_applied_full[:6]
        d_applied = theta_applied_full[6:]

        if not self.apply_to_control:
            k_applied = base_k.copy()
            d_applied = base_d.copy()

        self.last_info = {
            "rbf_enabled": True,
            "rbf_apply_to_control": bool(self.apply_to_control),
            "rbf_contact_active": bool(contact_active),
            "rbf_parameter_names": tuple(self.parameter_names),
            "rbf_wrench_local": wrench_local.copy(),
            "rbf_desired_twist_local": desired_twist_local.copy(),
            "rbf_actual_twist_local": actual_twist_local.copy(),
            "rbf_velocity_error_local": velocity_error_local.copy(),
            "rbf_feature_z": feature_z.copy(),
            "rbf_basis_activation": psi.copy(),
            "rbf_phi_selected": phi_selected.astype(np.float32, copy=False),
            "rbf_delta_theta_selected": delta_theta_selected.copy(),
            "rbf_theta_residual_selected": self.theta_residual_selected.copy(),
            "rbf_theta_base_selected": theta_base_selected.copy(),
            "rbf_theta_applied_selected": theta_applied_selected.copy(),
            "rbf_k_base": base_k.copy(),
            "rbf_d_base": base_d.copy(),
            "rbf_k_applied": k_applied.copy(),
            "rbf_d_applied": d_applied.copy(),
        }
        return k_applied.copy(), d_applied.copy(), self.last_info


class Env(PiBotEnv):
    def __init__(self, show_mode="no_show", timestep_control=0.01, step_max=500, config={}):
        self.config = dict(config)

        self.admittance_dt = float(self.config.get("admittance_dt", timestep_control))
        self.rl_dt = float(self.config.get("rl_dt", 0.01))
        self.rl_micro_steps = int(round(self.rl_dt / self.admittance_dt))
        if self.rl_micro_steps <= 0:
            raise ValueError("rl_dt / admittance_dt 必须大于 0")
        if not np.isclose(self.rl_micro_steps * self.admittance_dt, self.rl_dt, atol=1e-9):
            raise ValueError("rl_dt / admittance_dt 必须为正整数倍")

        super().__init__(show_mode=show_mode, timestep_control=self.admittance_dt, config=config)

        admittance_config = dict(self.config.get("admittance_controller", {}))
        md_default = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)
        dd_default = np.array([300.0, 300.0, 300.0, 250.0, 250.0, 250.0], dtype=np.float32)
        kd_default = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float32)

        self.default_md = _as_float_array(
            admittance_config.get("md", md_default),
            size=6,
            min_value=1e-6,
            name="admittance_controller.md",
        )
        self.default_dd = _as_float_array(
            admittance_config.get("dd", dd_default),
            size=6,
            min_value=1e-6,
            name="admittance_controller.dd",
        )
        self.default_kd = _as_float_array(
            admittance_config.get("kd", kd_default),
            size=6,
            min_value=1e-6,
            name="admittance_controller.kd",
        )
        self.admittance_max_translational_error_m = float(
            admittance_config.get("max_translational_error_m", 0.015)
        )
        self.admittance_max_rotational_error_rad = float(
            admittance_config.get("max_rotational_error_rad", 0.15)
        )
        self.admittance_max_translational_speed_mps = float(
            admittance_config.get("max_translational_speed_mps", 0.05)
        )
        self.admittance_max_rotational_speed_radps = float(
            admittance_config.get("max_rotational_speed_radps", 0.2)
        )
        self.admittance_action_damping_scale = float(
            self.config.get("admittance_action_damping_scale", 3.5)
        )

        self.history_len = self.config.get("history_len", 5)
        self.noise_v_linear = self.config.get("noise_v_linear", 0.005)
        self.noise_v_angular = self.config.get("noise_v_angular", 0.01)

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

        self.step_max = self.config.get("step_max", step_max)

        self.xd = np.zeros(6, dtype=np.float32)
        self.dxd = np.zeros(6, dtype=np.float32)
        self.dxd_prev = np.zeros(6, dtype=np.float32)
        self.wrench_bias = np.zeros(6, dtype=np.float32)
        self.ctrl_frame_rot_world_from_local = np.eye(3, dtype=np.float32)

        self.last_action_dxd = np.zeros(6, dtype=np.float32)
        self.last_action_k = self.default_kd.copy()

        self.prev_pos_err = 0.0
        self.prev_pos_err_vec = np.zeros(3, dtype=np.float32)
        self.prev_ori_err = 0.0
        self.prev_err_z = 0.0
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

        action_min = np.asarray(
            self.config.get("action_min", [-0.01] * 6 + [50.0] * 6),
            dtype=np.float32,
        )
        action_max = np.asarray(
            self.config.get("action_max", [0.01] * 6 + [200.0] * 6),
            dtype=np.float32,
        )
        self.action_range = (action_min, action_max)

        self.scale_pos = float(self.config.get("scale_pos", 10.0))
        self.scale_ori = float(self.config.get("scale_ori", 10.0))
        self.scale_vel = _as_float_array(
            self.config.get("scale_vel", [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
            size=6,
            name="scale_vel",
        )
        self.scale_wrench = _as_float_array(
            self.config.get("scale_wrench", [1 / 30.0, 1 / 30.0, 1 / 30.0, 1 / 10.0, 1 / 10.0, 1 / 10.0]),
            size=6,
            name="scale_wrench",
        )

        self.penalty_reward = -300.0
        ref_step_budget = 0.01 * 0.05
        curr_step_budget = max(self.rl_dt * float(np.max(action_max[:3])), 1e-6)
        self.reward_progress_scale = float(np.clip(ref_step_budget / curr_step_budget, 1.0, 8.0))

        self.r_step = -0.05
        self.reward_xy_coef = 80.0 * self.reward_progress_scale
        self.reward_ori_far_coef = 20.0 * self.reward_progress_scale
        self.reward_ori_near_bonus = 40.0 * self.reward_progress_scale
        self.reward_z_approach_coef = 40.0 * self.reward_progress_scale
        self.reward_depth_insert_coef = 200.0 * self.reward_progress_scale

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
        self.controller_num_joints = self.controller.integral.shape[0]
        default_controller_kp = np.asarray(self.controller.default_kp, dtype=np.float32)
        default_controller_damping = np.asarray(self.controller.default_damping_ratio, dtype=np.float32)
        gain_mode_default = "randomize" if self.config.get("controller_gain_rand_enabled", False) else "default"
        self.controller_gain_mode = str(self.config.get("controller_gain_mode", gain_mode_default)).lower()
        if self.controller_gain_mode not in {"default", "randomize", "fixed"}:
            raise ValueError("controller_gain_mode must be one of: 'default', 'randomize', 'fixed'")
        self.controller_gain_integral_scale = float(
            np.clip(self.config.get("controller_gain_integral_scale", 0.0), 0.0, 1.0)
        )
        self.controller_kp_range = self._parse_controller_randomization_range(
            "controller_kp_range", default_controller_kp
        )
        self.controller_damping_ratio_range = self._parse_controller_randomization_range(
            "controller_damping_ratio_range", default_controller_damping
        )
        self.controller_kp_fixed = self._parse_controller_gain_vector(
            "controller_kp_fixed", default_controller_kp
        )
        self.controller_damping_ratio_fixed = self._parse_controller_gain_vector(
            "controller_damping_ratio_fixed", default_controller_damping
        )

        self.rbf_admittance_compensator = RBFAdmittanceCompensator(
            self.config.get("rbf_admittance_compensation", {}),
            default_kd=self.default_kd,
            default_dd=self.default_dd,
            md_diag=np.diag(self.eef_dn_controller.Md),
            damping_scale=self.admittance_action_damping_scale,
        )

    def _parse_controller_randomization_range(self, key, default):
        value = self.config.get(key, default)
        arr = np.asarray(value, dtype=np.float32)

        if arr.ndim == 0:
            arr = np.full(self.controller_num_joints, float(arr), dtype=np.float32)
            return np.stack([arr, arr], axis=-1)

        if arr.ndim == 1:
            if arr.shape[0] == 2:
                return np.tile(arr.reshape(1, 2), (self.controller_num_joints, 1)).astype(np.float32, copy=True)
            if arr.shape[0] == self.controller_num_joints:
                return np.stack([arr, arr], axis=-1).astype(np.float32, copy=True)

        if arr.ndim == 2 and arr.shape == (self.controller_num_joints, 2):
            lower = np.minimum(arr[:, 0], arr[:, 1])
            upper = np.maximum(arr[:, 0], arr[:, 1])
            return np.stack([lower, upper], axis=-1).astype(np.float32, copy=True)

        raise ValueError(
            f"{key} must be a scalar, shape [2], shape [{self.controller_num_joints}], "
            f"or shape [{self.controller_num_joints}, 2]"
        )

    def _parse_controller_gain_vector(self, key, default):
        value = self.config.get(key, default)
        arr = np.asarray(value, dtype=np.float32)

        if arr.ndim == 0:
            return np.full(self.controller_num_joints, float(arr), dtype=np.float32)

        arr = arr.reshape(-1).astype(np.float32, copy=False)
        if arr.shape[0] == self.controller_num_joints:
            return arr.copy()

        raise ValueError(f"{key} must be a scalar or shape [{self.controller_num_joints}]")

    def _sample_controller_randomization_range(self, range_array):
        lower = range_array[:, 0]
        upper = range_array[:, 1]
        return lower + np.random.rand(self.controller_num_joints).astype(np.float32) * (upper - lower)

    def _reset_controller_gain_mode(self):
        if self.controller_gain_mode == "default":
            target_kp = self.controller.default_kp
            target_damping_ratio = self.controller.default_damping_ratio
        elif self.controller_gain_mode == "fixed":
            target_kp = self.controller_kp_fixed
            target_damping_ratio = self.controller_damping_ratio_fixed
        else:
            target_kp = np.clip(
                self._sample_controller_randomization_range(self.controller_kp_range),
                a_min=1e-3,
                a_max=None,
            )
            target_damping_ratio = np.clip(
                self._sample_controller_randomization_range(self.controller_damping_ratio_range),
                a_min=1e-4,
                a_max=None,
            )

        self.controller.set_pd_gains(kp=target_kp, damping_ratio=target_damping_ratio)

        if self.controller_gain_mode != "default":
            self.controller.integral[:] = self.controller.integral * self.controller_gain_integral_scale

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

        self._reset_controller_gain_mode()
        self.rbf_admittance_compensator.reset()

        self.ctrl_frame_rot_world_from_local = self._get_current_ctrl_rot_world_from_local()
        current_pose = self.xpose_left[0]
        new_xd = self._pose_world_to_local(current_pose, self.ctrl_frame_rot_world_from_local)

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
        self.eef_dn_controller.set_gains(dd=self.default_dd, kd=self.default_kd)
        self.last_action_dxd.fill(0.0)
        self.last_action_k = self.default_kd.copy()

        self.obs_pos_noise = np.random.uniform(-self.obs_noise_range, self.obs_noise_range, size=3).astype(np.float32)
        self.obs_ori_noise = np.random.uniform(-self.obs_ori_noise_range, self.obs_ori_noise_range, size=3).astype(np.float32)
        self.ctrl_f_ext_filtered = self._get_eef_real_wrench_local(self.ctrl_frame_rot_world_from_local)
        self.delay_steps = np.random.randint(0, self.max_delay_steps + 1)
        self.action_history.fill(0.0)

        if self.noise_v_angular > 0.0 or self.noise_v_linear > 0.0:
            noise_linear = np.random.uniform(-self.noise_v_linear, self.noise_v_linear, size=3)
            noise_angular = np.random.uniform(-self.noise_v_angular, self.noise_v_angular, size=3)
            noise_dxd = np.concatenate([noise_linear, noise_angular]).astype(np.float32)
            noise_dxd_world = self._rotate_spatial_to_world(self.ctrl_frame_rot_world_from_local, noise_dxd)

            jac = self.left_site_jac
            jac_t = jac.T
            lambda_sq = 1e-4
            A = jac_t @ jac + lambda_sq * np.eye(6, dtype=np.float32)
            B = jac_t @ noise_dxd_world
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
            self.set_wrench_bias(10)

        g_pose = self.grasp_pose
        i_pose = self.insert_pose
        insert_world_pose = self.insert_world_pose
        rot_align = quat2mat(insert_world_pose[3:7])
        pos_err_vec_world = (g_pose[0:3] - i_pose[0:3]).astype(np.float32, copy=False)
        self.prev_pos_err_vec = self._rotate_vec_to_local(rot_align, pos_err_vec_world)
        self.prev_pos_err = float(np.linalg.norm(self.prev_pos_err_vec))

        rot_g = quat2mat(g_pose[3:7])
        rot_i = quat2mat(i_pose[3:7])
        rot_err = rot_i.T @ rot_g
        ori_err_vec_insert = quat2axisangle(mat2quat(rot_err))
        ori_err_vec_world = self._rotate_vec_to_world(rot_i, ori_err_vec_insert)
        ori_err_vec = self._rotate_vec_to_local(rot_align, ori_err_vec_world)
        self.prev_ori_err = float(np.linalg.norm(ori_err_vec))
        self.prev_err_z = float(np.abs(self.prev_pos_err_vec[2]))

        initial_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(initial_frame.copy())
        self.touch_fail_history.clear()

        self.i_step = 0

    def set_wrench_bias(self, times=10):
        times = int(times)
        self.wrench_bias.fill(0.0)
        target_joints = self.arm_qpos.copy()
        for _ in range(times):
            self.ctrl_touch(target_joints, self.de, self.fd_grp)
            self.physics_step()
            self.wrench_bias += self.xwrench_eef_left.copy()

        self.wrench_bias /= times

    def _clip_velocity_action(self, velocity_cmd):
        velocity_cmd = np.asarray(velocity_cmd, dtype=np.float32).reshape(6)
        return np.clip(
            velocity_cmd,
            self.action_range[0][:6],
            self.action_range[1][:6],
        )

    def _clip_k_action(self, k_target):
        k_target = np.asarray(k_target, dtype=np.float32).reshape(6)
        return np.clip(
            k_target,
            self.action_range[0][6:12],
            self.action_range[1][6:12],
        )

    def _compute_dd_from_k(self, k_vector):
        k_vector = np.maximum(np.asarray(k_vector, dtype=np.float32).reshape(6), 1e-3)
        md_diag = np.diag(self.eef_dn_controller.Md).astype(np.float32, copy=False)
        return self.admittance_action_damping_scale * np.sqrt(md_diag * k_vector)

    def step(self, action, if_change_k=True):
        action = np.asarray(action, dtype=np.float32)
        self._sync_controller_frame_to_current_local()
        ctrl_rot_world_from_local = self.ctrl_frame_rot_world_from_local.copy()

        if np.isnan(action).any() or np.isinf(action).any():
            print("\n🚨 [环境级保护触发] 接收到非法的 NaN 或 Inf 动作！强行截断当前回合。")
            next_obs = self.get_observation()
            reward = float(self.penalty_reward)
            done = True
            info = {
                "is_success": False,
                "ik_fail": False,
                "drop_fail": False,
                "runaway_fail": False,
                "invalid_action_fail": True,
                "time_limit": False,
                "pos_err": 99.0,
                "dist_xy": 99.0,
                "ori_err": 99.0,
                "force_norm": 0.0,
                "penalty_scale": 1.0,
                "r_z_approach": 0.0,
                "r_components": (0.0, 0.0, 0.0, 0.0, 0.0),
                "k": self.last_action_k.copy(),
                "k_target": self.last_action_k.copy(),
                "k_applied_final": self.last_action_k.copy(),
                "k_applied_min": self.last_action_k.copy(),
                "k_applied_max": self.last_action_k.copy(),
            }
            info.update(self.rbf_admittance_compensator.last_info)
            return next_obs, reward, done, info

        if action.ndim > 1:
            action = action.reshape(-1)
        else:
            action = action.copy()

        action[:6] = self._clip_velocity_action(action[:6])
        if action.size >= 12:
            action[6:12] = self._clip_k_action(action[6:12])

        if self.max_delay_steps > 0:
            self.action_history[1:] = self.action_history[:-1].copy()
        self.action_history[0] = action

        delayed_action = self.action_history[self.delay_steps]
        dxd_target = self._clip_velocity_action(delayed_action[0:6])
        k_target = self._clip_k_action(delayed_action[6:12])

        dxd_step = (dxd_target - self.last_action_dxd) / self.rl_micro_steps
        k_step = (k_target - self.last_action_k) / self.rl_micro_steps

        accumulated_ik_fail = False
        accumulated_drop_fail = False
        applied_k_min = np.full(6, np.inf, dtype=np.float32)
        applied_k_max = np.full(6, -np.inf, dtype=np.float32)
        applied_k_final = self.last_action_k.copy()
        applied_d_final = self._compute_dd_from_k(applied_k_final)
        last_rbf_info = self.rbf_admittance_compensator.last_info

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

            current_noisy_wrench_local = self._get_eef_real_wrench_local(ctrl_rot_world_from_local)
            self.ctrl_f_ext_filtered = (
                self.ctrl_alpha * current_noisy_wrench_local
                + (1.0 - self.ctrl_alpha) * self.ctrl_f_ext_filtered
            )

            base_k = np.maximum(interp_k, 1e-3) if if_change_k else self.default_kd.copy()
            base_d = self._compute_dd_from_k(base_k) if if_change_k else self.default_dd.copy()
            actual_twist_local = np.asarray(self.eef_dn_controller.x_c_dot, dtype=np.float32).reshape(6)
            applied_k, applied_d, last_rbf_info = self.rbf_admittance_compensator.update(
                base_k=base_k,
                base_d=base_d,
                wrench_local=self.ctrl_f_ext_filtered,
                desired_twist_local=interp_dxd,
                actual_twist_local=actual_twist_local,
            )

            applied_k_safe = np.maximum(applied_k, 1e-3)
            applied_d_safe = np.maximum(applied_d, 1e-3)
            applied_k_min = np.minimum(applied_k_min, applied_k_safe)
            applied_k_max = np.maximum(applied_k_max, applied_k_safe)
            applied_k_final = applied_k_safe.copy()
            applied_d_final = applied_d_safe.copy()

            if if_change_k:
                self.eef_dn_controller.set_gains(dd=applied_d_safe, kd=applied_k_safe)
            else:
                self.eef_dn_controller.set_gains(dd=self.default_dd, kd=self.default_kd)

            xc, self.xd = self.eef_dn_controller.forward(
                x_d=self.xd,
                F_ext=self.ctrl_f_ext_filtered,
                x_d_dot=interp_dxd,
                x_d_ddot=ddxd,
            )

            pose_d = self._pose_local_to_world(xc, ctrl_rot_world_from_local)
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
            self.touch_fail_history.append(np.mean(self.left_touch_force) < self.touch_threshold)
            accumulated_drop_fail = accumulated_drop_fail or (
                len(self.touch_fail_history) == self.drop_fail_window and all(self.touch_fail_history)
            )

        self._sync_controller_frame_to_current_local()
        dxd_target = self._reexpress_spatial(
            dxd_target,
            ctrl_rot_world_from_local,
            self.ctrl_frame_rot_world_from_local,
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
        runaway_fail = current_pos_err > 0.4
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
        info["d_applied_final"] = applied_d_final.copy()
        info.update(last_rbf_info)

        self.i_step += 1
        time_limit = (not (is_success or fail)) and (self.i_step >= self.step_max - 1)
        done = is_success or fail or time_limit
        info["time_limit"] = time_limit

        return next_obs, reward, done, info

    @staticmethod
    def _rotate_vec_to_local(rot_world_from_local, vec_world):
        vec_world = np.asarray(vec_world, dtype=np.float32).reshape(3)
        return (rot_world_from_local.T @ vec_world.reshape(3, 1)).reshape(3)

    @staticmethod
    def _rotate_vec_to_world(rot_world_from_local, vec_local):
        vec_local = np.asarray(vec_local, dtype=np.float32).reshape(3)
        return (rot_world_from_local @ vec_local.reshape(3, 1)).reshape(3)

    def _rotate_spatial_to_local(self, rot_world_from_local, spatial_world):
        spatial_world = np.asarray(spatial_world, dtype=np.float32).reshape(6)
        return np.concatenate(
            [
                self._rotate_vec_to_local(rot_world_from_local, spatial_world[0:3]),
                self._rotate_vec_to_local(rot_world_from_local, spatial_world[3:6]),
            ]
        ).astype(np.float32, copy=False)

    def _rotate_spatial_to_world(self, rot_world_from_local, spatial_local):
        spatial_local = np.asarray(spatial_local, dtype=np.float32).reshape(6)
        return np.concatenate(
            [
                self._rotate_vec_to_world(rot_world_from_local, spatial_local[0:3]),
                self._rotate_vec_to_world(rot_world_from_local, spatial_local[3:6]),
            ]
        ).astype(np.float32, copy=False)

    def _pose_world_to_local(self, pose_world, rot_world_from_local):
        pose_world = np.asarray(pose_world, dtype=np.float32).reshape(7)
        pos_local = self._rotate_vec_to_local(rot_world_from_local, pose_world[0:3])
        rotvec_world = quat2axisangle(pose_world[3:7]).astype(np.float32, copy=False)
        rotvec_local = self._rotate_vec_to_local(rot_world_from_local, rotvec_world)
        return np.concatenate([pos_local, rotvec_local]).astype(np.float32, copy=False)

    def _pose_local_to_world(self, pose_local, rot_world_from_local):
        pose_local = np.asarray(pose_local, dtype=np.float32).reshape(6)
        pos_world = self._rotate_vec_to_world(rot_world_from_local, pose_local[0:3])
        rotvec_world = self._rotate_vec_to_world(rot_world_from_local, pose_local[3:6])
        quat_world = axisangle2quat(rotvec_world)
        return np.concatenate([pos_world, quat_world]).astype(np.float32, copy=False)

    def _reexpress_spatial(self, spatial_old_local, old_rot_world_from_local, new_rot_world_from_local):
        spatial_world = self._rotate_spatial_to_world(old_rot_world_from_local, spatial_old_local)
        return self._rotate_spatial_to_local(new_rot_world_from_local, spatial_world)

    def _reexpress_pose(self, pose_old_local, old_rot_world_from_local, new_rot_world_from_local):
        pose_world = self._pose_local_to_world(pose_old_local, old_rot_world_from_local)
        return self._pose_world_to_local(pose_world, new_rot_world_from_local)

    def _get_current_ctrl_rot_world_from_local(self):
        return quat2mat(self.eef_real_pose[3:7]).astype(np.float32, copy=False)

    def _sync_controller_frame_to_current_local(self):
        new_rot_world_from_local = self._get_current_ctrl_rot_world_from_local()
        old_rot_world_from_local = self.ctrl_frame_rot_world_from_local

        self.xd = self._reexpress_pose(self.xd, old_rot_world_from_local, new_rot_world_from_local)
        self.dxd = self._reexpress_spatial(self.dxd, old_rot_world_from_local, new_rot_world_from_local)
        self.dxd_prev = self._reexpress_spatial(self.dxd_prev, old_rot_world_from_local, new_rot_world_from_local)
        self.last_action_dxd = self._reexpress_spatial(
            self.last_action_dxd,
            old_rot_world_from_local,
            new_rot_world_from_local,
        )
        self.ctrl_f_ext_filtered = self._reexpress_spatial(
            self.ctrl_f_ext_filtered,
            old_rot_world_from_local,
            new_rot_world_from_local,
        )
        self.eef_dn_controller.x_c = self._reexpress_pose(
            self.eef_dn_controller.x_c,
            old_rot_world_from_local,
            new_rot_world_from_local,
        )
        self.eef_dn_controller.x_c_dot = self._reexpress_spatial(
            self.eef_dn_controller.x_c_dot,
            old_rot_world_from_local,
            new_rot_world_from_local,
        )

        if self.max_delay_steps > 0:
            for idx in range(self.action_history.shape[0]):
                self.action_history[idx, 0:6] = self._reexpress_spatial(
                    self.action_history[idx, 0:6],
                    old_rot_world_from_local,
                    new_rot_world_from_local,
                )

        self.ctrl_frame_rot_world_from_local = new_rot_world_from_local.copy()

    def _get_eef_real_wrench_local(self, eef_real_rot_world_from_local):
        wrench_world = np.asarray(self.xwrench_clean, dtype=np.float32).reshape(6)
        return self._rotate_spatial_to_local(eef_real_rot_world_from_local, wrench_world)

    def _get_single_frame(self):
        g_pose = self.xpose_left[0]
        i_pose = self.insert_pose
        eef_real_rot_world_from_local = self._get_current_ctrl_rot_world_from_local()

        true_pos_err_world = g_pose[0:3] - i_pose[0:3]
        true_pos_err = self._rotate_vec_to_local(eef_real_rot_world_from_local, true_pos_err_world)
        obs_pos_err = true_pos_err + self.obs_pos_noise
        obs_pos_err += np.random.uniform(-self.camera_jitter_pos, self.camera_jitter_pos, size=3)

        rot_g = quat2mat(g_pose[3:7])
        rot_i = quat2mat(i_pose[3:7])
        rot_err = rot_i.T @ rot_g
        true_euler_err, _ = mat2eul(rot_err)
        true_euler_err = self._rotate_vec_to_local(eef_real_rot_world_from_local, true_euler_err)
        obs_euler_err = true_euler_err + self.obs_ori_noise
        obs_euler_err += np.random.uniform(-self.camera_jitter_ori, self.camera_jitter_ori, size=3)

        current_vel = np.asarray(self.eef_dn_controller.x_c_dot, dtype=np.float32).reshape(6)
        f_ext_local = self._get_eef_real_wrench_local(eef_real_rot_world_from_local)

        obs_pos_err_scaled = obs_pos_err * self.scale_pos
        obs_euler_err_scaled = obs_euler_err * self.scale_ori
        current_vel_scaled = current_vel * self.scale_vel
        f_ext_scaled = f_ext_local * self.scale_wrench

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
        insert_world_pose = self.insert_world_pose

        pos_err_vec_world = g_pose[0:3] - i_pose[0:3]
        rot_align = quat2mat(insert_world_pose[3:7])
        pos_err_vec = self._rotate_vec_to_local(rot_align, pos_err_vec_world)
        pos_err = float(np.linalg.norm(pos_err_vec))
        curr_dist_xy = float(np.linalg.norm(pos_err_vec[:2]))
        prev_dist_xy = float(np.linalg.norm(self.prev_pos_err_vec[:2]))

        rot_g = quat2mat(g_pose[3:7])
        rot_i = quat2mat(i_pose[3:7])
        rot_err = rot_i.T @ rot_g
        ori_err_vec_insert = quat2axisangle(mat2quat(rot_err))
        ori_err_vec_world = self._rotate_vec_to_world(rot_i, ori_err_vec_insert)
        ori_err_vec = self._rotate_vec_to_local(rot_align, ori_err_vec_world)
        ori_err = float(np.linalg.norm(ori_err_vec))

        err_x = float(np.abs(pos_err_vec[0]))
        err_y = float(np.abs(pos_err_vec[1]))
        err_z = float(np.abs(pos_err_vec[2]))

        force_norm = float(np.abs(self.vise_touch))
        force_eef_norm = float(np.linalg.norm(self.xwrench_clean))

        r_xy_progress = self.reward_xy_coef * (prev_dist_xy - curr_dist_xy)
        dynamic_force_threshold = 15.0 + 30.0 * np.clip(1.0 - (curr_dist_xy / 0.05), 0.0, 1.0)

        is_near_hole = float(curr_dist_xy < 0.02)
        dynamic_ori_coef = self.reward_ori_far_coef + self.reward_ori_near_bonus * is_near_hole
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

        is_in_chamfer = (err_x < 0.015) and (err_y < 0.015)
        r_z_approach = self.reward_z_approach_coef * (self.prev_err_z - err_z) * float(not is_in_chamfer)
        r_depth_insert = self.reward_depth_insert_coef * (self.prev_err_z - err_z) * float(is_in_chamfer)
        r_depth_progress = r_z_approach + r_depth_insert

        current_vel_norm = float(np.linalg.norm(self.eef_dn_controller.x_c_dot[0:3]))
        is_stuck = (err_z > 0.04) and (current_vel_norm < 0.005)
        r_stuck_penalty = -0.0 if is_stuck else 0.0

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
            "reward_progress_scale": self.reward_progress_scale,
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
