import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"

torch.set_float32_matmul_precision("high")

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu",
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path

from developsuit.envs.pibot_fc.env_fc_tcnhf2 import Env as BaseEnv
from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.PPO.Policy import PPO

import torch._dynamo

torch._dynamo.disable()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

load_file_test = RESULT_ROOT / "warp_train_fc" / "131"
load_name = "_best"
env_load_path = (
    RESULT_ROOT
    / "demo_grasp_stock_left_warp"
    / "state_pre_put_warp_FC_wrench_bias_wide_1e5.pt"
)

show_mode = "show"
deterministic_test = True
test_episodes = 20
done_sleep = True
done_stop = False


config = {
    # Keep the main policy setup aligned with Train_fc_tcnhf2.py.
    "history_len": 8,
    "kin_obs_dim": None,
    "force_obs_dim": None,
    "single_obs_dim": None,
    "action_dim": None,
    "action_min": np.array([-0.03] * 6 + [50.0] * 6, dtype=np.float32),
    "action_max": np.array([0.03] * 6 + [200.0] * 6, dtype=np.float32),
    "hidden_dim": 256,
    "num_steps": 1000,
    "step_max": 1500,
    "ppo_epoch": 5,
    "mini_batch_size": 32768,
    "actor_lr": 3e-5,
    "critic_lr": 1e-4,
    "gamma": 0.96,
    "gae_lambda": 0.95,
    "min_lr": 6e-6,
    "entropy_coef": 3e-3,
    "target_kl": 0.05,
    "max_episodes": 300,
    "env_load_path": env_load_path,
    "sensor_alpha": 0.11,
    "ctrl_alpha": 0.12,
    "admittance_dt": 0.01,
    "rl_dt": 0.01,
    "if_vise_open_rdm": False,
    "vise_open_dis": 0.0055,
    "if_vise_base_rdm": False,
    "vise_base_pos_range": np.array(
        [[-0.01, 0.01], [-0.01, 0.01], [-5 / 180 * np.pi, 5 / 180 * np.pi]]
    ),
    "noise_v_linear": 0.0,
    "noise_v_angular": 0.0,

    "obs_noise_range": 0.003,
    "camera_jitter_pos": 5e-5,
    "obs_ori_noise_range": 0.02,
    "camera_jitter_ori": 5e-4,
    
    "wrench_noise_std": np.array([0.5, 0.5, 0.5, 0.2, 0.2, 0.2]),
    "wrench_drift_range": np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
    "max_delay_steps": 1,
    "controller_gain_mode": "default",
    "controller_gain_rand_enabled": False,
    "controller_kp_range": [5000.0, 6000.0],
    "controller_damping_ratio_range": [0.32, 0.4],
    "controller_gain_integral_scale": 0.0,
    "controller_kp_fixed": 5000.0,
    "controller_damping_ratio_fixed": 0.4,
    # Paper-style online optimization settings.
    "online_admittance_optimization": {
        "enabled": True,
        # "enabled": False,
        "optimize_every_steps": 10,
        "force_window_steps": 20,
        "horizon_steps": 20,
        "objective_w": 0.4,
        "maxiter": 35,
        "m_min": [1.0] * 6,
        "m_max": [10.0] * 6,
        "k_min": [50.0] * 6,
        "k_max": [220.0] * 6,
        "d_min": [60.0] * 6,
        "d_max": [600.0] * 6,
        "delta_m_max": [3.0] * 6,
        "delta_k_max": [80.0] * 6,
        "delta_d_max": [180.0] * 6,
        "residual_l2": 1e-5,
        "rate_l2": 1e-4,
        "force_min_samples": 5,
    },
}


class OnlineAdmittanceResidualOptimizer:
    """Implements the paper's Eq. (4) as a small receding-horizon demo.

    We optimize residual M/K/D around the RL policy output, replaying the
    latest F/T measurements and minimizing
    sum_t t * (w |e_t| + (1-w) |edot_t|).
    """

    def __init__(self, cfg, *, md_diag, dt):
        self.cfg = dict(cfg)
        self.enabled = bool(self.cfg.get("enabled", True))
        self.optimize_every_steps = max(1, int(self.cfg.get("optimize_every_steps", 5)))
        self.force_window_steps = max(1, int(self.cfg.get("force_window_steps", 20)))
        self.horizon_steps = max(1, int(self.cfg.get("horizon_steps", self.force_window_steps)))
        self.objective_w = float(np.clip(self.cfg.get("objective_w", 0.4), 0.0, 1.0))
        self.maxiter = max(1, int(self.cfg.get("maxiter", 35)))
        self.force_min_samples = max(1, int(self.cfg.get("force_min_samples", 5)))
        self.residual_l2 = float(self.cfg.get("residual_l2", 1e-5))
        self.rate_l2 = float(self.cfg.get("rate_l2", 1e-4))

        self.md_nominal = np.asarray(md_diag, dtype=np.float32).reshape(6)
        self.dt = float(dt)

        self.m_min = self._as_vec("m_min", [1.0] * 6)
        self.m_max = self._as_vec("m_max", [10.0] * 6)
        self.k_min = self._as_vec("k_min", [50.0] * 6)
        self.k_max = self._as_vec("k_max", [220.0] * 6)
        self.d_min = self._as_vec("d_min", [60.0] * 6)
        self.d_max = self._as_vec("d_max", [600.0] * 6)
        self.delta_m_max = self._as_vec("delta_m_max", [3.0] * 6)
        self.delta_k_max = self._as_vec("delta_k_max", [80.0] * 6)
        self.delta_d_max = self._as_vec("delta_d_max", [180.0] * 6)

        self.force_buffer = deque(maxlen=self.force_window_steps)
        self.prev_residual = np.zeros(18, dtype=np.float32)
        self.current_residual = np.zeros(18, dtype=np.float32)
        self.last_info = self._empty_info()

    def _as_vec(self, key, default):
        value = self.cfg.get(key, default)
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 0:
            return np.full(6, float(arr), dtype=np.float32)
        arr = arr.reshape(-1).astype(np.float32, copy=False)
        if arr.size != 6:
            raise ValueError(f"{key} must be scalar or length 6, got {arr.size}")
        return arr.copy()

    def _empty_info(self):
        return {
            "online_opt_enabled": bool(self.enabled),
            "online_opt_ran": False,
            "online_opt_success": False,
            "online_opt_cost": np.nan,
            "online_opt_iters": 0,
            "online_opt_force_samples": 0,
            "online_opt_delta_m": np.zeros(6, dtype=np.float32),
            "online_opt_delta_k": np.zeros(6, dtype=np.float32),
            "online_opt_delta_d": np.zeros(6, dtype=np.float32),
            "online_opt_m": self.md_nominal.copy(),
            "online_opt_k": np.zeros(6, dtype=np.float32),
            "online_opt_d": np.zeros(6, dtype=np.float32),
        }

    def reset(self):
        self.force_buffer.clear()
        self.prev_residual.fill(0.0)
        self.current_residual.fill(0.0)
        self.last_info = self._empty_info()

    def record_force(self, force_local):
        force = np.asarray(force_local, dtype=np.float32).reshape(6)
        self.force_buffer.append(force.copy())

    def critical_damping(self, k):
        k = np.maximum(np.asarray(k, dtype=np.float32).reshape(6), 1e-3)
        return 3.5 * np.sqrt(self.md_nominal * k)

    def maybe_optimize(self, *, step_idx, base_k, e, edot):
        base_m = self.md_nominal
        base_k = np.asarray(base_k, dtype=np.float32).reshape(6)
        base_d = self.critical_damping(base_k)

        if (
            not self.enabled
            or len(self.force_buffer) < self.force_min_samples
            or (step_idx % self.optimize_every_steps) != 0
        ):
            return self._compose_theta(base_m, base_k, base_d, ran=False)

        force_window = np.asarray(self.force_buffer, dtype=np.float32)
        if force_window.shape[0] < self.horizon_steps:
            pad = np.repeat(force_window[:1], self.horizon_steps - force_window.shape[0], axis=0)
            force_replay = np.concatenate([pad, force_window], axis=0)
        else:
            force_replay = force_window[-self.horizon_steps :]

        residual_lower = np.concatenate(
            [
                np.maximum(self.m_min - base_m, -self.delta_m_max),
                np.maximum(self.k_min - base_k, -self.delta_k_max),
                np.maximum(self.d_min - base_d, -self.delta_d_max),
            ]
        )
        residual_upper = np.concatenate(
            [
                np.minimum(self.m_max - base_m, self.delta_m_max),
                np.minimum(self.k_max - base_k, self.delta_k_max),
                np.minimum(self.d_max - base_d, self.delta_d_max),
            ]
        )
        x0 = np.clip(self.current_residual, residual_lower, residual_upper).astype(np.float64)
        bounds = list(zip(residual_lower.astype(np.float64), residual_upper.astype(np.float64)))

        def objective(residual):
            residual = np.asarray(residual, dtype=np.float64)
            m = np.clip(base_m.astype(np.float64) + residual[:6], self.m_min, self.m_max)
            k = np.clip(base_k.astype(np.float64) + residual[6:12], self.k_min, self.k_max)
            d = np.clip(base_d.astype(np.float64) + residual[12:], self.d_min, self.d_max)
            m_inv = 1.0 / np.maximum(m, 1e-6)
            e_sim = np.asarray(e, dtype=np.float64).reshape(6).copy()
            edot_sim = np.asarray(edot, dtype=np.float64).reshape(6).copy()

            cost = 0.0
            for idx, f_ext in enumerate(force_replay.astype(np.float64), start=1):
                eddot = m_inv * (f_ext - d * edot_sim - k * e_sim)
                edot_sim = edot_sim + eddot * self.dt
                e_sim = e_sim + edot_sim * self.dt
                t = idx * self.dt
                cost += t * (
                    self.objective_w * np.sum(np.abs(e_sim))
                    + (1.0 - self.objective_w) * np.sum(np.abs(edot_sim))
                )

            cost += self.residual_l2 * float(np.dot(residual, residual))
            rate = residual - self.prev_residual.astype(np.float64)
            cost += self.rate_l2 * float(np.dot(rate, rate))
            return float(cost)

        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.maxiter, "ftol": 1e-6},
        )

        if result.success or np.isfinite(result.fun):
            self.prev_residual = self.current_residual.copy()
            self.current_residual = np.asarray(result.x, dtype=np.float32)

        return self._compose_theta(
            base_m,
            base_k,
            base_d,
            ran=True,
            success=bool(result.success),
            cost=float(result.fun) if np.isfinite(result.fun) else np.nan,
            nit=int(getattr(result, "nit", 0)),
        )

    def _compose_theta(self, base_m, base_k, base_d, *, ran, success=False, cost=np.nan, nit=0):
        m = np.clip(base_m + self.current_residual[:6], self.m_min, self.m_max).astype(np.float32)
        k = np.clip(base_k + self.current_residual[6:12], self.k_min, self.k_max).astype(np.float32)
        d = np.clip(base_d + self.current_residual[12:], self.d_min, self.d_max).astype(np.float32)
        self.last_info = {
            "online_opt_enabled": bool(self.enabled),
            "online_opt_ran": bool(ran),
            "online_opt_success": bool(success),
            "online_opt_cost": float(cost),
            "online_opt_iters": int(nit),
            "online_opt_force_samples": int(len(self.force_buffer)),
            "online_opt_delta_m": (m - base_m).astype(np.float32),
            "online_opt_delta_k": (k - base_k).astype(np.float32),
            "online_opt_delta_d": (d - base_d).astype(np.float32),
            "online_opt_m": m.copy(),
            "online_opt_k": k.copy(),
            "online_opt_d": d.copy(),
        }
        return m, k, d, self.last_info


class OnlineOptEnv(BaseEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        online_cfg = self.config.get("online_admittance_optimization", {})
        self.online_optimizer = OnlineAdmittanceResidualOptimizer(
            online_cfg,
            md_diag=np.diag(self.eef_dn_controller.Md),
            dt=self.admittance_dt,
        )
        self.online_nominal_m_diag = np.diag(self.eef_dn_controller.Md).astype(np.float32, copy=True)
        self.online_m_override = None
        self.online_d_override = None

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        if hasattr(self, "online_optimizer"):
            self.online_optimizer.reset()
        if hasattr(self, "online_nominal_m_diag"):
            self.eef_dn_controller.Md = np.diag(self.online_nominal_m_diag)
            self.eef_dn_controller.Md_inv = np.diag(1.0 / np.maximum(self.online_nominal_m_diag, 1e-6))
        self.online_m_override = None
        self.online_d_override = None
        return result

    def set_online_admittance_override(self, *, m_diag=None, d_diag=None):
        self.online_m_override = None if m_diag is None else np.asarray(m_diag, dtype=np.float32).reshape(6)
        self.online_d_override = None if d_diag is None else np.asarray(d_diag, dtype=np.float32).reshape(6)

    def step(self, action, if_change_k=True):
        action = np.asarray(action, dtype=np.float32)
        self._sync_controller_frame_to_current_local()
        ctrl_rot_world_from_local = self.ctrl_frame_rot_world_from_local.copy()

        if np.isnan(action).any() or np.isinf(action).any():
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
            info.update(self.online_optimizer.last_info)
            return next_obs, reward, done, info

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
        applied_k_min = np.full(6, np.inf, dtype=np.float32)
        applied_k_max = np.full(6, -np.inf, dtype=np.float32)
        applied_k_final = self.last_action_k.copy()
        applied_d_final = self.online_optimizer.critical_damping(applied_k_final)

        for i in range(self.rl_micro_steps):
            interp_dxd = self.last_action_dxd + dxd_step * (i + 1)
            interp_k = self.last_action_k + k_step * (i + 1)

            prev_xd = self.xd.copy()
            prev_dxd_prev = self.dxd_prev.copy()
            prev_xc = self.eef_dn_controller.x_c.copy()
            prev_xc_dot = self.eef_dn_controller.x_c_dot.copy()
            prev_md = self.eef_dn_controller.Md.copy()
            prev_md_inv = self.eef_dn_controller.Md_inv.copy()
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

            k_safe = np.maximum(interp_k, 1e-3)
            if self.online_d_override is None:
                d_diag = self.online_optimizer.critical_damping(k_safe)
            else:
                d_diag = np.maximum(self.online_d_override, 1e-3)
            if self.online_m_override is None:
                m_diag = self.online_nominal_m_diag
            else:
                m_diag = np.maximum(self.online_m_override, 1e-6)

            applied_k_min = np.minimum(applied_k_min, k_safe)
            applied_k_max = np.maximum(applied_k_max, k_safe)
            applied_k_final = k_safe.copy()
            applied_d_final = d_diag.copy()

            if if_change_k:
                self.eef_dn_controller.Md = np.diag(m_diag)
                self.eef_dn_controller.Md_inv = np.diag(1.0 / np.maximum(m_diag, 1e-6))
                self.eef_dn_controller.Kd = np.diag(k_safe)
                self.eef_dn_controller.Dd = np.diag(d_diag)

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
                self.eef_dn_controller.Md = prev_md
                self.eef_dn_controller.Md_inv = prev_md_inv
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
        info.update(self.online_optimizer.last_info)

        self.i_step += 1
        time_limit = (not (is_success or fail)) and (self.i_step >= self.step_max - 1)
        done = is_success or fail or time_limit
        info["time_limit"] = time_limit

        return next_obs, reward, done, info


def build_policy(env):
    config["obs_dim"] = env.obs_dim
    config["kin_obs_dim"] = env.kin_obs_dim
    config["force_obs_dim"] = env.force_obs_dim
    config["single_obs_dim"] = env.single_obs_dim
    config["history_len"] = env.history_len
    config["action_dim"] = env.action_dim
    config["action_range"] = env.action_range

    action_min, action_max = env.action_range
    action_scale = (action_max - action_min) / 2.0
    action_bias = (action_max + action_min) / 2.0

    actor = ActorNetwork(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
        action_scale=action_scale,
        action_bias=action_bias,
    )
    critic = PPOValueNetwork(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
    )
    policy = PPO(
        actor=actor,
        critic=critic,
        actor_lr=config["actor_lr"],
        critic_lr=config["critic_lr"],
        ppo_epoch=config["ppo_epoch"],
        mini_batch_size=config["mini_batch_size"],
        entropy_coef=config["entropy_coef"],
        target_kl=config["target_kl"],
        device=device,
        use_compile=False,
    )
    policy.load_net(load_file_test, name=load_name)
    policy.actor.action_scale.copy_(
        torch.as_tensor(
            action_scale,
            dtype=policy.actor.action_scale.dtype,
            device=policy.actor.action_scale.device,
        )
    )
    policy.actor.action_bias.copy_(
        torch.as_tensor(
            action_bias,
            dtype=policy.actor.action_bias.dtype,
            device=policy.actor.action_bias.device,
        )
    )
    return policy


def main():
    env = OnlineOptEnv(show_mode=show_mode, config=config)
    policy = build_policy(env)
    print(f"✅ 成功加载 RL 主策略: {load_file_test}/actor{load_name}.pth")

    if env_load_path:
        env.load_environment_state(env_load_path)

    for episode in range(1, test_episodes + 1):
        env.reset(
            if_reset_data=True,
            if_vise_open_rdm=config.get("if_vise_open_rdm"),
            if_vise_base_rdm=config.get("if_vise_base_rdm"),
        )
        obs = env.get_observation()
        episode_reward = 0.0
        max_wrench_clean_norm = 0.0
        max_steps = env.step_max if hasattr(env, "step_max") else config.get("num_steps", 500)
        final_info = {}
        final_step_count = 0

        for step in range(max_steps):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).view(
                1,
                config["history_len"],
                config["single_obs_dim"],
            )
            real_action_t, _, _ = policy.get_actions(obs_tensor, deterministic=deterministic_test)
            action_np = real_action_t.cpu().numpy().squeeze().astype(np.float32)
            policy_k = np.asarray(action_np[6:12], dtype=np.float32)

            e = np.asarray(env.eef_dn_controller.x_c - env.xd, dtype=np.float32)
            edot = np.asarray(env.eef_dn_controller.x_c_dot - env.dxd, dtype=np.float32)
            opt_m, opt_k, opt_d, opt_info = env.online_optimizer.maybe_optimize(
                step_idx=step,
                base_k=policy_k,
                e=e,
                edot=edot,
            )
            action_np[6:12] = opt_k
            env.set_online_admittance_override(m_diag=opt_m, d_diag=opt_d)

            try:
                next_obs, reward, done, info = env.step(action_np)
            except Exception as exc:
                print(f"   [警告] 环境步进异常: {exc}")
                next_obs = obs
                reward = -100.0
                done = True
                info = {"is_success": False, "ik_fail": True, "pos_err": 99.0, "ori_err": 99.0}
                info.update(opt_info)

            current_force_local = env._get_eef_real_wrench_local(env.ctrl_frame_rot_world_from_local)
            env.online_optimizer.record_force(current_force_local)
            max_wrench_clean_norm = max(
                max_wrench_clean_norm,
                float(np.linalg.norm(np.asarray(env.xwrench_clean, dtype=np.float32).reshape(6))),
            )

            episode_reward += reward
            obs = next_obs
            final_info = info
            final_step_count = step + 1

            if done:
                if done_sleep:
                    time.sleep(1.0)
                if done_stop:
                    input("按 Enter 键继续下一次测试...")
                break

        is_success = bool(final_info.get("is_success", False))
        status = "成功" if is_success else "失败"
        print(
            f"回合 {episode}/{test_episodes} {status} | "
            f"总步长: {final_step_count} | "
            f"max ||wrench_clean||: {max_wrench_clean_norm:.3f}"
        )


if __name__ == "__main__":
    main()
