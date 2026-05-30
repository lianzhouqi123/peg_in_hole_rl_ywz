import csv
import importlib
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"
EVAL_ROOT = RESULT_ROOT / "eval_success_rate"

torch.set_float32_matmul_precision("high")

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu",
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path

from developsuit.DRL_utils.PPO.Policy import PPO
from developsuit.envs.pibot_fc.env_warp_fc_tcnhf2_3 import Env


# 修改这个变量来选择测试主方法或某个 baseline。
# TEST_METHOD = "main_ms_tcn"
# TEST_METHOD = "mlp_single_frame"
# TEST_METHOD = "mlp_his_obs"
# TEST_METHOD = "force_tcn_kin_his"
TEST_METHOD = "single_scale_tcn"

METHODS = {
    "main_ms_tcn": {
        "description": "主方法：全观测多尺度 TCN",
        "network_module": "developsuit.DRL_utils.NN.TCN_nn2",
        "network_kind": "tcn",
        "obs_mode": "seq",
        "history_len": 8,
        "load_dir": RESULT_ROOT / "warp_train_fc" / "142",
        "load_name": "_best",
    },
    "mlp_single_frame": {
        "description": "baseline：单帧观测 MLP",
        "network_module": "developsuit.DRL_utils.NN.nn1",
        "network_kind": "mlp_single",
        "obs_mode": "last_frame",
        "history_len": 1,
        "load_dir": RESULT_ROOT / "warp_train_baseline" / "mlp_single_frame_3",
        "load_name": "_best",
    },
    "mlp_his_obs": {
        "description": "baseline：8 帧历史观测展平 MLP",
        "network_module": "developsuit.DRL_utils.NN.nn1",
        "network_kind": "mlp_flat",
        "obs_mode": "flat",
        "history_len": 8,
        "load_dir": RESULT_ROOT / "warp_train_baseline" / "mlp_his_obs_2",
        "load_name": "_best",
    },
    "force_tcn_kin_his": {
        "description": "baseline：力觉 MS-TCN + 8 帧运动学直通",
        "network_module": "developsuit.DRL_utils.NN.TCN_nn3",
        "network_kind": "tcn",
        "obs_mode": "seq",
        "history_len": 8,
        "load_dir": RESULT_ROOT / "warp_train_baseline" / "tcn_force_only_2",
        "load_name": "_best",
    },
    "single_scale_tcn": {
        "description": "baseline：全观测单尺度 TCN, kernel_size=3",
        "network_module": "developsuit.DRL_utils.NN.TCN_single_scale",
        "network_kind": "tcn",
        "obs_mode": "seq",
        "history_len": 8,
        "load_dir": RESULT_ROOT / "warp_train_baseline" / "single_scale_tcn_k3_2",
        "load_name": "_best",
    },
}


TOTAL_TEST_EPISODES = 10000
NUM_ENVS = 2500
DETERMINISTIC_TEST = True

env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_FC_wrench_bias_wide_1e5.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
run_mode = "test"

config = {
    "num_envs": NUM_ENVS,
    "history_len": None,
    "kin_obs_dim": None,
    "force_obs_dim": None,
    "single_obs_dim": None,
    "obs_dim": None,
    "action_dim": None,
    "action_min": np.array([-0.03] * 6 + [50.0] * 6, dtype=np.float32),
    "action_max": np.array([0.03] * 6 + [200.0] * 6, dtype=np.float32),
    "hidden_dim": 256,
    "num_steps": 128,
    "step_max": 1500,
    "ppo_epoch": 5,
    "mini_batch_size": 32768,
    "actor_lr": 3e-5,
    "critic_lr": 1e-4,
    "gamma": 0.96,
    "gae_lambda": 0.95,
    "min_lr": 6e-6,
    "entropy_coef": 3e-3,
    "target_kl": 0.06,
    "max_episodes": 180,
    "save_freq": 600,
    "env_load_path": env_load_path,
    "sensor_alpha": 0.11,
    "ctrl_alpha": 0.12,
    "admittance_dt": 0.01,
    "rl_dt": 0.01,
    "if_vise_open_rdm": False,
    "vise_open_dis": 0.0055,
    "if_vise_base_rdm": True,
    "vise_base_pos_range": np.array([[-0.01, 0.01], [-0.01, 0.01], [-5 / 180 * np.pi, 5 / 180 * np.pi]]),
    "noise_v_linear": 0.0,
    "noise_v_angular": 0.0,
    "obs_noise_range": 0.008,
    "camera_jitter_pos": 5e-5,
    "obs_ori_noise_range": 0.04,
    "camera_jitter_ori": 5e-4,
    "max_delay_steps": 1,
    "controller_gain_rand_enabled": run_mode == "train",
    "controller_kp_range": [4000.0, 6000.0],
    "controller_damping_ratio_range": [0.32, 0.5],
    "controller_gain_integral_scale": 0.0,
    "joint_target_rand_enabled": False,
    "joint_target_delay_steps_range": [0, 2],
    "joint_target_tau_range": [0.0, 0.04],
    "joint_target_scale_range": [0.99, 1.01],
    "joint_target_bias_range": [-0.002, 0.002],
    "joint_target_vel_limit_range": [3.0, 6.0],
    "joint_target_deadband_range": [0.0, 0.001],
    "joint_target_noise_std": 1e-4,
}


def load_network_classes(network_module):
    module = importlib.import_module(network_module)
    return module.ActorNetwork, module.PPOValueNetwork


def preprocess_obs(flat_obs, method_cfg, num_envs, single_obs_dim):
    history_len = method_cfg["history_len"]
    obs_mode = method_cfg["obs_mode"]

    if obs_mode == "seq":
        return flat_obs.view(num_envs, history_len, single_obs_dim)
    if obs_mode == "last_frame":
        return flat_obs.view(num_envs, history_len, single_obs_dim)[:, -1, :]
    if obs_mode == "flat":
        return flat_obs

    raise ValueError(f"未知 obs_mode: {obs_mode}")


def build_networks(method_cfg, action_scale, action_bias):
    ActorNetwork, PPOValueNetwork = load_network_classes(method_cfg["network_module"])
    network_kind = method_cfg["network_kind"]

    if network_kind == "tcn":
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
    elif network_kind == "mlp_single":
        actor = ActorNetwork(
            state_dim=config["single_obs_dim"],
            action_dim=config["action_dim"],
            hidden_dim=config["hidden_dim"],
            action_scale=action_scale,
            action_bias=action_bias,
        )
        critic = PPOValueNetwork(
            state_dim=config["single_obs_dim"],
            hidden_dim=config["hidden_dim"],
        )
    elif network_kind == "mlp_flat":
        actor = ActorNetwork(
            state_dim=config["obs_dim"],
            action_dim=config["action_dim"],
            hidden_dim=config["hidden_dim"],
            action_scale=action_scale,
            action_bias=action_bias,
        )
        critic = PPOValueNetwork(
            state_dim=config["obs_dim"],
            hidden_dim=config["hidden_dim"],
        )
    else:
        raise ValueError(f"未知 network_kind: {network_kind}")

    return actor, critic, ActorNetwork, PPOValueNetwork


def summarize_episode_forces(episode_force_records):
    forces = np.asarray([record["max_contact_force"] for record in episode_force_records], dtype=np.float64)
    forces = forces[np.isfinite(forces)]
    if forces.size == 0:
        return {
            "force_mean": np.nan,
            "force_std": np.nan,
            "force_median": np.nan,
            "force_p75": np.nan,
            "force_p90": np.nan,
            "force_p95": np.nan,
            "force_p99": np.nan,
            "force_max": np.nan,
        }

    return {
        "force_mean": float(np.mean(forces)),
        "force_std": float(np.std(forces, ddof=1)) if forces.size > 1 else 0.0,
        "force_median": float(np.percentile(forces, 50)),
        "force_p75": float(np.percentile(forces, 75)),
        "force_p90": float(np.percentile(forces, 90)),
        "force_p95": float(np.percentile(forces, 95)),
        "force_p99": float(np.percentile(forces, 99)),
        "force_max": float(np.max(forces)),
    }


def save_episode_force_records(method_key, method_cfg, episode_force_records):
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    force_path = EVAL_ROOT / f"fc_tcnhf2_{method_key}_episode_max_force_{timestamp}.csv"

    fieldnames = [
        "method",
        "description",
        "model_dir",
        "load_name",
        "episode_index",
        "success",
        "fail_reason",
        "max_contact_force",
    ]
    with open(force_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in episode_force_records:
            writer.writerow({
                "method": method_key,
                "description": method_cfg["description"],
                "model_dir": str(method_cfg["load_dir"]),
                "load_name": str(method_cfg["load_name"]),
                **record,
            })

    print(f"每回合最大接触力明细已保存至: {force_path}")
    return force_path


def save_eval_result(method_key, method_cfg, total_successes, total_fail_reasons, elapsed_time, step_count, force_summary, force_detail_path):
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    result_path = EVAL_ROOT / "fc_tcnhf2_all_methods.csv"
    write_header = not result_path.exists()

    final_success_rate = (total_successes / TOTAL_TEST_EPISODES) * 100
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": method_key,
        "description": method_cfg["description"],
        "network_module": method_cfg["network_module"],
        "model_dir": str(method_cfg["load_dir"]),
        "load_name": str(method_cfg["load_name"]),
        "env_file": "developsuit.envs.pibot_fc.env_warp_fc_tcnhf2_3",
        "env_load_path": str(config["env_load_path"]),
        "total_episodes": TOTAL_TEST_EPISODES,
        "num_envs": NUM_ENVS,
        "deterministic": DETERMINISTIC_TEST,
        "successes": total_successes,
        "success_rate": final_success_rate,
        "ik_fail": total_fail_reasons["ik_fail"],
        "drop_fail": total_fail_reasons["drop_fail"],
        "runaway_fail": total_fail_reasons["runaway_fail"],
        "timeout_fail": total_fail_reasons["timeout_fail"],
        "elapsed_time": elapsed_time,
        "step_count": step_count,
        "force_mean": force_summary["force_mean"],
        "force_std": force_summary["force_std"],
        "force_median": force_summary["force_median"],
        "force_p75": force_summary["force_p75"],
        "force_p90": force_summary["force_p90"],
        "force_p95": force_summary["force_p95"],
        "force_p99": force_summary["force_p99"],
        "force_max": force_summary["force_max"],
        "force_detail_path": str(force_detail_path),
    }

    with open(result_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"测试结果已追加保存至: {result_path}")


def main():
    if TEST_METHOD not in METHODS:
        valid_keys = ", ".join(METHODS.keys())
        raise ValueError(f"未知 TEST_METHOD={TEST_METHOD}，可选项: {valid_keys}")

    method_cfg = METHODS[TEST_METHOD]
    config["history_len"] = method_cfg["history_len"]
    config["num_envs"] = NUM_ENVS

    print(f"========== 开始并行成功率测试 (设备: {device}) ==========")
    print(f"测试方法: {TEST_METHOD} | {method_cfg['description']}")
    print(f"网络模块: {method_cfg['network_module']}")
    print(f"模型目录: {method_cfg['load_dir']} | load_name={method_cfg['load_name']}")
    print(f"目标测试总数: {TOTAL_TEST_EPISODES} 局 | 当前并行容量: {NUM_ENVS} 局/批")

    env = Env(num_envs=NUM_ENVS, show_mode="no_show", config=config)
    env.load_environment_state(config["env_load_path"])

    config["history_len"] = env.history_len
    config["kin_obs_dim"] = env.kin_obs_dim
    config["force_obs_dim"] = env.force_obs_dim
    config["single_obs_dim"] = env.single_obs_dim
    config["obs_dim"] = env.obs_dim
    config["obs_shape"] = (config["history_len"], config["single_obs_dim"])
    config["action_dim"] = env.action_dim
    config["action_range"] = env.action_range

    action_min, action_max = env.action_range
    action_scale = (action_max - action_min) / 2.0
    action_bias = (action_max + action_min) / 2.0

    print(f"环境 history_len: {config['history_len']} | single_obs_dim: {config['single_obs_dim']} | obs_dim: {config['obs_dim']}")
    print(f"动作放缩 Scale: {action_scale[0]} ...")
    print(f"动作偏置 Bias: {action_bias[0]} ...")

    actor, critic, ActorNetwork, _ = build_networks(method_cfg, action_scale, action_bias)

    policy = PPO(
        actor=actor,
        critic=critic,
        actor_lr=0,
        critic_lr=0,
        ppo_epoch=1,
        mini_batch_size=1,
        device=device,
        use_compile=False,
    )

    try:
        policy.load_net(method_cfg["load_dir"], name=method_cfg["load_name"])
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
        print(f"成功加载测试模型: {method_cfg['load_dir']}/actor{method_cfg['load_name'] if method_cfg['load_name'] else ''}.pth")
        print(f"测试网络文件: {ActorNetwork.__module__}")
    except Exception as e:
        print(f"加载模型失败: {e}")
        return

    policy.prep_rollout()

    total_successes = 0
    total_fail_reasons = {
        "ik_fail": 0,
        "drop_fail": 0,
        "runaway_fail": 0,
        "timeout_fail": 0,
    }
    episode_force_records = []
    step_count = 0

    start_time = time.time()
    total_batches = int(np.ceil(TOTAL_TEST_EPISODES / NUM_ENVS))
    completed_episodes = 0

    for batch_idx in range(total_batches):
        batch_target = min(NUM_ENVS, TOTAL_TEST_EPISODES - completed_episodes)
        eval_mask = torch.zeros(NUM_ENVS, dtype=torch.bool, device=device)
        eval_mask[:batch_target] = True
        retired_mask = torch.zeros(NUM_ENVS, dtype=torch.bool, device=device)
        episode_max_force = torch.zeros(NUM_ENVS, dtype=torch.float32, device=device)
        batch_successes = 0

        env.reset(
            if_reset_data=True,
            if_vise_open_rdm=config["if_vise_open_rdm"],
            if_vise_base_rdm=config["if_vise_base_rdm"],
        )
        flat_obs = env.get_observation()
        obs = preprocess_obs(flat_obs, method_cfg, NUM_ENVS, config["single_obs_dim"])

        while not torch.all(retired_mask[eval_mask]):
            actions, _, _ = policy.get_actions(obs, deterministic=DETERMINISTIC_TEST)

            flat_next_obs, reward, done, info = env.step(actions, if_change_k=True)
            next_obs = preprocess_obs(flat_next_obs, method_cfg, NUM_ENVS, config["single_obs_dim"])
            step_count += 1

            active_mask = eval_mask & (~retired_mask)
            contact_force_norm = torch.linalg.vector_norm(env.xwrench_clean[:, :3], dim=-1)
            episode_max_force = torch.where(
                active_mask,
                torch.maximum(
                    episode_max_force,
                    torch.nan_to_num(contact_force_norm, nan=0.0, posinf=0.0, neginf=0.0),
                ),
                episode_max_force,
            )

            done_mask = done.bool()
            new_done_mask = done_mask & eval_mask & (~retired_mask)

            if new_done_mask.any():
                newly_finished = new_done_mask.sum().item()
                newly_success = info["is_success"][new_done_mask].sum().item()
                batch_successes += newly_success

                ik_fail_count = info["ik_fail"][new_done_mask].sum().item()
                drop_fail_count = info["drop_fail"][new_done_mask].sum().item()
                runaway_fail_count = info.get(
                    "runaway_fail",
                    torch.zeros_like(done_mask, dtype=torch.bool, device=device),
                )[new_done_mask].sum().item()
                timeout_fail_count = newly_finished - newly_success - ik_fail_count - drop_fail_count - runaway_fail_count

                finished_indices = torch.nonzero(new_done_mask, as_tuple=False).squeeze(-1)
                finished_forces = episode_max_force[finished_indices].detach().cpu().numpy()
                finished_success = info["is_success"][finished_indices].detach().cpu().bool().numpy()
                finished_ik = info["ik_fail"][finished_indices].detach().cpu().bool().numpy()
                finished_drop = info["drop_fail"][finished_indices].detach().cpu().bool().numpy()
                finished_runaway = info.get(
                    "runaway_fail",
                    torch.zeros_like(done_mask, dtype=torch.bool, device=device),
                )[finished_indices].detach().cpu().bool().numpy()

                start_episode_index = len(episode_force_records)
                for local_i, force_value in enumerate(finished_forces):
                    if finished_success[local_i]:
                        fail_reason = "success"
                    elif finished_ik[local_i]:
                        fail_reason = "ik_fail"
                    elif finished_drop[local_i]:
                        fail_reason = "drop_fail"
                    elif finished_runaway[local_i]:
                        fail_reason = "runaway_fail"
                    else:
                        fail_reason = "timeout_fail"

                    episode_force_records.append({
                        "episode_index": start_episode_index + local_i,
                        "success": bool(finished_success[local_i]),
                        "fail_reason": fail_reason,
                        "max_contact_force": float(force_value),
                    })

                total_fail_reasons["ik_fail"] += ik_fail_count
                total_fail_reasons["drop_fail"] += drop_fail_count
                total_fail_reasons["runaway_fail"] += runaway_fail_count
                total_fail_reasons["timeout_fail"] += timeout_fail_count

                retired_mask = retired_mask | new_done_mask

                env.reset(
                    if_reset_data=True,
                    if_vise_open_rdm=config["if_vise_open_rdm"],
                    if_vise_base_rdm=config["if_vise_base_rdm"],
                    env_mask=new_done_mask,
                )
                flat_next_obs = env.get_observation()
                next_obs = preprocess_obs(flat_next_obs, method_cfg, NUM_ENVS, config["single_obs_dim"])

                current_completed = completed_episodes + retired_mask[eval_mask].sum().item()
                current_total_success = total_successes + batch_successes
                current_sr = (current_total_success / current_completed) * 100
                print(
                    f"[Batch {batch_idx + 1}/{total_batches}] "
                    f"[{current_completed:04d}/{TOTAL_TEST_EPISODES}] 局已测完 | "
                    f"本步新完成: {newly_finished} | 本步成功: {newly_success} | "
                    f"当前成功率: {current_sr:.2f}%"
                )

            obs = next_obs

        completed_episodes += batch_target
        total_successes += batch_successes
        batch_sr = (batch_successes / batch_target) * 100
        print(f"批次 {batch_idx + 1}/{total_batches} 完成 | 批次成功率: {batch_sr:.2f}% ({batch_successes}/{batch_target})")

    elapsed_time = time.time() - start_time
    final_success_rate = (total_successes / TOTAL_TEST_EPISODES) * 100

    print("\n" + "=" * 60)
    print("测试任务结束")
    print(f"方法: {TEST_METHOD}")
    print(f"总耗时: {elapsed_time:.2f} 秒")
    print(f"总物理步数: {step_count} 步")
    print(f"最终成功率: {final_success_rate:.2f}% ({total_successes}/{TOTAL_TEST_EPISODES})")
    print(
        "失败分布: "
        f"IK {total_fail_reasons['ik_fail']} | "
        f"掉落 {total_fail_reasons['drop_fail']} | "
        f"逃逸 {total_fail_reasons['runaway_fail']} | "
        f"超时 {total_fail_reasons['timeout_fail']}"
    )
    force_summary = summarize_episode_forces(episode_force_records)
    print(
        "每回合最大接触力(|wrench_clean[:3]|)统计: "
        f"mean {force_summary['force_mean']:.3f} | "
        f"std {force_summary['force_std']:.3f} | "
        f"median {force_summary['force_median']:.3f} | "
        f"p75 {force_summary['force_p75']:.3f} | "
        f"p90 {force_summary['force_p90']:.3f} | "
        f"p95 {force_summary['force_p95']:.3f} | "
        f"p99 {force_summary['force_p99']:.3f} | "
        f"max {force_summary['force_max']:.3f}"
    )
    print("=" * 60 + "\n")

    force_detail_path = save_episode_force_records(TEST_METHOD, method_cfg, episode_force_records)
    save_eval_result(
        TEST_METHOD,
        method_cfg,
        total_successes,
        total_fail_reasons,
        elapsed_time,
        step_count,
        force_summary,
        force_detail_path,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
