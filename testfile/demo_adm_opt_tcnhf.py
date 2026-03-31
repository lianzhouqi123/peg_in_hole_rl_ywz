# region
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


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

from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.PPO.Policy import PPO
from developsuit.envs.pibot_rl.env_admopt_tcn_hf1 import Env
# endregion

load_file_test = RESULT_ROOT / "warp_train_tcn" / "1002"
load_name = "_best"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_base_stock_rdm_1e5.pt"

show_mode = "show"
if_plot = True
deterministic_test = True
done_sleep = False
test_episodes = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = {
    "history_len": 5,
    "obs_dim": None,
    "kin_obs_dim": None,
    "force_obs_dim": None,
    "single_obs_dim": None,
    "action_dim": None,
    "action_max": None,
    "hidden_dim": 256,
    "num_steps": 2048,
    "ppo_epoch": 10,
    "mini_batch_size": 256,
    "actor_lr": 1e-4,
    "critic_lr": 3e-4,
    "gamma": 0.98,
    "gae_lambda": 0.95,
    "min_lr": 0.0,
    "reward_stop_n": 1e7,
    "env_load_path": env_load_path,
    "step_max": 1000,

    "sensor_alpha": 0.11,
    "ctrl_alpha": 0.12,
    "admittance_dt": 0.01,
    "rl_dt": 0.05,

    "use_admittance_opt": True,  # 是否启用在线导纳优化
    "admopt_buffer_size": 10,  # 优化器历史缓存长度
    "admopt_weight_w": 0.2,  # 代价函数中位置误差的权重
    "admopt_opt_dim": 12,  # 优化维度: 12 表示优化 K 和 D
    "admopt_bounds_kd": (0.2, 1.5),  # K/D 缩放系数边界
    "admopt_bounds_m": (0.8, 1.2),  # M 缩放系数边界
    "admopt_device": "cuda" if torch.cuda.is_available() else "cpu",  # 优化器运行设备
    "admopt_force_threshold": 1.0,  # 接触力超过该值才启动优化
    "admopt_update_interval": 5,  # 每隔多少个导纳微步更新一次
    "admopt_epochs": 5,  # 每次更新时内部优化迭代轮数
    "admopt_lr": 0.05,  # 内部 Adam 学习率
    "admopt_ema_keep": 0.8,  # 缩放系数 EMA 的旧值保留比例

    "if_vise_open_rdm": False,
    "if_vise_base_rdm": True,
    "vise_base_pos_range": np.array(
        [[-0.01, 0.01], [-0.01, 0.01], [-5 / 180 * np.pi, 5 / 180 * np.pi]]
    ),
    "noise_v_linear": 0.01,
    "noise_v_angular": 0.05,

    "obs_noise_range": 0.001,
    "camera_jitter_pos": 0.0001,
    "obs_ori_noise_range": 0.01,
    "camera_jitter_ori": 0.001,
    "wrench_noise_std": np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    "wrench_drift_range": np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    "max_delay_steps": 1,
}
def build_policy(env, cfg):
    cfg["obs_dim"] = env.obs_dim
    cfg["kin_obs_dim"] = env.kin_obs_dim
    cfg["force_obs_dim"] = env.force_obs_dim
    cfg["single_obs_dim"] = env.single_obs_dim
    cfg["history_len"] = env.history_len
    cfg["action_dim"] = env.action_dim
    cfg["action_range"] = env.action_range

    action_min, action_max = env.action_range
    action_scale = (action_max - action_min) / 2.0
    action_bias = (action_max + action_min) / 2.0

    actor = ActorNetwork(
        kin_dim=cfg["kin_obs_dim"],
        force_dim=cfg["force_obs_dim"],
        action_dim=cfg["action_dim"],
        history_len=cfg["history_len"],
        hidden_dim=cfg["hidden_dim"],
        action_scale=action_scale,
        action_bias=action_bias,
    )
    critic = PPOValueNetwork(
        kin_dim=cfg["kin_obs_dim"],
        force_dim=cfg["force_obs_dim"],
        history_len=cfg["history_len"],
        hidden_dim=cfg["hidden_dim"],
    )

    policy = PPO(
        actor=actor,
        critic=critic,
        actor_lr=cfg["actor_lr"],
        critic_lr=cfg["critic_lr"],
        ppo_epoch=cfg["ppo_epoch"],
        mini_batch_size=cfg["mini_batch_size"],
        device=device,
        use_compile=False,
    )
    policy.load_net(load_file_test, name=load_name)
    policy.prep_rollout()

    print(f"动作放缩 Scale: {action_scale}")
    print(f"动作偏置 Bias: {action_bias}")
    print(f"✅ 成功加载测试模型: {load_file_test}/actor{load_name if load_name else ''}.pth")

    return policy


def make_log_buffer(max_steps):
    return {
        "raw_wrench": np.zeros((max_steps, 6), dtype=np.float32),
        "clean_wrench": np.zeros((max_steps, 6), dtype=np.float32),
        "policy_dxd": np.zeros((max_steps, 6), dtype=np.float32),
        "policy_k": np.zeros((max_steps, 6), dtype=np.float32),
        "applied_k": np.zeros((max_steps, 6), dtype=np.float32),
        "applied_d": np.zeros((max_steps, 6), dtype=np.float32),
        "k_scale": np.zeros((max_steps, 6), dtype=np.float32),
        "d_scale": np.zeros((max_steps, 6), dtype=np.float32),
        "reward": np.zeros(max_steps, dtype=np.float32),
        "pos_err": np.zeros(max_steps, dtype=np.float32),
        "ori_err": np.zeros(max_steps, dtype=np.float32),
        "force_norm": np.zeros(max_steps, dtype=np.float32),
    }


def plot_results(logs, valid_steps):
    idx = slice(0, valid_steps)
    steps = np.arange(valid_steps)

    fig, axes = plt.subplots(4, 2, figsize=(16, 14))

    axes[0, 0].plot(steps, logs["raw_wrench"][idx, 0], label="Fx raw", color="r", alpha=0.8)
    axes[0, 0].plot(steps, logs["raw_wrench"][idx, 1], label="Fy raw", color="g", alpha=0.8)
    axes[0, 0].plot(steps, logs["raw_wrench"][idx, 2], label="Fz raw", color="b", alpha=0.8)
    axes[0, 0].set_title("Raw Wrench Force")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].legend(loc="upper right")

    axes[0, 1].plot(steps, logs["clean_wrench"][idx, 0], label="Fx clean", color="r", alpha=0.8)
    axes[0, 1].plot(steps, logs["clean_wrench"][idx, 1], label="Fy clean", color="g", alpha=0.8)
    axes[0, 1].plot(steps, logs["clean_wrench"][idx, 2], label="Fz clean", color="b", alpha=0.8)
    axes[0, 1].set_title("Clean Wrench Force")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    axes[0, 1].legend(loc="upper right")

    axes[1, 0].plot(steps, logs["policy_k"][idx, 2], label="policy Kz", color="navy", linewidth=2)
    axes[1, 0].plot(steps, logs["applied_k"][idx, 2], label="applied Kz", color="orange", linewidth=2)
    axes[1, 0].set_title("TCN Output vs Optimized Kz")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    axes[1, 0].legend(loc="upper right")

    axes[1, 1].plot(steps, logs["policy_dxd"][idx, 2], label="policy vz", color="purple", linewidth=2)
    axes[1, 1].plot(steps, logs["force_norm"][idx], label="force norm", color="teal", linewidth=2)
    axes[1, 1].set_title("Policy Vertical Velocity and Contact Force")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)
    axes[1, 1].legend(loc="upper right")

    axes[2, 0].plot(steps, logs["k_scale"][idx, 0], label="Kx scale", color="r")
    axes[2, 0].plot(steps, logs["k_scale"][idx, 1], label="Ky scale", color="g")
    axes[2, 0].plot(steps, logs["k_scale"][idx, 2], label="Kz scale", color="b")
    axes[2, 0].set_title("Online Optimizer K Scale")
    axes[2, 0].grid(True, linestyle="--", alpha=0.5)
    axes[2, 0].legend(loc="upper right")

    axes[2, 1].plot(steps, logs["d_scale"][idx, 0], label="Dx scale", color="r")
    axes[2, 1].plot(steps, logs["d_scale"][idx, 1], label="Dy scale", color="g")
    axes[2, 1].plot(steps, logs["d_scale"][idx, 2], label="Dz scale", color="b")
    axes[2, 1].set_title("Online Optimizer D Scale")
    axes[2, 1].grid(True, linestyle="--", alpha=0.5)
    axes[2, 1].legend(loc="upper right")

    axes[3, 0].plot(steps, logs["reward"][idx], label="reward", color="black")
    axes[3, 0].set_title("Reward")
    axes[3, 0].grid(True, linestyle="--", alpha=0.5)
    axes[3, 0].legend(loc="upper right")

    axes[3, 1].plot(steps, logs["pos_err"][idx], label="pos err", color="darkred")
    axes[3, 1].plot(steps, logs["ori_err"][idx], label="ori err", color="darkgreen")
    axes[3, 1].set_title("Tracking Error")
    axes[3, 1].grid(True, linestyle="--", alpha=0.5)
    axes[3, 1].legend(loc="upper right")

    plt.tight_layout()
    plt.show()


def run_one_episode(env, policy, episode_idx, total_episodes):
    if config["env_load_path"] is not None:
        env.load_environment_state(config["env_load_path"])
    env.reset(
        if_reset_data=True,
        if_vise_open_rdm=config.get("if_vise_open_rdm"),
        if_vise_base_rdm=config.get("if_vise_base_rdm"),
    )

    print(f"\n========== 回合 {episode_idx}/{total_episodes} 开始 ==========")
    print(f"[*] 初始纯净力偏置: {np.round(env.xwrench_clean, 3)}")
    print(f"[*] use_admittance_opt: {config.get('use_admittance_opt', True)}")

    max_total_steps = env.step_max if hasattr(env, "step_max") else config.get("step_max", 1000)
    logs = make_log_buffer(max_total_steps)

    valid_steps = 0
    obs = env.get_observation()
    episode_reward = 0.0
    final_info = {
        "is_success": False,
        "ik_fail": False,
        "drop_fail": False,
        "runaway_fail": False,
        "time_limit": False,
        "pos_err": 0.0,
        "ori_err": 0.0,
    }
    aborted = False

    for step in range(max_total_steps):
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).view(
            1, config["history_len"], config["single_obs_dim"]
        )
        action_tensor, _, _ = policy.get_actions(obs_tensor, deterministic=deterministic_test)
        policy_action = action_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=False)

        policy_dxd = policy_action[0:6]
        policy_k = policy_action[6:12]

        try:
            next_obs, reward, done, info = env.step(policy_action, if_change_k=True)
        except Exception as exc:
            print(f"[Step {step:04d}] 环境步进异常: {exc}")
            aborted = True
            final_info = {
                "is_success": False,
                "ik_fail": True,
                "drop_fail": False,
                "runaway_fail": False,
                "time_limit": False,
                "pos_err": 0.0,
                "ori_err": 0.0,
            }
            break

        episode_reward += float(reward)
        f_ext_clean = env.xwrench_clean.copy()
        contact_force_norm = float(np.linalg.norm(f_ext_clean[0:3]))
        applied_k = np.diag(env.eef_dn_controller.Kd).astype(np.float32, copy=True)
        applied_d = np.diag(env.eef_dn_controller.Dd).astype(np.float32, copy=True)
        k_scale = getattr(env, "current_scale_k", np.ones(6, dtype=np.float32)).copy()
        d_scale = getattr(env, "current_scale_d", np.ones(6, dtype=np.float32)).copy()

        logs["raw_wrench"][valid_steps] = env.xwrench_eef_left.copy()
        logs["clean_wrench"][valid_steps] = f_ext_clean
        logs["policy_dxd"][valid_steps] = policy_dxd
        logs["policy_k"][valid_steps] = policy_k
        logs["applied_k"][valid_steps] = applied_k
        logs["applied_d"][valid_steps] = applied_d
        logs["k_scale"][valid_steps] = k_scale
        logs["d_scale"][valid_steps] = d_scale
        logs["reward"][valid_steps] = float(reward)
        logs["pos_err"][valid_steps] = float(info.get("pos_err", 0.0))
        logs["ori_err"][valid_steps] = float(info.get("ori_err", 0.0))
        logs["force_norm"][valid_steps] = contact_force_norm
        valid_steps += 1

        if step % 20 == 0 or done:
            print(
                f"[Step {step:04d}] reward={reward:8.3f} | "
                f"force={contact_force_norm:6.2f}N | "
                f"pos_err={info.get('pos_err', 0.0):.5f} | "
                f"Kz(policy/applied)=({policy_k[2]:7.2f}/{applied_k[2]:7.2f}) | "
                f"scale_kz={k_scale[2]:6.3f} | "
                f"Dz={applied_d[2]:7.2f}"
            )

        obs = next_obs
        final_info = info

        if done:
            is_success = bool(info.get("is_success", False))
            print("-" * 60)
            if is_success:
                print(f"✅ 回合成功，结束步数: {step + 1}")
            else:
                print(
                    f"❌ 回合结束，结束步数: {step + 1} | "
                    f"ik_fail={info.get('ik_fail', False)} | "
                    f"drop_fail={info.get('drop_fail', False)} | "
                    f"runaway_fail={info.get('runaway_fail', False)} | "
                    f"time_limit={info.get('time_limit', False)}"
                )
            if done_sleep:
                time.sleep(1.0)
            break

    if (not aborted) and valid_steps >= max_total_steps and (not final_info.get("is_success", False)):
        final_info["time_limit"] = True

    return {
        "episode_idx": episode_idx,
        "steps": valid_steps,
        "episode_reward": episode_reward,
        "is_success": bool(final_info.get("is_success", False)),
        "ik_fail": bool(final_info.get("ik_fail", False)),
        "drop_fail": bool(final_info.get("drop_fail", False)),
        "runaway_fail": bool(final_info.get("runaway_fail", False)),
        "time_limit": bool(final_info.get("time_limit", False)),
        "pos_err": float(final_info.get("pos_err", 0.0)),
        "ori_err": float(final_info.get("ori_err", 0.0)),
        "logs": logs,
        "valid_steps": valid_steps,
    }


def run_tcn_with_admittance_optimizer():
    print(f"========== 开始 TCN 上层 + 导纳优化下层测试 (设备: {device}) ==========")

    env = Env(show_mode=show_mode, config=config)
    if config["env_load_path"] is not None:
        env.load_environment_state(config["env_load_path"])
    env.reset(
        if_reset_data=True,
        if_vise_open_rdm=config.get("if_vise_open_rdm"),
        if_vise_base_rdm=config.get("if_vise_base_rdm"),
    )

    policy = build_policy(env, config)

    summaries = []
    success_count = 0
    fail_stats = {
        "ik_fail": 0,
        "drop_fail": 0,
        "runaway_fail": 0,
        "time_limit": 0,
        "other_fail": 0,
    }

    for episode_idx in range(1, test_episodes + 1):
        summary = run_one_episode(env, policy, episode_idx, test_episodes)
        summaries.append(summary)

        if summary["is_success"]:
            success_count += 1
        else:
            if summary["ik_fail"]:
                fail_stats["ik_fail"] += 1
            elif summary["drop_fail"]:
                fail_stats["drop_fail"] += 1
            elif summary["runaway_fail"]:
                fail_stats["runaway_fail"] += 1
            elif summary["time_limit"]:
                fail_stats["time_limit"] += 1
            else:
                fail_stats["other_fail"] += 1

        running_success_rate = 100.0 * success_count / episode_idx
        print(
            f"回合 {episode_idx}/{test_episodes} 完成 | "
            f"reward={summary['episode_reward']:.2f} | "
            f"steps={summary['steps']} | "
            f"success={summary['is_success']} | "
            f"累计成功率={running_success_rate:.2f}%"
        )

    mean_reward = float(np.mean([item["episode_reward"] for item in summaries])) if summaries else 0.0
    mean_steps = float(np.mean([item["steps"] for item in summaries])) if summaries else 0.0
    success_rate = 100.0 * success_count / len(summaries) if summaries else 0.0

    print("\n" + "=" * 60)
    print(f"测试完成，总回合数: {len(summaries)}")
    print(f"成功率: {success_rate:.2f}% ({success_count}/{len(summaries)})")
    print(f"平均累计奖励: {mean_reward:.2f}")
    print(f"平均结束步数: {mean_steps:.2f}")
    print(
        "失败统计: "
        f"ik_fail={fail_stats['ik_fail']}, "
        f"drop_fail={fail_stats['drop_fail']}, "
        f"runaway_fail={fail_stats['runaway_fail']}, "
        f"time_limit={fail_stats['time_limit']}, "
        f"other_fail={fail_stats['other_fail']}"
    )
    print("=" * 60)

    if if_plot and summaries:
        last_summary = summaries[-1]
        if last_summary["valid_steps"] > 0:
            plot_results(last_summary["logs"], last_summary["valid_steps"])


if __name__ == "__main__":
    run_tcn_with_admittance_optimizer()
