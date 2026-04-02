import os
import sys
import csv
import time
import torch
import inspect
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"
LOG_ROOT = PROJECT_ROOT / "log"

torch.set_float32_matmul_precision("high")

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu",
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path

# 停下 torch 编译，真机 / dm_control 交互容易引发重编译导致卡顿
import torch._dynamo

torch._dynamo.disable()

# ==========================================
# 导入残差 SAC 训练链路
# ==========================================
from developsuit.envs.pibot_fc.env_fc_tcnhf1 import Env
from developsuit.DRL_utils.NN.TCN_nn2_res_sac import ResidualSACActor, TwinSACCritic
from developsuit.DRL_utils.SAC.Policy import SAC
from developsuit.DRL_utils.Buffer.buffer_tcn_sac import SACReplayBufferWarp
from developsuit.DRL_utils.runner.runner_tcn_res_sac import run_sac_residual_training
from testfile.plot_reward import plot_reward


run_mode = "train"
# run_mode = "test"

# 路径设置
save_file = RESULT_ROOT / "dm_sac_residual_train" / "101"
load_file_train = None
# load_file_test = save_file
load_file_test = RESULT_ROOT / "dm_sac_residual_train" / "101"
load_name = None
# load_name = "_best"
ppo_pretrain_file = RESULT_ROOT / "warp_train_fc" / "104" / "actor_best.pth"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_FC_1e5.pt"

show_mode = "no_show"
show_mode = "show"

# 测试选项
test_episodes = 20
deterministic_test = True
done_stop = False
done_sleep = True
# show_first_episode_wrench_plot = True

log_file_all = LOG_ROOT / "dm_sac_residual_train"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 统一超参数配置 =================
config = {
    "num_envs": 1,

    # 🌟 显式定义 TCN 时序结构
    "history_len": 5,
    "kin_obs_dim": None,
    "force_obs_dim": None,
    "single_obs_dim": None,
    "full_single_obs_dim": None,
    "action_dim": None,
    "hidden_dim": 256,

    # 🌟 残差动作安全锁
    "res_action_ratio": 0.,
    'step_max': 120,

    # 🌟 SAC 训练核心参数
    "max_episodes": 150,     # [大幅降低] 残差微调通常 50-150 局就能明显收敛。
    "num_steps": 200,        # 保持不变，视你的单局最大超时时间而定
    "capacity": 50000,       # 保持不变。150局 * 200步 = 3万条数据，这个容量刚好能装下所有真机历史，实现完美 Off-Policy 回放
    "batch_size": 256,       # 保持不变
    "num_updates": 300,      # [大幅提升] 榨干每局数据的价值！(原为100)
    "actor_lr": 3e-4,        
    "critic_lr": 3e-4,
    "alpha_lr": 3e-4,
    "gamma": 0.96,           # 0.96 非常适合接触丰富的插孔任务 (看重短视的局部力觉反馈)
    "tau": 0.005,

    "save_freq": 50,
    "save_dir": save_file,
    "env_load_path": env_load_path,
    "if_reset_data": env_load_path is not None,

    'sensor_alpha': 0.11,
    'ctrl_alpha': 0.12,
    'admittance_dt': 0.01,
    'rl_dt': 0.06,

    'if_vise_open_rdm': False,
    "vise_open_dis": 0.0055,
    'if_vise_base_rdm': True,
    'vise_base_pos_range': np.array([[-0.01, 0.01], [-0.01, 0.01], [-5 /180 * np.pi, 5 /180 * np.pi]]),
    "noise_v_linear": 0.0,
    "noise_v_angular": 0.0, # 初始化时，添加的速度噪音

    'obs_noise_range': 0.005,  # 注入正负 2 毫米的最大视觉标定误差
    'camera_jitter_pos': 0.0001,  # 每步都施加
    'obs_ori_noise_range': 0.03,
    'camera_jitter_ori': 0.001,

    'wrench_noise_std': np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    'wrench_drift_range': np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    'max_delay_steps': 1,
}


def show_first_episode_wrench_plot_figure(step_ids, xwrench_list, xwrench_clean_list):
    xwrench_array = np.asarray(xwrench_list, dtype=np.float32)
    xwrench_clean_array = np.asarray(xwrench_clean_list, dtype=np.float32)
    labels = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]

    fig1, ax1 = plt.subplots(figsize=(10, 5), dpi=150)
    for dim, label in enumerate(labels):
        ax1.plot(step_ids, xwrench_array[:, dim], label=label, linewidth=1.5)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("xwrench")
    ax1.set_title("First Episode xwrench Trace")
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=3)
    fig1.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(10, 5), dpi=150)
    for dim, label in enumerate(labels):
        ax2.plot(step_ids, xwrench_clean_array[:, dim], label=label, linewidth=1.5)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("xwrench_clean")
    ax2.set_title("First Episode xwrench_clean Trace")
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=3)
    fig2.tight_layout()

    plt.show()


def load_residual_models(actor, critic, model_path, mode="pretrain", device="cuda"):
    print(f"\n[{'=' * 40}]")
    state_dict = torch.load(model_path, map_location=device, weights_only=True)

    if mode == "pretrain":
        print(f"🔄 模式: [Pretrain] - 正在提取 PPO Base Model\n📂 文件: {model_path}")

        missing_keys, _ = actor.load_state_dict(state_dict, strict=False)
        missing_real = [k for k in missing_keys if "action_scale" not in k and "action_bias" not in k]
        print(f"[Actor 加载报告]\n -> 随机初始化(待真机训练)的层: {missing_real}")

        critic_extractor_dict = {k: v for k, v in state_dict.items() if k.startswith("extractor.")}
        if critic is not None:
            critic.load_state_dict(critic_extractor_dict, strict=False)
            print("[Critic 加载报告]\n -> 已成功复用 TCN extractor 权重，Q1/Q2 保持全新随机初始化。")

    elif mode == "full":
        print(f"📦 模式: [Full] - 正在加载完整残差 SAC 模型\n📂 文件: {model_path}")
        if "actor" in state_dict and "critic" in state_dict:
            actor.load_state_dict(state_dict["actor"], strict=True)
            if critic is not None:
                critic.load_state_dict(state_dict["critic"], strict=True)
        else:
            actor.load_state_dict(state_dict, strict=False)
    else:
        raise ValueError("mode 必须为 'pretrain' 或 'full'")

    actor.freeze_base_model()
    if critic is not None:
        critic.freeze_extractor()
    print("❄️ Base Model 和 时序特征提取器 已全部锁定 (requires_grad=False)！")
    print(f"[{'=' * 40}]\n")

    return actor, critic


def main():
    save_file.mkdir(parents=True, exist_ok=True)

    # ================= 2. 实例化对象 =================
    print(f"正在初始化残差 SAC 环境，并行数量: {config.get('num_envs')}...")
    env = Env(show_mode=show_mode, config=config)

    config["kin_obs_dim"] = env.kin_obs_dim
    config["force_obs_dim"] = env.force_obs_dim
    config["single_obs_dim"] = env.single_obs_dim
    config["full_single_obs_dim"] = env.single_obs_dim
    config["obs_shape"] = (config["history_len"], config["single_obs_dim"])
    config["action_dim"] = env.action_dim
    config["action_range"] = env.action_range

    action_min, action_max = env.action_range
    base_action_scale = (action_max - action_min) / 2.0
    base_action_bias = (action_max + action_min) / 2.0
    res_action_scale = base_action_scale * config["res_action_ratio"]

    print(f"动作放缩 Scale: {base_action_scale[0]} ...")
    print(f"动作偏置 Bias: {base_action_bias[0]} ...")
    print(f"残差动作 Scale: {res_action_scale[0]} ...")

    actor = ResidualSACActor(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
        base_action_scale=base_action_scale,
        base_action_bias=base_action_bias,
        res_action_scale=res_action_scale,
    )
    critic = TwinSACCritic(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
    )

    if run_mode == "train":
        if not ppo_pretrain_file.exists():
            raise FileNotFoundError(f"找不到预训练 Base 模型: {ppo_pretrain_file}")

        actor, critic = load_residual_models(
            actor,
            critic,
            model_path=ppo_pretrain_file,
            mode="pretrain",
            device=device,
        )

    policy = SAC(
        actor=actor,
        critic=critic,
        actor_lr=config["actor_lr"],
        critic_lr=config["critic_lr"],
        alpha_lr=config["alpha_lr"],
        action_dim=config["action_dim"],
        batch_size=config["batch_size"],
        gamma=config["gamma"],
        tau=config["tau"],
        device=device,
        use_compile=False,
    )

    buffer = SACReplayBufferWarp(
        capacity=config["capacity"],
        obs_shape=config["obs_shape"],
        action_dim=config["action_dim"],
    )

    if config["env_load_path"]:
        env.load_environment_state(config["env_load_path"])

    # ================= 3. 执行模式 =================
    if run_mode == "train":
        print(f"========== 开始残差 SAC 训练模式 (设备: {device}) ==========")

        reward_list, train_info = run_sac_residual_training(
            env=env,
            sac=policy,
            buffer=buffer,
            config=config,
        )

        policy.save_net(save_file)
        print(f"训练完成，最终模型已保存至: {save_file}")

        with open(save_file / "reward.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(reward_list)

        fig_all = []
        fig_name_all = []

        try:
            fig = plot_reward(save_file, if_save=False, show_mode="no_show")
            fig_all.append(fig)
            fig_name_all.append("rewards")
        except Exception as e:
            print(f"画图失败，可能是没有安装 matplotlib 或后端不支持: {e}")

        file_info = {
            "demo_file_path": __file__,
            "train_env_file_path": inspect.getfile(Env),
            "network_file_path": inspect.getfile(ResidualSACActor),
            "policy_file_path": inspect.getfile(SAC),
            "Buffer_file_path": inspect.getfile(SACReplayBufferWarp),
            "runner_file_path": inspect.getfile(run_sac_residual_training),
            "init_model_file_path": ppo_pretrain_file,
            "resume_model_file_path": load_file_train,
            "save_file_path": save_file,
        }

        log_train(file_info, train_info, fig_all, fig_name_all)
    elif run_mode == "test":
        print(f"========== 开始残差 SAC 测试模式 (设备: {device}) ==========")

        try:
            policy.load_net(load_file_test, name=load_name)
            policy.prep_rollout()
            print(f"✅ 成功加载测试模型: {load_file_test}/actor{load_name if load_name else ''}.pth")
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return

        first_episode_step_ids = []
        first_episode_xwrench = []
        first_episode_xwrench_clean = []

        for episode in range(1, test_episodes + 1):
            env.reset(
                if_reset_data=config.get("if_reset_data", False),
                if_vise_open_rdm=config.get("if_vise_open_rdm"),
                if_vise_base_rdm=config.get("if_vise_base_rdm"),
            )
            obs = env.get_observation()
            episode_reward = 0.0
            max_steps = env.step_max if hasattr(env, "step_max") else config.get("num_steps", 500)

            print(f"env.xpose: {env.xpose}, env.qvel: {env.arm_qvel}")
            print(f"\n--- 开始残差测试回合 {episode}/{test_episodes} ---")

            for step in range(max_steps):
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).view(
                    1, config["history_len"], config["single_obs_dim"]
                )
                total_action_t = policy.get_actions(obs_tensor, deterministic=deterministic_test)
                action_np = total_action_t.cpu().numpy().squeeze()
                policy_k = np.asarray(action_np[6:12], dtype=np.float32)

                try:
                    next_obs, reward, done, info = env.step(action_np)
                except Exception as e:
                    print(f"   [警告] 物理引擎步进异常 (可能是 IK 无解): {e}")
                    done = True
                    next_obs = obs
                    info = {
                        "is_success": False,
                        "ik_fail": True,
                        "drop_fail": False,
                        "runaway_fail": False,
                        "pos_err": 99.0,
                        "force_norm": 0.0,
                        "ori_err": 99.0,
                    }
                    reward = -100.0

                k_target = np.asarray(info.get("k_target", info.get("k", policy_k)), dtype=np.float32)
                print(
                    f"   步数: {step:03d}/{max_steps} | "
                    f"policy_k: {np.array2string(policy_k, precision=3)} | "
                    f"k_target: {np.array2string(k_target, precision=3)}"
                )

                if episode == 1:
                    current_xwrench = np.asarray(env.xwrench_eef_left, dtype=np.float32).copy()
                    current_xwrench_clean = np.asarray(env.xwrench_clean, dtype=np.float32).copy()
                    first_episode_step_ids.append(step)
                    first_episode_xwrench.append(current_xwrench)
                    first_episode_xwrench_clean.append(current_xwrench_clean)

                episode_reward += reward
                obs = next_obs

                if done:
                    print("-" * 60)
                    is_success = info.get("is_success", False)
                    final_pos_err = info.get("pos_err", 0.0)
                    final_ori_err = info.get("ori_err", 0.0)
                    final_force_norm = info.get("force_norm", 0.0)

                    if is_success:
                        print(f"✅ 回合 {episode} 成功！总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                    else:
                        print(f"❌ 回合 {episode} 失败。总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                        print(
                            f"   最终状态 -> 位置误差: {final_pos_err:.4f}m, "
                            f"姿态误差: {final_ori_err:.4f}rad, 接触力: {final_force_norm:.2f}N"
                        )

                    if info.get("ik_fail", False):
                        print("   失败原因: 触发 IK 无解边界保护")
                    if info.get("drop_fail", False):
                        print("   失败原因: 物体掉落 / 抓取力不足")
                    if info.get("runaway_fail", False):
                        print("   失败原因: 位姿发散超界")
                    if info.get("time_limit", False):
                        print("   回合结束原因: 达到时间上限")

                    if done_sleep:
                        time.sleep(1.0)
                    if done_stop:
                        input("按 Enter 键继续下一次测试...")
                    break

        if show_first_episode_wrench_plot and first_episode_step_ids:
            show_first_episode_wrench_plot_figure(
                first_episode_step_ids,
                first_episode_xwrench,
                first_episode_xwrench_clean,
            )


def log_train(file_info, train_info, fig_all, fig_name_all):
    text = ""
    text += train_info
    text += "\n#########################################################################\n\n"
    text += "训练使用的文件（内容可能在后续训练中修改，文件名仅供参考）\n\n"

    for key in file_info:
        text += key + " : " + str(file_info[key]) + "\n"
    text += "\n#########################################################################\n\n"
    text += "训练使用的超参数\n\n"

    for key in config:
        text += key + " : " + str(config[key]) + "\n"
    text += "\n#########################################################################\n\n"

    env_src_path = Path(file_info["train_env_file_path"])
    if env_src_path.exists():
        text += f"环境源码：{env_src_path}\n\n"
        text += env_src_path.read_text(encoding="utf-8")
        text += "\n\n#########################################################################\n\n"

    log_time = datetime.now()
    formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
    demo_file_name = os.path.basename(file_info["demo_file_path"])[:-3]
    log_file_name = demo_file_name + "【" + formatted_log_time + "】"

    log_file_dic_path = log_file_all / log_file_name
    log_file_dic_path.mkdir(parents=True, exist_ok=True)

    log_file_path = log_file_dic_path / f"{log_file_name}.txt"

    with open(log_file_path, "w", encoding="utf-8") as file:
        file.write(text)

    for ii in range(len(fig_all)):
        fig = fig_all[ii]
        fig_name = fig_name_all[ii]
        fig_path = log_file_dic_path / f"{fig_name}.png"
        fig.savefig(fig_path)


if __name__ == "__main__":
    main()
