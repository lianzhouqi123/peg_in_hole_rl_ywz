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

import torch._dynamo
torch._dynamo.disable()

# ==========================================
# 🌟 导入 RLPD 专属残差训练链路
# ==========================================
from developsuit.envs.pibot_fc.env_fc_tcnhf1_rlpd import Env
from developsuit.envs.pibot_fc.env_warp_fc_tcnhf1 import Env as WarpEvalEnv
from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.NN.TCN_nn2_res_rlpd import ResidualSACActor, EnsembleSACCritic, load_residual_models
from developsuit.DRL_utils.PPO.Policy import PPO
from developsuit.DRL_utils.RLPD.Policy import RLPD
from developsuit.DRL_utils.Buffer.buffer_tcn_rlpd import RLPDReplayBufferWarp
from developsuit.DRL_utils.runner.runner_tcn_res_rlpd import run_sac_residual_training, collect_pseudo_labels

from testfile.plot_reward import plot_reward


run_mode = "train"
# run_mode = "test"

# 路径设置
save_file = RESULT_ROOT / "dm_rlpd_res_train" / "101"
load_file_train = None
load_file_test = RESULT_ROOT / "dm_rlpd_res_train" / "101"
load_name = "_best"
ppo_pretrain_file = RESULT_ROOT / "warp_train_fc" / "104" / "actor_best.pth"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_FC_1e5.pt"

show_mode = "no_show"
# show_mode = "show"

# 测试选项
test_episodes = 20
deterministic_test = True
done_stop = False
done_sleep = True
show_first_episode_wrench_plot = False # 假定你有这个全局变量

log_file_all = LOG_ROOT / "dm_sac_residual_train"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_VISE_BASE_POS_RANGE = np.array(
    [[-0.03, 0.03], [-0.03, 0.03], [-10 / 180 * np.pi, 10 / 180 * np.pi]],
    dtype=np.float32,
)
# EVAL_VISE_BASE_POS_RANGE = np.array(
#     [[-0.01, 0.01], [-0.01, 0.01], [-5 / 180 * np.pi, 5 / 180 * np.pi]],
#     dtype=np.float32,
# )

EVAL_VISE_BASE_POS_RANGE = np.array(
    [[-0.03, 0.03], [-0.03, 0.03], [-10 / 180 * np.pi, 10 / 180 * np.pi]],
    dtype=np.float32,
)


def build_env_config(base_config, profile):
    env_config = dict(base_config)

    if profile == "train":
        env_config["vise_base_pos_range"] = np.array(base_config["train_vise_base_pos_range"], copy=True)
        env_config["obs_noise_range"] = float(base_config["train_obs_noise_range"])
    elif profile == "eval":
        env_config["vise_base_pos_range"] = np.array(base_config["eval_vise_base_pos_range"], copy=True)
        env_config["obs_noise_range"] = float(base_config["eval_obs_noise_range"])
    else:
        raise ValueError(f"未知环境配置 profile: {profile}")

    return env_config

# ================= 1. 统一超参数配置 =================
config = {
    "num_envs": 1,

    "history_len": 5,
    "kin_obs_dim": None,
    "force_obs_dim": None,
    "single_obs_dim": None,
    "full_single_obs_dim": None,
    "action_dim": None,
    "hidden_dim": 256,

    # 🌟 RLPD 残差动作安全锁
    "res_action_ratio": 0.4,
    "res_pose_action_ratio": 0.4,
    "res_k_action_ratio": 0.03,
    "l2_reg_coef": 0.01,
    "pose_l2_reg_coef": 0.01,
    "k_l2_reg_coef": 0.2,
    'step_max': 200,
    'step_max_warp': 200,

    # 🌟 RLPD 核心参数
    "max_episodes": 200,
    "num_steps": 200,        
    "capacity": 50000,       
    "batch_size": 256,       
    "num_updates": 20,
    "warmup_prior_updates": 10,
    "online_warmup_steps": 1000,
    "actor_lr": 5e-5,
    "critic_lr": 2e-4,
    "alpha_lr": 3e-4,
    "gamma": 0.98,           
    "tau": 0.005,
    "num_critics": 5,
    
    # 🌟 伪标签收集目标
    "target_success_episodes": 50,
    "pseudo_label_min_episode_steps": 70,
    "pseudo_label_max_episode_steps": 199,
    "pseudo_label_filename": "pseudo_labels_hard_70_199.pt",
    "online_demo_update_enabled": False,
    "online_demo_print_freq": 5,
    "online_demo_min_improvement_steps": 10,

    "save_freq": 5000,
    "save_dir": save_file,
    "env_load_path": env_load_path,
    "if_reset_data": env_load_path is not None,

    "warp_eval_enabled": True,
    "warp_eval_freq": 20,
    "warp_eval_start_episode": 1,
    "warp_eval_episodes": 1000,
    "warp_eval_num_envs": 1000,
    "warp_eval_deterministic": True,
    "warp_eval_min_success_rate": 0.0,

    'sensor_alpha': 0.11,
    'ctrl_alpha': 0.12,
    'admittance_dt': 0.01,
    'rl_dt': 0.05,

    'if_vise_open_rdm': False,
    "vise_open_dis": 0.005,
    'if_vise_base_rdm': True,
    'train_vise_base_pos_range': TRAIN_VISE_BASE_POS_RANGE,
    'eval_vise_base_pos_range': EVAL_VISE_BASE_POS_RANGE,
    'vise_base_pos_range': np.array(TRAIN_VISE_BASE_POS_RANGE, copy=True),
    "noise_v_linear": 0.0,
    "noise_v_angular": 0.0, 

    'train_obs_noise_range': 0.01,
    'eval_obs_noise_range': 0.01,
    'obs_noise_range': None,
    'camera_jitter_pos': 0.0001,  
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

def main():
    save_file.mkdir(parents=True, exist_ok=True)
    env_profile = "train" if run_mode == "train" else "eval"
    env_config = build_env_config(config, env_profile)

    # ================= 2. 实例化对象 =================
    print(f"正在初始化残差 RLPD 环境，并行数量: {env_config.get('num_envs')}...")
    env = Env(show_mode=show_mode, config=env_config)
    warp_eval_env = None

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
    res_pose_action_scale = base_action_scale[:6] * config["res_pose_action_ratio"]
    res_k_action_scale = base_action_scale[6:12] * config["res_k_action_ratio"]

    print(f"动作放缩 Scale: {base_action_scale[0]} ...")
    print(f"动作偏置 Bias: {base_action_bias[0]} ...")
    print(f"残差动作 Scale: {res_action_scale[0]} ...")
    print(f"残差位姿 Scale: {res_pose_action_scale[0]} ...")
    print(f"残差刚度 Scale: {res_k_action_scale[0]} ...")

    actor = ResidualSACActor(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
        base_action_scale=base_action_scale,
        base_action_bias=base_action_bias,
        res_action_scale=res_action_scale,
        res_pose_action_scale=res_pose_action_scale,
        res_k_action_scale=res_k_action_scale,
    )

    base_policy = None
    if run_mode == "train":
        base_actor = ActorNetwork(
            kin_dim=config["kin_obs_dim"],
            force_dim=config["force_obs_dim"],
            action_dim=config["action_dim"],
            history_len=config["history_len"],
            hidden_dim=config["hidden_dim"],
            action_scale=base_action_scale,
            action_bias=base_action_bias,
        )
        base_critic = PPOValueNetwork(
            kin_dim=config["kin_obs_dim"],
            force_dim=config["force_obs_dim"],
            history_len=config["history_len"],
            hidden_dim=config["hidden_dim"],
        )
        base_policy = PPO(
            actor=base_actor,
            critic=base_critic,
            actor_lr=0.0,
            critic_lr=0.0,
            ppo_epoch=1,
            mini_batch_size=1,
            device=device,
            use_compile=False,
        )
    
    # 🌟 修改点 1：实例化 RLPD 专用的 Ensemble 多头 Critic
    critic = EnsembleSACCritic(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
        num_critics=config["num_critics"]  # RLPD 标准防爆多头数量
    )

    if run_mode == "train":
        if not ppo_pretrain_file.exists():
            raise FileNotFoundError(f"找不到预训练 Base 模型: {ppo_pretrain_file}")

        base_policy.load_net(ppo_pretrain_file.parent, name="_best")
        base_policy.prep_rollout()

        actor, critic = load_residual_models(
            actor,
            critic,
            model_path=ppo_pretrain_file,
            mode="pretrain",
            device=device,
        )

    # 🌟 修改点 2：实例化 RLPD 算法类
    policy = RLPD(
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
        l2_reg_coef=config["l2_reg_coef"],
        pose_l2_reg_coef=config["pose_l2_reg_coef"],
        k_l2_reg_coef=config["k_l2_reg_coef"],
        use_compile=False,
    )

    # 🌟 修改点 3：建立双池 (Online Buffer + Prior Buffer)
    online_buffer = RLPDReplayBufferWarp(
        capacity=config["capacity"],
        obs_shape=config["obs_shape"],
        action_dim=config["action_dim"],
    )
    
    prior_buffer = RLPDReplayBufferWarp(
        capacity=50000, 
        obs_shape=config["obs_shape"],
        action_dim=config["action_dim"],
    )

    if config["env_load_path"]:
        env.load_environment_state(config["env_load_path"])

    if run_mode == "train" and config.get("warp_eval_enabled", False):
        warp_eval_num_envs = max(1, int(config.get("warp_eval_num_envs", config.get("warp_eval_episodes", 512))))
        warp_eval_config = build_env_config(config, "eval")
        warp_eval_config["num_envs"] = warp_eval_num_envs
        warp_eval_config["step_max"] = int(config.get("step_max_warp", config.get("step_max", 200)))

        print(f"正在初始化 Warp 评估环境，并行数量: {warp_eval_num_envs}...")
        warp_eval_env = WarpEvalEnv(num_envs=warp_eval_num_envs, show_mode="no_show", config=warp_eval_config)
        if warp_eval_config.get("env_load_path"):
            warp_eval_env.load_environment_state(warp_eval_config["env_load_path"])

    # ================= 3. 执行模式 =================
    if run_mode == "train":
        print(f"========== 开始 RLPD 残差训练模式 (设备: {device}) ==========")

        # 🌟 修改点 4：自动加载或现场收集伪标签数据
        pseudo_label_path = save_file / config.get("pseudo_label_filename", "pseudo_labels.pt")
        if pseudo_label_path.exists():
            print(f"检测到已存在的先验伪标签数据，直接加载入 Prior Buffer...")
            prior_buffer.load_data(pseudo_label_path)
        else:
            print(f"未检测到伪标签，启动【伪标签自主挖掘管线】...")
            collect_pseudo_labels(
                env=env,
                base_policy=base_policy,
                prior_buffer=prior_buffer,
                config=config,
                target_success_episodes=config.get("target_success_episodes", 50)
            )

        # 🌟 修改点 5：传参给升级版的 runner
        reward_list, train_info = run_sac_residual_training(
            env=env,
            sac=policy,
            online_buffer=online_buffer,
            prior_buffer=prior_buffer,
            config=config,
            warp_eval_env=warp_eval_env,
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
            "warp_eval_env_file_path": inspect.getfile(WarpEvalEnv),
            "network_file_path": inspect.getfile(ResidualSACActor),
            "policy_file_path": inspect.getfile(RLPD),
            "Buffer_file_path": inspect.getfile(RLPDReplayBufferWarp),
            "runner_file_path": inspect.getfile(run_sac_residual_training),
            "init_model_file_path": ppo_pretrain_file,
            "resume_model_file_path": load_file_train,
            "save_file_path": save_file,
        }

        log_train(file_info, train_info, fig_all, fig_name_all)
        
    elif run_mode == "test":
        print(f"========== 开始 RLPD 残差测试模式 (设备: {device}) ==========")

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
            max_steps = env.step_max if hasattr(env, "step_max") else config.get("num_steps", 200)

            print(f"env.xpose: {env.xpose}, env.qvel: {env.arm_qvel}")
            print(f"\n--- 开始残差测试回合 {episode}/{test_episodes} ---")

            for step in range(max_steps):
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).view(
                    1, config["history_len"], config["single_obs_dim"]
                )
                # 依然复用 policy.get_actions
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
