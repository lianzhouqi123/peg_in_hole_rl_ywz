import os
import sys
import time
import csv
import torch
import inspect
import numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"
LOG_ROOT = PROJECT_ROOT / "log"

torch.set_float32_matmul_precision('high')

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu"
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path

# ==========================================
# 导入全新的全并行 GPU/Warp 模块
# ==========================================
from developsuit.envs.pibot_rl.env4_warp_low_rdm import Env4Warp as Env
from developsuit.DRL_utils.NN.nn1 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.PPO.Policy import PPO
from developsuit.DRL_utils.Buffer.buffer2 import PPOBufferWarp
from developsuit.DRL_utils.runner.runner_env1_warp import run_ppo_training
from testfile.plot_reward import plot_reward


run_mode = "train"
# run_mode = "test"

# 路径设置 (建议新建一个专门存 warp 结果的文件夹)
save_file = RESULT_ROOT / "warp_train_1" / "317"
load_file_train = None
# load_file_train = RESULT_ROOT / "warp_train_1" / "411"
load_name = None
# load_name = "_best"
# env_load_path = RESULT_ROOT / "demo_grasp_stock_left" / "state_pre_put_5cm.npz"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_base_stock_rdm_1e5.pt"

show_mode = "no_show"  # 强烈建议并行训练时关闭渲染以获取极限速度

log_file_all = LOG_ROOT / "warp_train"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 统一超参数配置 =================
# 【核心修改 1】：设置并行环境数量 (根据你的显存大小调整，通常 24G 显存可以开到 128~256 甚至更多)
config = {
    # 【激进提升】：显存够的话，拉满到 256 或 512。越多越稳定！
    'num_envs': 2048,

    'obs_dim': None,
    'action_dim': None,
    'action_max': None,
    'hidden_dim': 256,

    # 【微调】：覆盖 1/4 的完整轨迹，更有利于建立长期因果关系
    'num_steps': 512, 
    'step_max': 500,

    # Buffer 总量: 2048 * 128 = 262,144
    'ppo_epoch': 3, # 稍微多压榨一下这庞大的数据
    'mini_batch_size': 131072,  # 262144 / 32768 = 8 个 batch，共更新 8*4=32 次

    # 学习率保持平稳
    'actor_lr': 1e-4,
    'critic_lr': 3e-4,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'min_lr': 3e-5,
    'entropy_coef': 1e-3,
    'target_kl': 0.02,

    # 因为 num_steps 变小了，相当于单个 Episode 变短了，所以总回合数要相应拉长
    'max_episodes': 600,
    'save_freq': 10000,
    'save_dir': save_file,
    'env_load_path': env_load_path,
    
    'sensor_alpha': 0.45,
    'ctrl_alpha': 0.12,

    'if_vise_open_rdm': False,
    'if_vise_base_rdm': True,
    'vise_base_pos_range': np.array([[-0.01, 0.01], [-0.01, 0.01], [-5 /180 * np.pi, 5 /180 * np.pi]]),
    "noise_v_linear": 0.01,
    "noise_v_angular": 0.05, # 初始化时，添加的速度噪音

    'obs_noise_range': 0.001,  # 注入正负 2 毫米的最大视觉标定误差
    'camera_jitter_pos': 0.0001,  # 每步都施加
    'obs_ori_noise_range': 0.01,
    'camera_jitter_ori': 0.001,

    'wrench_noise_std': np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    'wrench_drift_range': np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    'max_delay_steps': 2,
}

def main():
    save_file.mkdir(parents=True, exist_ok=True)

    # ================= 2. 实例化对象 =================
    print(f"正在初始化 Warp 环境，并行数量: {config.get('num_envs')}...")
    env = Env(num_envs=config.get('num_envs'), show_mode=show_mode, config=config)

    config['obs_dim'] = env.obs_dim
    config['action_dim'] = env.action_dim
    config['action_range'] = env.action_range

    action_min, action_max = env.action_range
    action_scale = (action_max - action_min) / 2.0
    action_bias = (action_max + action_min) / 2.0

    print(f"动作放缩 Scale: {action_scale[0]} ...")
    print(f"动作偏置 Bias: {action_bias[0]} ...")

    # 1. 实例化网络
    actor = ActorNetwork(state_dim=config['obs_dim'], action_dim=config['action_dim'], hidden_dim=config['hidden_dim'],
                         action_scale=action_scale, action_bias=action_bias)
    critic = PPOValueNetwork(state_dim=config['obs_dim'], hidden_dim=config['hidden_dim'])

    # ==========================================
    # 【终极算力释放】：使用 torch.compile 编译网络
    # mode="reduce-overhead" 专门用于减少小模型的 Python 发射开销
    # ==========================================

    # 2. 实例化算法 (保持不变，把编译后的网络传进去)
    policy = PPO(
        actor=actor,
        critic=critic,
        actor_lr=config['actor_lr'],
        critic_lr=config['critic_lr'],
        ppo_epoch=config['ppo_epoch'],
        mini_batch_size=config['mini_batch_size'],
        entropy_coef=config['entropy_coef'],
        target_kl=config['target_kl'],
        device=device
    )

    if run_mode == "train":
        try:
            policy.load_net(load_file_train, name=load_name)
            print(f"✅ 成功加载测试模型: {load_file_train}/actor{load_name if load_name else ''}.pth")
        except Exception as e:
            print(f"❌ 加载初始模型失败: {e},不进行导入操作")
        
    print("正在使用 Triton 编译器融合神经网络算子，请稍候...")
    policy.actor = torch.compile(policy.actor)
    policy.critic = torch.compile(policy.critic)

    # 【核心对接】：实例化全新的 3D 张量并行 Buffer
    buffer = PPOBufferWarp(
        num_steps=config['num_steps'],
        num_envs=config['num_envs'],
        obs_dim=config['obs_dim'],
        critic_obs_dim=config['obs_dim'],
        action_dim=config['action_dim']
    )

    # ================= 3. 执行模式 =================
    if run_mode == "train":
        print(f"========== 开始 Warp 训练模式 (设备: {device}) ==========")

        # 调用基于全张量的 Runner
        reward_list, train_info = run_ppo_training(env=env, ppo=policy, buffer=buffer, config=config)

        ###########################################################
        # 存模型
        policy.save_net(save_file)
        print(f"训练完成，最终模型已保存至: {save_file}")
        with open(save_file / "reward.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(reward_list)

        ##########################################################
        # 画图
        fig_all = []
        fig_name_all = []

        try:
            fig = plot_reward(save_file, if_save=False, show_mode="no_show")
            fig_all.append(fig)
            fig_name_all.append("rewards")
        except Exception as e:
            print(f"画图失败，可能是没有安装 matplotlib 或后端不支持: {e}")

        ##########################################################
        # 生成日志
        file_info = {
            "demo_file_path": __file__,
            "train_env_file_path": inspect.getfile(Env),
            "network_file_path": inspect.getfile(ActorNetwork),
            "policy_file_path": inspect.getfile(PPO),
            "Buffer_file_path": inspect.getfile(PPOBufferWarp),
            "runner_file_path": inspect.getfile(run_ppo_training),
            "init_model_file_path": load_file_train,
            "save_file_path": save_file,
        }

        log_train(file_info, train_info, fig_all, fig_name_all)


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

    with open(log_file_path, 'w', encoding='utf-8') as file:
        file.write(text)

    for ii in range(len(fig_all)):
        fig = fig_all[ii]
        fig_name = fig_name_all[ii]
        fig_path = log_file_dic_path / f"{fig_name}.png"
        fig.savefig(fig_path)


if __name__ == '__main__':
    main()
