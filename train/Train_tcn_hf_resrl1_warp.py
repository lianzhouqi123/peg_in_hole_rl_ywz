#region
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
# 🌟 导入模块 (双驾马车模式)
# ==========================================
from developsuit.envs.pibot_rl.env_warp_tcn_hf_resrl import EnvTcnHfRes as Env

# --- 基准模型 (老司机) 相关导入 ---
from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork as BaseActorNetwork

# --- 残差模型 (实习生) 相关导入 (⚠️你需要创建这些文件) ---
from developsuit.DRL_utils.NN.TCN_nn2_res_sac import SACActorNetwork, SACCriticNetwork 
from developsuit.DRL_utils.SAC.Policy import SAC
from developsuit.DRL_utils.Buffer.buffer_tcn_sac import SACReplayBufferWarp
from developsuit.DRL_utils.runner.runner_tcn_resrl_warp import run_sac_residual_training

from testfile.plot_reward import plot_reward
#endregion


run_mode = "train"
# run_mode = "test"

# 🌟 路径设置
# 存放新训练的 SAC 残差模型的地方
save_file = RESULT_ROOT / "warp_train_sac_resrl" / "102"
# ⚠️ 极其重要：指向你那个拥有 93% 成功率的 PPO 基准模型文件夹
base_model_path = RESULT_ROOT / "warp_train_tcn" / "1002" 
load_name = "_best"

env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_base_stock_rdm_1e5.pt"

show_mode = "no_show" 

log_file_all = LOG_ROOT / "warp_train_tcn_resrl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 统一超参数配置 (SAC 专属) =================
config = {
    'num_envs': 2048,

    # 🌟 时序与非对称观测结构     
    'history_len': 5,          # 5 步历史视野 (50ms)
    'kin_obs_dim': None,
    'force_obs_dim': None,
    'base_obs_dim': None,      # teacher 单帧维度：18 = 12维运动学直通 + 6维力觉
    'full_single_obs_dim': None,
    'res_single_obs_dim': None, # residual 单帧维度：24 = 6维速度 + 6维力觉 + 12维归一化 base_action
    'base_action_dim': None,
    'res_action_dim': None,
    'base_action_range': None,
    'res_action_max': None,
    'hidden_dim': 256,

    'num_steps': 120,            # 每次收集的步数
    'step_max': 120,

    # 🌟 SAC 核心超参数
    'buffer_capacity': 2000000,  # [修复] 扩容至 200 万！保证能装下至少 8 个回合的历史数据
    'batch_size': 4096,          
    'num_updates': 200,          

    'actor_lr': 3e-4,
    'critic_lr': 3e-4,
    'alpha_lr': 3e-4,            
    'gamma': 0.99,               # [优化] 放眼全局，避免短视
    'tau': 0.005,

    'max_episodes': 300,
    'save_freq': 10000,
    'save_dir': save_file,
    'env_load_path': env_load_path,

    # "pibot_file_name": "pibot_left.xml",
    "pibot_file_name": "pibot_left_2.xml",
    
    'sensor_alpha': 0.11,
    'ctrl_alpha': 0.12,
    'admittance_dt': 0.01,
    'rl_dt': 0.05,

    'if_vise_open_rdm': False,
    'if_vise_base_rdm': True,
    'vise_base_pos_range': np.array([[-0.01, 0.01], [-0.01, 0.01], [-5 /180 * np.pi, 5 /180 * np.pi]]),
    "noise_v_linear": 0.01,
    "noise_v_angular": 0.05,

    # 🌟 模拟真机鸿沟：为了逼迫残差网络出手，可以稍微放大这里的标定误差
    'obs_noise_range': 0.003,    
    'camera_jitter_pos': 0.0001,  
    'obs_ori_noise_range': 0.02,
    'camera_jitter_ori': 0.001,

    'wrench_noise_std': np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    'wrench_drift_range': np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    'max_delay_steps': 1,
}


class FrozenTeacherActor:
    """只保留 teacher actor 的轻量推理包装，避免走完整 PPO 链路。"""

    def __init__(self, actor, device, use_compile=True):
        self.actor = actor
        self.device = device
        self.use_compile = use_compile
        self._forward_impl = self._deterministic_forward

    def load_net(self, save_file, name=None):
        save_dir = Path(save_file)
        actor_path = save_dir / "actor.pth" if name is None else save_dir / f"actor{name}.pth"
        actor_state_dict = torch.load(actor_path, map_location=self.device, weights_only=True)
        actor_state_dict = {k.replace("_orig_mod.", ""): v for k, v in actor_state_dict.items()}
        self.actor.load_state_dict(actor_state_dict)
        self.actor.eval()

        if self.use_compile:
            self._forward_impl = torch.compile(self._deterministic_forward)

    def prep_rollout(self):
        self.actor.eval()

    def _deterministic_forward(self, obs):
        # teacher 只做确定性推理，直接跳过 log_prob / z 的无用计算。
        features = self.actor.extractor(obs)
        x = self.actor.net(features)
        mean = torch.tanh(self.actor.mean_layer(x))
        return mean * self.actor.action_scale + self.actor.action_bias

    def get_actions(self, obs, deterministic=True):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        with torch.inference_mode():
            if deterministic:
                raw_actions = self._forward_impl(obs)
            else:
                raw_actions, _, _ = self.actor(obs, deterministic=False)

        actions = torch.empty_like(raw_actions)
        actions.copy_(raw_actions)
        return actions, None, None

def main():
    save_file.mkdir(parents=True, exist_ok=True)

    # ================= 2. 实例化对象 =================
    print(f"🚀 正在初始化残差 Warp 环境，并行数量: {config.get('num_envs')}...")
    env = Env(num_envs=config.get('num_envs'), show_mode=show_mode, config=config)

    config['kin_obs_dim'] = env.kin_obs_dim
    config['force_obs_dim'] = env.force_obs_dim
    config['base_single_obs_dim'] = env.base_single_obs_dim
    config['full_single_obs_dim'] = env.base_single_obs_dim
    config['res_single_obs_dim'] = env.res_single_obs_dim
    config['base_action_dim'] = env.base_action_dim
    config['base_action_range'] = env.base_action_range
    config['res_action_dim'] = env.res_action_dim
    config['res_action_max'] = env.res_action_max

    base_action_min, base_action_max = env.base_action_range
    base_action_scale = (base_action_max - base_action_min) / 2.0
    base_action_bias = (base_action_max + base_action_min) / 2.0

    # ==========================================
    # 🌟 A. 唤醒老司机 (Base Model - PPO)
    # ==========================================
    print("⏳ 正在加载 93% 胜率基准 PPO 模型...")
    base_actor = BaseActorNetwork(
        kin_dim=config['kin_obs_dim'], 
        force_dim=config['force_obs_dim'], 
        action_dim=config['base_action_dim'], 
        history_len=config['history_len'], 
        hidden_dim=config['hidden_dim'],
        action_scale=base_action_scale, 
        action_bias=base_action_bias
    )
    base_policy = FrozenTeacherActor(actor=base_actor, device=device, use_compile=True)

    try:
        base_policy.load_net(base_model_path, name=load_name)
        base_policy.prep_rollout()
        print("✅ 基准 teacher actor 加载成功并已进入确定性评估模式！")
    except Exception as e:
        print(f"❌ 致命错误：基准模型加载失败！残差学习无法进行。错误: {e}")
        return
    # ==========================================
    # 🌟 B. 雇佣新实习生 (Residual Model - SAC)
    # ==========================================
    print("⏳ 正在初始化 SAC 残差网络 (零初始化架构)...")
    sac_actor = SACActorNetwork(
        obs_dim=config['res_single_obs_dim'], 
        action_dim=config['res_action_dim'], 
        history_len=config['history_len'], 
        hidden_dim=config['hidden_dim']
    )
    sac_critic = SACCriticNetwork(
        obs_dim=config['res_single_obs_dim'], 
        action_dim=config['res_action_dim'], 
        history_len=config['history_len'], 
        hidden_dim=config['hidden_dim']
    )
    
    sac_policy = SAC(
        actor=sac_actor,
        critic=sac_critic,
        actor_lr=config['actor_lr'],
        critic_lr=config['critic_lr'],
        alpha_lr=config['alpha_lr'],
        action_dim=config['res_action_dim'],
        batch_size=config['batch_size'],
        gamma=config['gamma'],
        tau=config['tau'],
        device=device,
        use_compile=False
    )

    # 先构建 policy，再只编译在线网络；target critic 保持未编译副本，初始化更轻。
    print("⚡ 正在使用 Triton 编译器融合 SAC 在线网络算子...")
    sac_policy.actor = torch.compile(sac_policy.actor)
    sac_policy.critic = torch.compile(sac_policy.critic)

    # ==========================================
    # 🌟 C. 初始化 SAC 离线经验回放池
    # ==========================================
    buffer = SACReplayBufferWarp(
        capacity=config['buffer_capacity'],
        obs_shape=(config['history_len'], config['res_single_obs_dim']),  
        action_dim=config['res_action_dim']  
    )

    # ================= 3. 执行模式 =================
    if run_mode == "train":
        print(f"========== 开始 Warp SAC 残差训练模式 (设备: {device}) ==========")

        # 调用双网络驱动的 Runner
        reward_list, train_info = run_sac_residual_training(
            env=env, 
            sac=sac_policy, 
            base_model=base_policy, 
            buffer=buffer, 
            config=config
        )

        ###########################################################
        # 存模型
        sac_policy.save_net(save_file)
        print(f"🎉 训练完成，残差模型已保存至: {save_file}")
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
            "BaseActorNetwork_file_path": inspect.getfile(BaseActorNetwork),
            "SACActorNetwork_file_path": inspect.getfile(SACActorNetwork),
            "SAC_file_path": inspect.getfile(SAC),
            "Buffer_file_path": inspect.getfile(SACReplayBufferWarp),
            "runner_file_path": inspect.getfile(run_sac_residual_training),
            "base_model_path_file_path": base_model_path,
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
