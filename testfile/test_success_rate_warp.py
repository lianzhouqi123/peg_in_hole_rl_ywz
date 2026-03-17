import os
import sys
import time
import torch
import numpy as np
from pathlib import Path

# 路径设置 (根据你的实际项目结构调整)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"

torch.set_float32_matmul_precision('high')

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu"
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path

# ==========================================
# 导入你的 Warp 环境与网络模块
# ==========================================
from developsuit.envs.pibot_rl.env4_warp import Env4Warp as Env 
from developsuit.DRL_utils.NN.nn1 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.PPO.Policy import PPO

# ==========================================
# 🎯 核心测试参数配置
# ==========================================
# 【极速测试秘籍】：将测试总数和并行环境数设为一样！
# 这样所有测试会同时在 GPU 上跑，几秒钟就能拿到 2048 局的严谨统计结果。
TOTAL_TEST_EPISODES = 2048  # 测试总轮数
NUM_ENVS = 2048             # 并行环境数 (如果显存不够，可以调小，脚本会自动循环补齐)

load_file_test = RESULT_ROOT / "warp_train_1" / "402"  # 记得改环境编号
load_name = None
# load_name = "_best"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_1e4.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = {
    'num_envs': NUM_ENVS,
    'hidden_dim': 256,
    'env_load_path': env_load_path,
    
    # 环境随机化配置 (务必与训练时保持一致，以验证真正的鲁棒性)
    'step_max': 500,
    
    'if_vise_open_rdm': False,
    'if_vise_base_rdm': True,
    'vise_base_pos_range': np.array([[-0.02, 0.02], [-0.02, 0.02]]),
    "noise_v_linear": 0.01,
    "noise_v_angular": 0.05, 
    'obs_noise_range': 0.005,  # 注入正负 5 毫米的视觉标定误差
    'wrench_noise_std': np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    'wrench_drift_range': np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    'max_delay_steps': 3,
}

def main():
    print(f"========== 🚀 开始极速并行测试模式 (设备: {device}) ==========")
    print(f"目标测试总数: {TOTAL_TEST_EPISODES} 局 | 当前并行容量: {NUM_ENVS} 局/批")
    
    # 1. 实例化环境
    env = Env(num_envs=NUM_ENVS, show_mode="no_show", config=config)
    env.load_environment_state(config['env_load_path'])

    # 2. 动作空间放缩设置
    # 注意：Warp 版本的 Env 可能需要你自己从硬编码里拿，或者在 init 里暴露出来
    # 这里假设和你的 dm_control 版本一致
    action_min = np.array([-0.05] * 6 + [100.0] * 6, dtype=np.float32)
    action_max = np.array([0.05] * 6 + [300.0] * 6, dtype=np.float32)
    action_scale = (action_max - action_min) / 2.0
    action_bias = (action_max + action_min) / 2.0

    # 3. 实例化网络与策略
    obs_dim = env.obs_dim  # 18 * 5 历史堆叠
    action_dim = env.action_dim
    
    actor = ActorNetwork(state_dim=obs_dim, action_dim=action_dim, hidden_dim=config['hidden_dim'],
                         action_scale=action_scale, action_bias=action_bias).to(device)
    critic = PPOValueNetwork(state_dim=obs_dim, hidden_dim=config['hidden_dim']).to(device)

    # 我们只需要前向推理，所以 lr 等参数随便填，不影响测试
    policy = PPO(actor=actor, critic=critic, actor_lr=0, critic_lr=0, ppo_epoch=1, mini_batch_size=1, device=device)

    # 4. 加载权重
    try:
        policy.load_net(load_file_test, name=load_name)
        print(f"✅ 成功加载测试模型: {load_file_test}/actor{load_name if load_name else ''}.pth")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    # 设置为评估模式
    policy.prep_rollout()

    # ==========================================
    # 🎮 并行测试主循环
    # ==========================================
    # 全局重置所有环境
    env.reset(if_reset_data=True, 
              if_vise_open_rdm=config['if_vise_open_rdm'], 
              if_vise_base_rdm=config['if_vise_base_rdm'])
    obs = env.get_observation()

    completed_episodes = 0
    total_successes = 0
    step_count = 0
    
    start_time = time.time()

    # 只要还没测够数量，就一直跑
    while completed_episodes < TOTAL_TEST_EPISODES:
        # 1. 极速推理 (直接输入 GPU Tensor，输出 GPU Tensor，零 CPU 开销)
        # 注意：测试时必须使用 deterministic=True (取均值而非采样)
        actions, _, _ = policy.get_actions(obs, deterministic=True)

        # 2. 环境步进
        next_obs, reward, done, info = env.step(actions, if_change_k=True)

        step_count += 1

        # 3. 处理有环境结束的情况
        if done.any():
            # 获取死亡环境的掩码
            done_mask = done.bool()
            
            # 统计这一步中有多少个环境结束了
            just_finished = done_mask.sum().item()
            
            # 统计这些结束的环境中，有多少是成功的
            just_success = info['is_success'][done_mask].sum().item()

            # 累加到总成绩单 (防止超过测试总数，做个严格截断)
            valid_new_episodes = min(just_finished, TOTAL_TEST_EPISODES - completed_episodes)
            
            # 【修复】：如果发生截断，等比例缩减成功数，防止超过 100%
            if just_finished > valid_new_episodes:
                valid_successes = int(round(just_success * (valid_new_episodes / just_finished)))
            else:
                valid_successes = just_success

            completed_episodes += valid_new_episodes
            total_successes += valid_successes

            current_sr = (total_successes / completed_episodes) * 100
            print(f"[{completed_episodes:04d}/{TOTAL_TEST_EPISODES}] 局已测完 | 新增成功: {valid_successes}/{valid_new_episodes} | 当前成功率: {current_sr:.2f}%")

            if completed_episodes >= TOTAL_TEST_EPISODES:
                break

            # 4. 【局部重置】：只重置那些已经结束的环境，没结束的继续跑！
            env.reset(if_reset_data=True, 
                      if_vise_open_rdm=config['if_vise_open_rdm'], 
                      if_vise_base_rdm=config['if_vise_base_rdm'], 
                      env_mask=done_mask)
            
            # 重置后需要重新获取最新的整体观测
            next_obs = env.get_observation()

        obs = next_obs

    # ==========================================
    # 📊 输出最终报告
    # ==========================================
    elapsed_time = time.time() - start_time
    final_success_rate = (total_successes / TOTAL_TEST_EPISODES) * 100

    print("\n" + "="*60)
    print("🏆 测试任务圆满结束！")
    print(f"⏱️  总耗时: {elapsed_time:.2f} 秒")
    print(f"🔁 总物理步数: {step_count} 步")
    print(f"🎯 最终成功率: {final_success_rate:.2f}% ({total_successes}/{TOTAL_TEST_EPISODES})")
    print("="*60 + "\n")

if __name__ == '__main__':
    # 强制不分配过多 CPU 线程，Warp 全在 GPU 上跑
    torch.set_num_threads(1) 
    main()