import os, sys
import time
import csv
import torch
import numpy as np
import inspect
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
    "/usr/lib/x86_64-linux-gnu",
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path


# 导入 TCN5 版环境与网络
from developsuit.envs.pibot_rl.env_tcn5 import Env
from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.PPO.Policy import PPO

# 停下torch编译
import torch._dynamo
torch._dynamo.disable()


run_mode = "train"
run_mode = "test"

# 路径设置
load_file_test = RESULT_ROOT / "warp_train_tcn" / "501"
# load_name = None
load_name = "_best"
# env_load_path = RESULT_ROOT / "demo_grasp_stock_left" / "state_pre_put_5cm.npz"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_base_stock_rdm_1e5.pt"

show_mode = "show"
# show_mode = "no_show"

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = False
# done_stop = True
done_sleep = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 统一超参数配置 =================
config = {
    'history_len': 5,
    'obs_dim': None,
    'kin_obs_dim': None,
    'force_obs_dim': None,
    'single_obs_dim': None,
    'action_dim': None,
    'action_max': None,
    'hidden_dim': 256,

    # 采样与更新
    'num_steps': 2048,       # 每次收集 2048 步数据（约等于跑 4 次完整的 max_step=500 的回合）
    'ppo_epoch': 10,         # 【修正】标准的 PPO 经验复用次数，防止严重过拟合
    'mini_batch_size': 256,  # 【修正】增大 Batch Size，确保梯度下降方向稳定

    # 学习率与折扣因子
    'actor_lr': 1e-4,
    'critic_lr': 3e-4,
    'gamma': 0.98,           # 对于需要长期规划的插孔任务，0.98~0.99 都是合理的
    'gae_lambda': 0.95,
    'min_lr': 0.0,
    'reward_stop_n': 1e7,

    # 训练周期与保存
    'max_episodes': 3000,    # 【修正】增加训练轮数，给予网络充足的试错机会
    'save_freq': 10000,        # 【修正】每隔 100 个 episode 保存一次模型，防止意外中断
    'env_load_path': env_load_path,
    'step_max': 1000,

    'sensor_alpha': 0.45,
    'ctrl_alpha': 0.12,

    'if_vise_open_rdm': False,
    'if_vise_base_rdm': True,
    'vise_base_pos_range': np.array([[-0.01, 0.01], [-0.01, 0.01], [-5 /180 * np.pi, 5 /180 * np.pi]]),
    "noise_v_linear": 0.01,
    "noise_v_angular": 0.05, # 初始化时，添加的速度噪音

    # 'obs_noise_range': 0.002,  # 注入正负 2 毫米的最大视觉标定误差
    # 'camera_jitter_pos': 0.00025,  # 每步都施加
    # 'obs_ori_noise_range': 0.02,
    # 'camera_jitter_ori': 0.005,

    # 'wrench_noise_std': np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    # 'wrench_drift_range': np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    # 'max_delay_steps': 0,


    'obs_noise_range': 0.001,  # 注入正负 2 毫米的最大视觉标定误差
    'camera_jitter_pos': 0.0001,  # 每步都施加
    'obs_ori_noise_range': 0.01,
    'camera_jitter_ori': 0.001,

    'wrench_noise_std': np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    'wrench_drift_range': np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    'max_delay_steps': 2,
}

def main():
    # ================= 2. 实例化对象 =================
    # 初始化环境 (注意：请确保 Env 实例化符合你现在的封装，这里默认用你传参的方式)
    env = Env(show_mode=show_mode, config=config)

    # 从环境中读取 TCN 观测结构
    config['obs_dim'] = env.obs_dim
    config['kin_obs_dim'] = env.kin_obs_dim
    config['force_obs_dim'] = env.force_obs_dim
    config['single_obs_dim'] = env.single_obs_dim
    config['history_len'] = env.history_len
    config['action_dim'] = env.action_dim
    config['action_range'] = env.action_range

    # ==========================================
    # 从环境中读取 action_range，并转换为 scale 和 bias
    # scale = (max - min) / 2
    # bias  = (max + min) / 2
    # ==========================================
    action_min, action_max = env.action_range
    action_scale = (action_max - action_min) / 2.0
    action_bias = (action_max + action_min) / 2.0

    # 打印出来确认一下是否正确
    print(f"动作放缩 Scale: {action_scale}")
    print(f"动作偏置 Bias: {action_bias}")

    # 实例化网络
    actor = ActorNetwork(
        kin_dim=config['kin_obs_dim'],
        force_dim=config['force_obs_dim'],
        action_dim=config['action_dim'],
        history_len=config['history_len'],
        hidden_dim=config['hidden_dim'],
        action_scale=action_scale,
        action_bias=action_bias
    )
    critic = PPOValueNetwork(
        kin_dim=config['kin_obs_dim'],
        force_dim=config['force_obs_dim'],
        history_len=config['history_len'],
        hidden_dim=config['hidden_dim']
    )

    # 实例化算法与数据池
    policy = PPO(
        actor=actor,
        critic=critic,
        actor_lr=config['actor_lr'],
        critic_lr=config['critic_lr'],
        ppo_epoch=config['ppo_epoch'],
        mini_batch_size=config['mini_batch_size'],
        device=device,
        use_compile=False
    )

    # ================= 3. 执行模式 =================
    print(f"========== 开始测试模式 (设备: {device}) ==========")
    try:
        policy.load_net(load_file_test, name=load_name)
        print(f"✅ 成功加载测试模型: {load_file_test}/actor{load_name if load_name else ''}.pth")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    test_episodes = 20
    for episode in range(1, test_episodes + 1):
        if env_load_path:
            env.load_environment_state(env_load_path)

        env.reset(if_reset_data=True, if_vise_open_rdm=config.get('if_vise_open_rdm'), if_vise_base_rdm=config.get('if_vise_base_rdm'))
        obs = env.get_observation()
        episode_reward = 0.0
        max_steps = env.step_max if hasattr(env, 'step_max') else config.get('num_steps', 500)

        print(f"env.xpose: {env.xpose}, env.qvel: {env.arm_qvel}")

        print(f"\n--- 开始测试回合 {episode}/{test_episodes} ---")

        for step in range(max_steps):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).view(
                1, config['history_len'], config['single_obs_dim']
            )
            real_action_t, _, _ = policy.get_actions(obs_tensor, deterministic=deterministic_test)
            action_np = real_action_t.cpu().numpy().squeeze()

            # ==========================================
            # 【修改】：加入简单的 IK 计算异常保护
            # 防止由于极端网络输出导致的 IK 数学解崩溃中断测试
            # ==========================================
            try:
                next_obs, reward, done, info = env.step(action_np)

            except Exception as e:
                print(f"   [警告] 物理引擎步进异常 (可能是 IK 无解): {e}")
                done = True
                info = {'is_success': False, 'ik_fail': True, 'pos_err': 99.0, 'force_norm': 0.0, 'ori_err': 99.0}
                reward = -100.0

            current_force = info.get('force_norm', 0.0)
            current_pos_err = info.get('pos_err', 0.0)
            xwrench = info.get('xwrench', np.zeros([6]))
            k = info.get('k', np.zeros([6]))

            print(
                f"   步数: {step:03d}/{max_steps} | 位置误差: {current_pos_err:.5f} m | 接触力: {current_force:7.2f} N, Fx:{xwrench[0]:7.3f}, Fy:{xwrench[1]:7.3f}, Fz:{xwrench[2]:7.3f}, Tx:{xwrench[3]:7.3f}, Ty:{xwrench[4]:7.3f}, Tz:{xwrench[5]:7.3f}, kx:{k[0]:7.3f}, ky:{k[1]:7.3f}, kz:{k[2]:7.3f}")

            episode_reward += reward
            obs = next_obs

            if done:
                print("-" * 60)
                is_success = info.get('is_success', False)
                final_pos_err = info.get('pos_err', 0.0)
                final_ori_err = info.get('ori_err', 0.0)
                final_force_norm = info.get('force_norm', 0.0)
                if is_success:
                    print(f"✅ 回合 {episode} 成功！总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                else:
                    print(f"❌ 回合 {episode} 失败。总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                    print(
                        f"   最终状态 -> 位置误差: {final_pos_err:.4f}m, 姿态误差: {final_ori_err:.4f}rad, 接触力: {final_force_norm:.2f}N")

                if info.get('ik_fail', False):
                    print("   失败原因: 触发 IK 无解边界保护")

                if info.get('drop_fail', False):
                    print("   失败原因: 物体掉落 / 抓取力不足")

                if done_sleep:
                    time.sleep(1.0)

                if done_stop:
                    input("按 Enter 键继续下一次测试...")

                break

if __name__ == '__main__':
    main()
