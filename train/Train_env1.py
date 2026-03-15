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


# 导入你新写的模块
from developsuit.envs.pibot_rl.env1 import Env1 as Env  # 请根据你的实际类名调整
from developsuit.DRL_utils.NN.nn1 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.PPO.Policy import PPO
from developsuit.DRL_utils.Buffer.buffer1 import PPOBuffer
from developsuit.DRL_utils.runner.runner_env1 import run_ppo_training
from testfile.plot_reward import plot_reward


run_mode = "train"
run_mode = "test"

# 路径设置
save_file = RESULT_ROOT / "1" / "102"
load_file_test = RESULT_ROOT / "warp_train_1" / "109"
# load_file_test = RESULT_ROOT / "warp_train_1" / "201"
load_epi_test = None
# load_epi_test = 400
# env_load_path = RESULT_ROOT / "demo_grasp_stock_left" / "state_pre_put_5cm.npz"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_1e4.pt"

show_mode = "show"
# show_mode = "no_show"

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = False
# done_stop = True
done_sleep = True

log_file_all = "../log/1/"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 统一超参数配置 =================
config = {
    'obs_dim': None,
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
    'save_dir': save_file,
    'env_load_path': env_load_path,

    'if_vise_open_rdm': False,
    'if_vise_base_rdm': False,
    'vise_base_pos_range': np.array([[-0.02, 0.02], [-0.02, 0.02]]),
    "noise_v_linear": 0.01,
    "noise_v_angular": 0.05, # 初始化时，添加的速度噪音 
}

def main():
    # ================= 2. 实例化对象 =================
    # 初始化环境 (注意：请确保 Env 实例化符合你现在的封装，这里默认用你传参的方式)
    env = Env(show_mode=show_mode, config=config)

    # 从 config 中读取维度，如果你想从 env 中直接读取，可以替换为 env.obs_dim 等
    config['obs_dim'] = env.obs_dim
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
    actor = ActorNetwork(state_dim=config['obs_dim'], action_dim=config['action_dim'], hidden_dim=config['hidden_dim'],
                         action_scale=action_scale, action_bias=action_bias)
    critic = PPOValueNetwork(state_dim=config['obs_dim'], hidden_dim=config['hidden_dim'])

    # 实例化算法与数据池
    policy = PPO(
        actor=actor,
        critic=critic,
        actor_lr=config['actor_lr'],
        critic_lr=config['critic_lr'],
        ppo_epoch=config['ppo_epoch'],
        mini_batch_size=config['mini_batch_size'],
        device=device
    )

    buffer = PPOBuffer(
        num_steps=config['num_steps'],
        obs_dim=config['obs_dim'],
        critic_obs_dim=config['obs_dim'],
        action_dim=config['action_dim']
    )

    # ================= 3. 执行模式 =================
    if run_mode == "train":
        print(f"========== 开始训练模式 (设备: {device}) ==========")
        # 直接调用 runner 执行训练
        # 注意: 如果你想保留原来的 CSV 保存和画图功能，可以修改 run_ppo_training 让它 return 那些 list，然后在这里画图
        reward_list, train_info = run_ppo_training(env=env, ppo=policy, buffer=buffer, config=config)

        ###########################################################
        # 存模型

        policy.save_net(save_file)
        print(f"训练完成，最终模型已保存至: {save_file}")
        with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(reward_list)
        ##########################################################
        # 画图
        fig_all = []
        fig_name_all = []

        fig = plot_reward(save_file, if_save=False, show_mode="no_show")
        fig_name = "rewards"
        fig_all.append(fig)
        fig_name_all.append(fig_name)
        ##########################################################
        # 生成日志

        demo_file_path = __file__
        train_env_file_path = inspect.getfile(Env)
        network_file_path = inspect.getfile(ActorNetwork)
        policy_file_path = inspect.getfile(PPO)
        Buffer_file_path = inspect.getfile(PPOBuffer)
        runner_file_path = inspect.getfile(run_ppo_training)
        save_file_path = save_file

        file_info = {"demo_file_path": demo_file_path, "train_env_file_path": train_env_file_path,
                     "network_file_path": network_file_path, "policy_file_path": policy_file_path,
                     "Buffer_file_path": Buffer_file_path, "runner_file_path": runner_file_path,
                     "save_file_path": save_file_path, }

        log_train(file_info, train_info, fig_all, fig_name_all)


    elif run_mode == "test":
        print(f"========== 开始测试模式 (设备: {device}) ==========")
        try:
            if load_epi_test is None:
                policy.load_net(load_file_test)
                print(f"成功加载测试模型，路径: {load_file_test}")
            else:
                policy.load_net(load_file_test, name=f"_{load_epi_test}")
                print(f"成功加载测试模型，路径: {load_file_test}, epi={load_epi_test}")
        except Exception as e:
            print(f"加载模型失败...\n错误信息: {e}")
            return

        test_episodes = 10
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
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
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

def log_train(file_info, train_info, fig_all, fig_name_all):
    text = ""

    # 加入训练日志
    text += train_info
    text += "\n#########################################################################\n\n"

    # 加入文件路径
    text += "训练使用的文件（内容可能在后续训练中修改，文件名仅供参考）\n\n"
    for key in file_info:
        text += key + " : " + str(file_info[key]) + "\n"
    text += "\n#########################################################################\n\n"

    # 加入训练参数
    text += "训练使用的超参数\n\n"

    for key in config:
        text += key + " : " + str(config[key]) + "\n"

    text += "\n#########################################################################\n\n"

    # 日志文件名
    log_time = datetime.now()
    formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
    demo_file_name = os.path.basename(file_info["demo_file_path"])[:-3]
    log_file_name = demo_file_name + "【" + formatted_log_time + "】"

    log_file_dic_path = log_file_all + "/" + log_file_name + "/"
    if not os.path.exists(log_file_dic_path):
        os.mkdir(log_file_dic_path)

    log_file_path = log_file_dic_path + log_file_name + ".txt"

    # 写入
    with open(log_file_path, 'w') as file:
        file.write(text)

    # 存图片
    for ii in range(len(fig_all)):
        fig = fig_all[ii]
        fig_name = fig_name_all[ii]

        fig_path = log_file_dic_path + "/" + fig_name + ".png"
        fig.savefig(fig_path)

if __name__ == '__main__':
    main()
