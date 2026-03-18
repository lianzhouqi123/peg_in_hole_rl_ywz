import os
import time
import datetime
import csv
import numpy as np
import torch
from developsuit.DRL_utils.utils.MeadStd import RewardScaling

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_ppo_training(env, ppo, buffer, config):
    max_episodes = config.get('max_episodes', 200)
    num_steps = config.get('num_steps', 2048)
    gamma = config.get('gamma', 0.99)
    gae_lambda = config.get('gae_lambda', 0.95)
    min_lr = config.get('min_lr', 1e-5)
    reward_stop_n = config.get('reward_stop_n', 1e7)
    save_dir = config.get('save_dir', './result/ppo_train_default/')
    save_freq = config.get('save_freq', 50)
    env_load_path = config.get('env_load_path')

    os.makedirs(save_dir, exist_ok=True)
    print(f"开始 PPO 训练，运行在设备: {device}")

    start_time_sec = time.time()

    reward_scal = RewardScaling(shape=(1,), gamma=gamma, stop_update_n=reward_stop_n)

    env.load_environment_state(env_load_path)
    env.reset(if_reset_data=True, if_vise_rdm=True)
    obs = env.get_observation()

    reward_list = []
    current_episode_reward = 0.0

    for episode in range(1, max_episodes + 1):
        ppo.prep_rollout()
        t0 = time.time()

        for step in range(num_steps):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)

            # 【关键流转】: 这里的 z_t 是纯高斯采样出来的变量，用于后续插入 Buffer
            real_action_t, log_prob_t, z_t = ppo.get_actions(obs_tensor)
            value_t = ppo.get_values(obs_tensor)

            action_np = real_action_t.cpu().numpy().squeeze()
            next_obs, reward, done, info = env.step(action_np)
            time_limit = info.get('time_limit', False)
            time_limit_value = None
            if time_limit:
                next_obs_tensor = torch.tensor(next_obs, dtype=torch.float32, device=device)
                time_limit_value = ppo.get_values(next_obs_tensor).detach().cpu().item()

            scaled_reward = reward_scal(np.array([reward], dtype=np.float32))[0]

            buffer.insert(
                obs=obs_tensor,
                critic_obs=obs_tensor,
                action=real_action_t,
                log_prob=log_prob_t,
                z=z_t,  # 准确无误地将 z_t 塞进 buffer
                value=value_t,
                reward=scaled_reward,
                done=done,
                time_limit=time_limit,
                time_limit_value=time_limit_value
            )

            obs = next_obs
            current_episode_reward += reward

            if done:
                reward_list.append(current_episode_reward)
                current_episode_reward = 0.0
                reward_scal.reset()
                env.reset(if_reset_data=True, if_vise_rdm=True)
                obs = env.get_observation()

        # 步数跑满后，计算 next_value
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
        next_value_t = ppo.get_values(obs_tensor)
        next_value_np = next_value_t.cpu().item()

        buffer.compute_returns_and_advantages(next_value=next_value_np, gamma=gamma, gae_lambda=gae_lambda)

        ppo.prep_training()
        value_losses, policy_losses = ppo.train(buffer)

        buffer.clear()
        ppo.lr_decay(episode, max_episodes, min_lr=min_lr)

        t_cost = time.time() - t0
        log_training_progress(episode, max_episodes, t_cost, start_time_sec, reward_list, value_losses, policy_losses)

        if episode % save_freq == 0:
            ppo.save_net(save_dir, name=f"_{episode}")
            with open(os.path.join(save_dir, 'reward.csv'), 'w', newline='') as f:
                csv.writer(f).writerow(reward_list)

    # 总结信息
    t_all = time.time() - start_time_sec
    hours, remainder = divmod(t_all, 3600)
    minutes, seconds = divmod(remainder, 60)

    train_info = f"共训练{max_episodes}个循环，总训练时间：{hours:.0f}h:{minutes:.0f}m:{seconds:.0f}s\n"
    r_scal_para = reward_scal.get_para()
    train_info += f"reward_scale_parameter: n = {int(r_scal_para[0])}, m = {r_scal_para[1]:.4f}, s = {r_scal_para[2]:.4f}\n"

    print("\n================== 训练总结 ==================")
    print(train_info)

    return reward_list, train_info


def log_training_progress(episode, max_episodes, t_cost, train_start_time, reward_list, value_losses, policy_losses):
    avg_reward = np.mean(reward_list[-10:]) if len(reward_list) > 0 else 0.0
    v_loss = np.mean(value_losses) if len(value_losses) > 0 else 0.0
    p_loss = np.mean(policy_losses) if len(policy_losses) > 0 else 0.0

    current_time_dt = datetime.datetime.now()
    elapsed_sec = time.time() - train_start_time
    avg_time_per_epi = elapsed_sec / episode
    remaining_sec = avg_time_per_epi * (max_episodes - episode)

    eta_dt = current_time_dt + datetime.timedelta(seconds=remaining_sec)
    print(f"[{current_time_dt.strftime('%H:%M:%S')}] Epi {episode}/{max_episodes} | "
          f"Epi_Time: {t_cost:.2f}s | ETA: {eta_dt.strftime('%H:%M:%S')} | "
          f"Avg Rwd: {avg_reward:.2f} | V_loss: {v_loss:.4f} | P_loss: {p_loss:.4f}")
