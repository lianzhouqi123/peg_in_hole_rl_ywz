import os
import time
import datetime
import csv
import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BatchedRewardScaling:
    """
    专门为 GPU 并行环境定制的 Reward Scaling 工具。
    全张量运算，彻底消灭 .item() 造成的隐式 CPU-GPU 拷贝与同步阻塞。
    """

    def __init__(self, num_envs, gamma=0.99):
        self.gamma = gamma
        self.R = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.running_mean = torch.tensor(0.0, dtype=torch.float32, device=device)
        self.running_var = torch.tensor(1.0, dtype=torch.float32, device=device)
        self.count = torch.tensor(1e-4, dtype=torch.float32, device=device)
        self.batch_count = torch.tensor(num_envs, dtype=torch.float32, device=device)

    def __call__(self, reward):
        self.R = self.gamma * self.R + reward
        batch_mean = self.R.mean()
        batch_var = self.R.var(unbiased=False)

        delta = batch_mean - self.running_mean
        tot_count = self.count + self.batch_count

        self.running_mean = self.running_mean + delta * self.batch_count / tot_count

        m_a = self.running_var * self.count
        m_b = batch_var * self.batch_count
        M2 = m_a + m_b + (delta ** 2) * self.count * self.batch_count / tot_count

        self.running_var = M2 / tot_count
        self.count = tot_count

        return reward / (torch.sqrt(self.running_var) + 1e-8)

    def reset(self, done_mask):
        self.R[done_mask] = 0.0

    def get_para(self):
        return [
            self.count.item(),
            self.running_mean.item(),
            torch.sqrt(self.running_var).item()
        ]


def run_ppo_training(env, ppo, buffer, config):
    """
    核心训练循环函数 (Warp 并行 GPU 版本)
    """
    max_episodes = config.get('max_episodes', 2000)
    num_steps = config.get('num_steps', env.step_max)
    gamma = config.get('gamma', 0.99)
    gae_lambda = config.get('gae_lambda', 0.95)
    min_lr = config.get('min_lr', 1e-5)

    save_dir = config.get('save_dir', './result/ppo_train_warp/')
    save_freq = config.get('save_freq', 50)
    env_load_path = config.get('env_load_path')

    num_envs = env.num_envs

    os.makedirs(save_dir, exist_ok=True)
    print(f"开始 Warp 并行 PPO 训练，环境数: {num_envs}，运行在设备: {device}")

    start_time_sec = time.time()

    reward_scal = BatchedRewardScaling(num_envs=num_envs, gamma=gamma)

    if env_load_path:
        env.load_environment_state(env_load_path)
        env.reset(if_reset_data=True, if_vise_rdm=False)
    else:
        env.reset(if_reset_data=False, if_vise_rdm=False)

    obs = env.get_observation()

    # 全局日志列表（现在每个元素只代表一个 Epoch 的全局均值）
    reward_list = []
    success_list = []
    pos_err_list = []
    force_list = []

    for episode in range(1, max_episodes + 1):
        ppo.prep_rollout()
        t0 = time.time()

        current_episode_reward = torch.zeros(num_envs, dtype=torch.float32, device=device)
        reset_counts = torch.zeros(4, dtype=torch.long, device=device)

        # ==========================================
        # 临时列表：收集当前这 1 个 Epoch 内所有 done 的环境数据
        # ==========================================
        epoch_done_rewards = []
        epoch_done_success = []
        epoch_done_pos_err = []
        epoch_done_force = []

        for step in range(num_steps):
            real_action_t, log_prob_t, z_t = ppo.get_actions(obs)
            value_t = ppo.get_values(obs)

            next_obs, reward, done, info = env.step(real_action_t)
            scaled_reward = reward_scal(reward)

            buffer.insert(
                obs=obs, critic_obs=obs, action=real_action_t,
                log_prob=log_prob_t, z=z_t, value=value_t, reward=scaled_reward, done=done
            )

            current_episode_reward += reward

            if done.any():
                timeout_mask = done & ~info['is_success'] & ~info['ik_fail'] & ~info['drop_fail']

                reset_counts[0] += info['is_success'][done].sum()
                reset_counts[1] += info['ik_fail'][done].sum()
                reset_counts[2] += info['drop_fail'][done].sum()
                reset_counts[3] += timeout_mask[done].sum()

                # 将当前完成的数据拉回 CPU，追加到当前 Epoch 的临时列表中
                epoch_done_rewards.extend(current_episode_reward[done].cpu().tolist())
                epoch_done_success.extend(info['is_success'][done].cpu().tolist())
                epoch_done_pos_err.extend(info['pos_err'][done].cpu().tolist())
                epoch_done_force.extend(info['force_norm'][done].cpu().tolist())

                current_episode_reward[done] = 0.0
                reward_scal.reset(done)

                if env_load_path:
                    env.reset(if_reset_data=True, if_vise_rdm=True, env_mask=done)
                else:
                    env.reset(if_reset_data=False, if_vise_rdm=True, env_mask=done)

                next_obs = env.get_observation()

            obs = next_obs
            
        # ---------------- 物理步进循环彻底结束 ----------------

        # ==========================================
        # 归纳本 Epoch 的平均值，并存入全局列表（一次只存 1 个数！）
        # ==========================================
        if len(epoch_done_rewards) > 0:
            reward_list.append(float(np.mean(epoch_done_rewards)))
            success_list.append(float(np.mean(epoch_done_success)))
            pos_err_list.append(float(np.mean(epoch_done_pos_err)))
            force_list.append(float(np.mean(epoch_done_force)))
        else:
            # 如果极端情况下这 64 步里连 1 个环境都没完成，就沿用上一次的记录
            reward_list.append(reward_list[-1] if len(reward_list) > 0 else 0.0)
            success_list.append(success_list[-1] if len(success_list) > 0 else 0.0)
            pos_err_list.append(pos_err_list[-1] if len(pos_err_list) > 0 else 0.0)
            force_list.append(force_list[-1] if len(force_list) > 0 else 0.0)

        # 走完全部步数，计算 GAE 和 Returns
        next_value_t = ppo.get_values(obs)
        buffer.compute_returns_and_advantages(next_value=next_value_t, gamma=gamma, gae_lambda=gae_lambda)

        # PPO 网络更新
        ppo.prep_training()
        value_losses, policy_losses = ppo.train(buffer)
        buffer.clear()

        ppo.lr_decay(episode, max_episodes, min_lr=min_lr)

        # 记录日志
        counts_cpu = reset_counts.cpu().numpy()
        t_cost = time.time() - t0
        log_training_progress(episode, max_episodes, t_cost, start_time_sec,
                              reward_list, value_losses, policy_losses,
                              success_list, pos_err_list, force_list, counts_cpu)

        # 保存模型
        if episode % save_freq == 0:
            ppo.save_net(save_dir, name=f"_{episode}")
            with open(os.path.join(save_dir, 'reward.csv'), 'w', newline='') as f:
                csv.writer(f).writerow(reward_list)

    end_time_sec = time.time()
    t_all = end_time_sec - start_time_sec
    hours, remainder = divmod(t_all, 3600)
    minutes, seconds = divmod(remainder, 60)

    train_info = f"共训练{max_episodes}个循环，总训练时间：{hours:.0f}h:{minutes:.0f}m:{seconds:.0f}s\n"
    train_info += f"总采样帧数: {max_episodes * num_steps * num_envs}\n"

    r_scal_para = reward_scal.get_para()
    train_info += f"reward_scale_parameter: n = {int(r_scal_para[0])}, m = {r_scal_para[1]:.4f}, s = {r_scal_para[2]:.4f}\n"

    print("\n================== 训练总结 ==================")
    print(train_info)
    print("==============================================")

    return reward_list, train_info


def log_training_progress(episode, max_episodes, t_cost, train_start_time,
                          reward_list, value_losses, policy_losses,
                          success_list, pos_err_list, force_list, counts_cpu):
    """处理打印和日志记录"""
    # ==========================================
    # 因为全局列表现在每个元素就是全局均值，打印时可以选择看最近 50 个 Epoch 的滑动平均，
    # 也可以直接看最新一个 Epoch 的数据。这里取近期滑动平均以观察稳定趋势。
    # ==========================================
    avg_reward = np.mean(reward_list[-50:]) if len(reward_list) > 0 else 0.0
    v_loss = np.mean(value_losses) if len(value_losses) > 0 else 0.0
    p_loss = np.mean(policy_losses) if len(policy_losses) > 0 else 0.0

    success_rate = np.mean(success_list[-50:]) * 100.0 if len(success_list) > 0 else 0.0
    avg_pos_err = np.mean(pos_err_list[-50:]) if len(pos_err_list) > 0 else 0.0
    avg_force = np.mean(force_list[-50:]) if len(force_list) > 0 else 0.0

    total_resets = np.sum(counts_cpu)
    if total_resets > 0:
        p_succ = counts_cpu[0] / total_resets * 100
        p_ik = counts_cpu[1] / total_resets * 100
        p_drop = counts_cpu[2] / total_resets * 100
        p_time = counts_cpu[3] / total_resets * 100
        reason_str = f"重置:[成{p_succ:.0f}% IK{p_ik:.0f}% 掉{p_drop:.0f}% 时{p_time:.0f}%]"
    else:
        reason_str = "重置:[无]"

    current_time_dt = datetime.datetime.now()
    current_time_str = current_time_dt.strftime("%H:%M:%S")

    elapsed_sec = time.time() - train_start_time
    avg_time_per_epi = elapsed_sec / episode
    remaining_sec = avg_time_per_epi * (max_episodes - episode)

    eta_dt = current_time_dt + datetime.timedelta(seconds=remaining_sec)
    eta_str = eta_dt.strftime("%H:%M:%S")

    rem_time_str = str(datetime.timedelta(seconds=int(remaining_sec)))

    print(f"[{current_time_str}] Epi {episode}/{max_episodes} | "
          f"Time: {t_cost:.2f}s | ETA: {eta_str} (剩余 {rem_time_str}) | "
          f"Rwd: {avg_reward:.1f} | 成功率: {success_rate:.1f}% | "
          f"{reason_str} | "
          f"位差: {avg_pos_err:.4f}m | 力: {avg_force:.1f}N | "
          f"P_loss: {p_loss:.4f}")