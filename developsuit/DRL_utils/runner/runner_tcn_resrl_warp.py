import os
import time
import datetime
import csv
import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class BatchedRewardScaling:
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

        # 【防坍缩修复】：强行限制方差下限
        safe_var = torch.clamp(self.running_var, min=1.0)
        self.count = tot_count
        return reward / (torch.sqrt(safe_var) + 1e-8)

    def reset(self, done_mask):
        self.R[done_mask] = 0.0

    def get_para(self):
        return [self.count.item(), self.running_mean.item(), torch.sqrt(self.running_var).item()]

# ==========================================
# 🌟 全新残差 SAC Runner
# ==========================================
def run_sac_residual_training(env, sac, base_model, buffer, config):
    max_episodes = config.get('max_episodes', 2000)
    num_steps = config.get('num_steps', env.step_max)
    gamma = config.get('gamma', 0.99)
    save_dir = config.get('save_dir', './result/sac_residual_train/')
    save_freq = config.get('save_freq', 50)
    env_load_path = config.get('env_load_path')
    if_vise_open_rdm = config.get('if_vise_open_rdm')
    if_vise_base_rdm = config.get('if_vise_base_rdm')

    # 🌟 SAC 专属超参数
    # 决定每跑完一个 Episode，从经验池里抽多少次 Batch 进行更新
    num_updates_per_episode = config.get('num_updates', 200)

    # 🌟 时序拆分：非对称观测维度
    history_len = config['history_len']
    # 注意：你需要在这传入基准和残差分别的单帧维度
    full_single_obs_dim = config.get('full_single_obs_dim', 18)
    res_single_obs_dim = config.get('res_single_obs_dim', 12)

    num_envs = env.num_envs
    os.makedirs(save_dir, exist_ok=True)
    print(f"🚀 开始 Warp 并行 SAC 残差训练，环境数: {num_envs}，运行在设备: {device}")

    start_time_sec = time.time()
    reward_scal = BatchedRewardScaling(num_envs=num_envs, gamma=gamma)

    env.load_environment_state(env_load_path)
    env.reset(if_reset_data=True, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm)

    # 1. 获取初始双轨观测
    flat_full_obs = env.get_observation()
    flat_res_obs = env.get_residual_observation()

    reward_list = []
    best_avg_success_rate = 0.0
    success_rate_history = []

    # 确保基准模型（Teacher）永远处于冻结评估模式
    base_model.prep_rollout()

    for episode in range(1, max_episodes + 1):
        sac.prep_rollout()
        t0 = time.time()

        current_episode_reward = torch.zeros(num_envs, dtype=torch.float32, device=device)
        reset_counts = torch.zeros(4, dtype=torch.long, device=device)

        epoch_done_reward_sum = torch.tensor(0.0, device=device)
        epoch_done_pos_err_sum = torch.tensor(0.0, device=device)
        epoch_done_count = torch.tensor(0, dtype=torch.long, device=device)
 
        for step in range(num_steps):
            # 🌟 2. 重塑双轨 3D 序列
            full_obs_seq = flat_full_obs.reshape(num_envs, history_len, full_single_obs_dim)
            res_obs_seq = flat_res_obs.reshape(num_envs, history_len, res_single_obs_dim)

            # ==========================================
            # 🌟 双驾驶员行动阶段
            # ==========================================
            # 主驾驶 (基准网络)：上帝视角，绝对确定性输出 12 维宏观动作
            # 兼容旧 PPO 接口，只取 actions；teacher 包装内部已经使用 inference_mode。
            base_action, _, _ = base_model.get_actions(full_obs_seq, deterministic=True)
            
            # 副驾驶 (SAC 残差网络)：瞎子视角，带有探索噪声的输出 6 维微调速度
            res_action = sac.get_actions(res_obs_seq, deterministic=False)

            # ==========================================
            # 🌟 物理环境执行
            # ==========================================
            next_flat_res_obs, reward, done, info = env.step(residual_action=res_action, base_action=base_action)
            
            # 提取下一帧的主驾驶观测
            next_flat_full_obs = info['full_obs']
            next_res_obs_seq = next_flat_res_obs.reshape(num_envs, history_len, res_single_obs_dim)

            time_limit_mask = info.get('time_limit', torch.zeros_like(done, dtype=torch.bool))
            scaled_reward = reward_scal(reward)

            # ==========================================
            # 🌟 存入 Off-Policy 经验回放池
            # SAC Buffer 只需要存: (obs, action, reward, next_obs, done)
            # 注意：存的是残差观测和残差动作！
            # ==========================================
            terminated = done & (~time_limit_mask)
            buffer.push(
                obs=res_obs_seq,
                action=res_action,
                reward=scaled_reward,
                next_obs=next_res_obs_seq,
                done=terminated
            )

            current_episode_reward += reward
            timeout_mask = time_limit_mask

            # GPU 端统计死因
            reset_counts[0] += info['is_success'].sum()
            reset_counts[1] += info['ik_fail'].sum()
            reset_counts[2] += info['drop_fail'].sum()
            reset_counts[3] += timeout_mask.sum()

            epoch_done_reward_sum += torch.where(done, current_episode_reward, 0.0).sum()
            if 'pos_err' in info:
                valid_err = torch.nan_to_num(info['pos_err'], nan=0.0)
                epoch_done_pos_err_sum += torch.where(done, valid_err, 0.0).sum()
            epoch_done_count += done.sum()

            current_episode_reward = torch.where(done, 0.0, current_episode_reward)
            reward_scal.reset(done)

            # ==========================================
            # 隐式环境复位
            # ==========================================
            # 始终走 masked reset，避免 done.any() 触发 host 同步。
            env.reset(if_reset_data=True, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm, env_mask=done)
            flat_full_obs = env.get_observation()
            flat_res_obs = env.get_residual_observation()

        # ==========================================
        # 回合结束：集中进行 SAC 离线更新
        # ==========================================
        episode_stats_cpu = torch.cat([
            reset_counts.to(torch.float32),
            torch.stack([
                epoch_done_count.to(torch.float32),
                epoch_done_reward_sum,
                epoch_done_pos_err_sum
            ])
        ]).cpu()

        counts_cpu = episode_stats_cpu[:4].to(torch.long).numpy()
        count_val = int(episode_stats_cpu[4].item())
        if count_val > 0:
            avg_reward = (episode_stats_cpu[5] / count_val).item()
            avg_pos_err = (episode_stats_cpu[6] / count_val).item()
            reward_list.append(avg_reward)
        else:
            reward_list.append(reward_list[-1] if len(reward_list) > 0 else 0.0)
            avg_pos_err = float('nan')

        # 🌟 SAC 狂暴更新模式：不再需要清空 Buffer，每次从历史池子里随机捞数据更新！
        sac.prep_training()
        sac.train(buffer, num_updates=num_updates_per_episode)
        
        # SAC 不需要学习率衰减，因此去掉了 lr_decay

        log_training_progress(episode, max_episodes, time.time() - t0, start_time_sec,
                              reward_list, counts_cpu, avg_pos_err)

        total_resets = np.sum(counts_cpu)
        if total_resets > 0:
            current_success_rate = counts_cpu[0] / total_resets
            success_rate_history.append(current_success_rate)
            recent_20_rates = success_rate_history[-20:]
            
            if len(recent_20_rates) == 20:
                avg_success_rate = np.mean(recent_20_rates)
                if (episode > max_episodes / 3) and (avg_success_rate >= best_avg_success_rate) and (avg_success_rate > 0.6):
                    best_avg_success_rate = avg_success_rate
                    sac.save_net(save_dir, name="_best")
                    print(f"🌟 [模型保存] 发现新高残差胜率: {avg_success_rate*100:.1f}% (近20局)，已保存至 best_actor.pth")

        if episode % save_freq == 0:
            sac.save_net(save_dir, name=f"_{episode}")
            with open(os.path.join(save_dir, 'reward.csv'), 'w', newline='') as f:
                csv.writer(f).writerow(reward_list)

    return reward_list, "训练完成"

def log_training_progress(episode, max_episodes, t_cost, train_start_time,
                          reward_list, counts_cpu, avg_pos_err):
    # (此函数保留你原本极其完美的日志格式，不作任何改动)
    avg_reward = reward_list[-1]
    total_resets = np.sum(counts_cpu)
    if total_resets > 0:
        p_succ = counts_cpu[0] / total_resets * 100
        p_ik = counts_cpu[1] / total_resets * 100
        p_drop = counts_cpu[2] / total_resets * 100
        p_time = counts_cpu[3] / total_resets * 100
        reason_str = f"[成{p_succ:.0f}% IK{p_ik:.0f}% 掉{p_drop:.0f}% 时{p_time:.0f}%]"
    else:
        reason_str = "[无重置]"

    current_time_dt = datetime.datetime.now()
    current_time_str = current_time_dt.strftime("%H:%M:%S")

    elapsed_sec = time.time() - train_start_time
    avg_time_per_epi = elapsed_sec / episode
    remaining_sec = avg_time_per_epi * (max_episodes - episode)

    eta_dt = current_time_dt + datetime.timedelta(seconds=remaining_sec)
    eta_str = eta_dt.strftime("%H:%M:%S")
    rem_time_str = str(datetime.timedelta(seconds=int(remaining_sec)))

    pos_err_str = f"{avg_pos_err:.6f}" if not np.isnan(avg_pos_err) else "nan"

    print(f"[{current_time_str}] Epi {episode}/{max_episodes} | "
          f"Time: {t_cost:.2f}s | ETA: {eta_str} (剩余 {rem_time_str}) | "
          f"Rwd: {avg_reward:6.1f} | PosErr: {pos_err_str} | "
          f"死因:{reason_str}")
