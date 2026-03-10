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
        # [num_envs] 维的累加器
        self.R = torch.zeros(num_envs, dtype=torch.float32, device=device)

        # 将统计量全部声明为 GPU 上的标量 Tensor
        self.running_mean = torch.tensor(0.0, dtype=torch.float32, device=device)
        self.running_var = torch.tensor(1.0, dtype=torch.float32, device=device)
        self.count = torch.tensor(1e-4, dtype=torch.float32, device=device)

        # 将环境数量也作为张量存入 GPU，避免每次计算时与 CPU 数字做类型转换
        self.batch_count = torch.tensor(num_envs, dtype=torch.float32, device=device)

    def __call__(self, reward):
        # 衰减累加折扣回报
        self.R = self.gamma * self.R + reward

        # 在 GPU 上计算均值和方差，绝对不要加 .item() !
        batch_mean = self.R.mean()
        batch_var = self.R.var(unbiased=False)

        # 全部使用 Tensor 在 CUDA Core 内完成计算
        delta = batch_mean - self.running_mean
        tot_count = self.count + self.batch_count

        self.running_mean = self.running_mean + delta * self.batch_count / tot_count

        m_a = self.running_var * self.count
        m_b = batch_var * self.batch_count
        M2 = m_a + m_b + (delta ** 2) * self.count * self.batch_count / tot_count

        self.running_var = M2 / tot_count
        self.count = tot_count

        # 返回放缩后的 Reward 张量 (使用 torch.sqrt 而不是 np.sqrt)
        return reward / (torch.sqrt(self.running_var) + 1e-8)

    def reset(self, done_mask):
        """当某些环境 done 时，重置对应的折扣累加项"""
        # done_mask 本身就是 GPU 张量，直接原位清零，无通信开销
        self.R[done_mask] = 0.0

    def get_para(self):
        """
        对齐单环境的参数获取接口，供日志打印。
        注意：此处使用了 .item() 获取具体数值，但因为它只在训练结束或打印日志时调用，
        不在高频 step 循环中，因此不会影响并行采样速度。
        """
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
    # 强烈建议将 num_steps 设置为与 env.step_max 相同（例如 500）
    num_steps = config.get('num_steps', env.step_max)
    gamma = config.get('gamma', 0.99)
    gae_lambda = config.get('gae_lambda', 0.95)
    min_lr = config.get('min_lr', 1e-5)

    save_dir = config.get('save_dir', './result/ppo_train_warp/')
    save_freq = config.get('save_freq', 50)

    # 【新增】：从 config 中获取环境加载路径
    env_load_path = config.get('env_load_path')

    num_envs = env.num_envs

    os.makedirs(save_dir, exist_ok=True)
    print(f"开始 Warp 并行 PPO 训练，环境数: {num_envs}，运行在设备: {device}")

    start_time_sec = time.time()

    # 实例化并行的 Reward Scaler
    reward_scal = BatchedRewardScaling(num_envs=num_envs, gamma=gamma)

    # ==========================================
    # 全局初始化 (对接加载状态与域随机化)
    # ==========================================
    if env_load_path:
        env.load_environment_state(env_load_path)
        env.reset(if_reset_data=True, if_vise_rdm=True)
    else:
        env.reset(if_reset_data=False, if_vise_rdm=True)

    obs = env.get_observation()

    reward_list = []
    success_list = []
    pos_err_list = []
    force_list = []

    for episode in range(1, max_episodes + 1):
        ppo.prep_rollout()
        t0 = time.time()

        current_episode_reward = torch.zeros(num_envs, dtype=torch.float32, device=device)

        # ==========================================
        # 【新增】：在 GPU 上分配 4 个死因计数器
        # 索引对应: [成功, IK失败, 掉落死亡, 步数超时]
        # ==========================================
        reset_counts = torch.zeros(4, dtype=torch.long, device=device)

        # 1. 在 for step 循环外，新增 4 个临时列表，用于存放纯 GPU 张量
        step_reward_list = []
        step_success_list = []
        step_pos_err_list = []
        step_force_list = []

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
                # ==========================================
                # 【新增】：用纯 GPU 张量位运算，统计各类死因
                # ==========================================
                # 超时判定：如果 done 了，但不是成功、IK失败、掉落，那就是熬到了最大步数
                timeout_mask = done & ~info['is_success'] & ~info['ik_fail'] & ~info['drop_fail']

                # 原位累加计数 (绝对不调用 .item() 阻塞 GPU)
                reset_counts[0] += info['is_success'][done].sum()
                reset_counts[1] += info['ik_fail'][done].sum()
                reset_counts[2] += info['drop_fail'][done].sum()
                reset_counts[3] += timeout_mask[done].sum()

                # --- 提取其他日志数据 (保持你原来的代码) ---
                step_reward_list.append(current_episode_reward[done].clone())
                step_success_list.append(info['is_success'][done].clone())
                step_pos_err_list.append(info['pos_err'][done].clone())
                step_force_list.append(info['force_norm'][done].clone())

                current_episode_reward[done] = 0.0
                reward_scal.reset(done)

                if env_load_path:
                    env.reset(if_reset_data=True, if_vise_rdm=True, env_mask=done)
                else:
                    env.reset(if_reset_data=False, if_vise_rdm=True, env_mask=done)

                next_obs = env.get_observation()

            obs = next_obs

            # ==========================================
            # 【终极同步消除】：64 步走完后，一次性打包回传 CPU！
            # 将整个循环中收集的张量碎片拼成一个大张量，只进行一次数据回传
            # ==========================================
            if step_reward_list:
                reward_list.extend(torch.cat(step_reward_list).cpu().tolist())
                success_list.extend(torch.cat(step_success_list).cpu().tolist())
                pos_err_list.extend(torch.cat(step_pos_err_list).cpu().tolist())
                force_list.extend(torch.cat(step_force_list).cpu().tolist())

        # ==========================================
        # 5. 走完全部步数，计算 GAE 和 Returns
        # ==========================================
        next_value_t = ppo.get_values(obs)
        buffer.compute_returns_and_advantages(next_value=next_value_t, gamma=gamma, gae_lambda=gae_lambda)

        # ==========================================
        # 6. PPO 网络更新
        # ==========================================
        ppo.prep_training()
        value_losses, policy_losses = ppo.train(buffer)
        buffer.clear()

        ppo.lr_decay(episode, max_episodes, min_lr=min_lr)

        # ==========================================
        # 7. 【核心删除】：去掉了这里的全局 env.reset()！
        # ==========================================
        # 让环境保留当前的状态，直接无缝进入下一个 Episode 继续跑！
        # 只有在内部 step 中触发了 done 的个别环境才会被 Auto-Reset。

        # 记录日志等操作
        counts_cpu = reset_counts.cpu().numpy()
        t_cost = time.time() - t0
        log_training_progress(episode, max_episodes, t_cost, start_time_sec,
                              reward_list, value_losses, policy_losses,
                              success_list, pos_err_list, force_list, counts_cpu)

        # 保存模型
        if episode % save_freq == 0 or episode == max_episodes:
            ppo.save_net(save_dir, name=f"_{episode}")
            with open(os.path.join(save_dir, 'reward.csv'), 'w', newline='') as f:
                csv.writer(f).writerow(reward_list)

    # ==========================================
    # 训练结束，计算总耗时并生成 train_info
    # ==========================================
    end_time_sec = time.time()
    t_all = end_time_sec - start_time_sec
    hours, remainder = divmod(t_all, 3600)
    minutes, seconds = divmod(remainder, 60)

    train_info = f"共训练{max_episodes}个循环，总训练时间：{hours:.0f}h:{minutes:.0f}m:{seconds:.0f}s\n"
    train_info += f"总采样帧数: {max_episodes * num_steps * num_envs}\n"

    # 【新增】：提取并打印 Reward Scaler 参数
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
    avg_reward = np.mean(reward_list[-50:]) if len(reward_list) > 0 else 0.0
    v_loss = np.mean(value_losses) if len(value_losses) > 0 else 0.0
    p_loss = np.mean(policy_losses) if len(policy_losses) > 0 else 0.0

    success_rate = np.mean(success_list[-50:]) * 100.0 if len(success_list) > 0 else 0.0
    avg_pos_err = np.mean(pos_err_list[-50:]) if len(pos_err_list) > 0 else 0.0
    avg_force = np.mean(force_list[-50:]) if len(force_list) > 0 else 0.0

    # ==========================================
    # 计算当前 Batch 的死亡原因占比
    # ==========================================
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

    # 格式化剩余时间，去掉微秒部分让显示更干净
    rem_time_str = str(datetime.timedelta(seconds=int(remaining_sec)))

    # ==========================================
    # 【修改】：将 ETA 和剩余时间加回打印面板
    # ==========================================
    print(f"[{current_time_str}] Epi {episode}/{max_episodes} | "
          f"Time: {t_cost:.2f}s | ETA: {eta_str} (剩余 {rem_time_str}) | "
          f"Rwd: {avg_reward:.1f} | 成功率: {success_rate:.1f}% | "
          f"{reason_str} | "
          f"位差: {avg_pos_err:.4f}m | 力: {avg_force:.1f}N | "
          f"P_loss: {p_loss:.4f}")
