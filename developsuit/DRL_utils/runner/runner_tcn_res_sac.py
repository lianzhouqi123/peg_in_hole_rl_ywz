import os
import time
import datetime
import csv
import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 兼容 dm_control 的 RewardScaling
# 自动处理 Numpy/Tensor 转换，支持单环境与并行环境
# ==========================================
class BatchedRewardScaling:
    def __init__(self, num_envs, gamma=0.99):
        self.gamma = gamma
        self.R = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.running_mean = torch.tensor(0.0, dtype=torch.float32, device=device)
        self.running_var = torch.tensor(1.0, dtype=torch.float32, device=device)
        self.count = torch.tensor(1e-4, dtype=torch.float32, device=device)
        self.batch_count = torch.tensor(num_envs, dtype=torch.float32, device=device)

    def __call__(self, reward):
        if not isinstance(reward, torch.Tensor):
            reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
            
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
        if not isinstance(done_mask, torch.Tensor):
            done_mask = torch.as_tensor(done_mask, dtype=torch.bool, device=device)
        self.R[done_mask] = 0.0

    def get_para(self):
        return [self.count.item(), self.running_mean.item(), torch.sqrt(self.running_var).item()]

# ==========================================
# 提取 dm_control info 字典的工具函数
# ==========================================
def parse_info(info, num_envs):
    """鲁棒地从 dm_control 的 info 中提取死因，支持单环境和 VecEnv 的 List[Dict]"""
    if isinstance(info, (list, tuple)):
        time_limit = torch.tensor([i.get('time_limit', False) for i in info], dtype=torch.bool, device=device)
        is_success = torch.tensor([i.get('is_success', False) for i in info], dtype=torch.bool, device=device)
        ik_fail = torch.tensor([i.get('ik_fail', False) for i in info], dtype=torch.bool, device=device)
        drop_fail = torch.tensor([i.get('drop_fail', False) for i in info], dtype=torch.bool, device=device)
        pos_err = torch.tensor([i.get('pos_err', 0.0) for i in info], dtype=torch.float32, device=device)
    else:
        # 单一环境字典广播
        time_limit = torch.full((num_envs,), info.get('time_limit', False), dtype=torch.bool, device=device)
        is_success = torch.full((num_envs,), info.get('is_success', False), dtype=torch.bool, device=device)
        ik_fail = torch.full((num_envs,), info.get('ik_fail', False), dtype=torch.bool, device=device)
        drop_fail = torch.full((num_envs,), info.get('drop_fail', False), dtype=torch.bool, device=device)
        pos_err = torch.full((num_envs,), info.get('pos_err', 0.0), dtype=torch.float32, device=device)
        
    return time_limit, is_success, ik_fail, drop_fail, pos_err

def ensure_env_batch(value, dtype, num_envs):
    """把标量/单环境返回统一规整成长度为 num_envs 的 1D Tensor。"""
    tensor = torch.as_tensor(value, dtype=dtype, device=device)
    if tensor.ndim == 0:
        tensor = tensor.unsqueeze(0)
    return tensor.reshape(num_envs)

def evaluate_policy_on_warp(sac, eval_env, config):
    """使用 Warp 并行环境评估当前残差策略的真实成功率。"""
    total_eval_episodes = int(config.get('warp_eval_episodes', 512))
    deterministic = config.get('warp_eval_deterministic', True)
    if_change_k = config.get('warp_eval_if_change_k', True)
    if_reset_data = config.get('if_reset_data', bool(config.get('env_load_path')))
    if_vise_open_rdm = config.get('if_vise_open_rdm', False)
    if_vise_base_rdm = config.get('if_vise_base_rdm', False)

    eval_num_envs = getattr(eval_env, 'num_envs', 1)
    history_len = getattr(eval_env, 'history_len', config['history_len'])
    single_obs_dim = getattr(eval_env, 'single_obs_dim', config.get('full_single_obs_dim', 18))
    total_batches = int(np.ceil(total_eval_episodes / eval_num_envs))

    total_successes = 0
    total_fail_reasons = {
        'ik_fail': 0,
        'drop_fail': 0,
        'runaway_fail': 0,
        'timeout_fail': 0,
    }
    completed_episodes = 0

    sac.prep_rollout()

    with torch.inference_mode():
        for _ in range(total_batches):
            batch_target = min(eval_num_envs, total_eval_episodes - completed_episodes)
            eval_mask = torch.zeros(eval_num_envs, dtype=torch.bool, device=device)
            eval_mask[:batch_target] = True
            retired_mask = torch.zeros(eval_num_envs, dtype=torch.bool, device=device)
            batch_successes = 0

            eval_env.reset(
                if_reset_data=if_reset_data,
                if_vise_open_rdm=if_vise_open_rdm,
                if_vise_base_rdm=if_vise_base_rdm,
            )
            flat_obs = eval_env.get_observation()
            obs = flat_obs.view(eval_num_envs, history_len, single_obs_dim)

            while not torch.all(retired_mask[eval_mask]):
                actions = sac.get_actions(obs, deterministic=deterministic)
                flat_next_obs, _, done, info = eval_env.step(actions, if_change_k=if_change_k)
                next_obs = flat_next_obs.view(eval_num_envs, history_len, single_obs_dim)

                done_mask = done.bool()
                new_done_mask = done_mask & eval_mask & (~retired_mask)

                if new_done_mask.any():
                    newly_finished = int(new_done_mask.sum().item())
                    newly_success = int(info['is_success'][new_done_mask].sum().item())
                    batch_successes += newly_success

                    ik_fail_count = int(info['ik_fail'][new_done_mask].sum().item())
                    drop_fail_count = int(info['drop_fail'][new_done_mask].sum().item())
                    runaway_fail_count = int(
                        info.get(
                            'runaway_fail',
                            torch.zeros_like(done_mask, dtype=torch.bool, device=device),
                        )[new_done_mask].sum().item()
                    )
                    timeout_fail_count = newly_finished - newly_success - ik_fail_count - drop_fail_count - runaway_fail_count

                    total_fail_reasons['ik_fail'] += ik_fail_count
                    total_fail_reasons['drop_fail'] += drop_fail_count
                    total_fail_reasons['runaway_fail'] += runaway_fail_count
                    total_fail_reasons['timeout_fail'] += timeout_fail_count

                    retired_mask |= new_done_mask

                    eval_env.reset(
                        if_reset_data=if_reset_data,
                        if_vise_open_rdm=if_vise_open_rdm,
                        if_vise_base_rdm=if_vise_base_rdm,
                        env_mask=new_done_mask,
                    )
                    flat_next_obs = eval_env.get_observation()
                    next_obs = flat_next_obs.view(eval_num_envs, history_len, single_obs_dim)

                obs = next_obs

            completed_episodes += batch_target
            total_successes += batch_successes

    success_rate = total_successes / max(total_eval_episodes, 1)
    return success_rate, total_successes, total_fail_reasons

# ==========================================
# 🌟 全新 dm_control 残差 SAC Runner
# ==========================================
def run_sac_residual_training(env, sac, buffer, config, warp_eval_env=None):
    """
    注意: 不再需要传入 base_model，因为它已经内嵌在 sac.actor 中并被冻结！
    """
    max_episodes = config.get('max_episodes', 2000)
    num_steps = config.get('num_steps', getattr(env, 'step_max', 200))
    gamma = config.get('gamma', 0.99)
    save_dir = config.get('save_dir', './result/dm_sac_residual_train/')
    save_freq = config.get('save_freq', 50)
    if_reset_data = config.get('if_reset_data', bool(config.get('env_load_path')))
    if_vise_open_rdm = config.get('if_vise_open_rdm', False)
    if_vise_base_rdm = config.get('if_vise_base_rdm', False)
    
    # SAC 专属超参数：决定每跑完一个 Episode，从经验池抽多少次 Batch 更新
    num_updates_per_episode = config.get('num_updates', 200)

    # 观测维度配置
    history_len = config['history_len']
    # 你的统一提取器接受全观测输入
    full_single_obs_dim = config.get('full_single_obs_dim', 18)

    # dm_control 兼容：检测环境数量
    num_envs = getattr(env, 'num_envs', 1)
    os.makedirs(save_dir, exist_ok=True)
    print(f"🚀 开始 dm_control 并行 SAC 残差训练，环境数: {num_envs}，运行在设备: {device}")

    def reset_env():
        env.reset(
            if_reset_data=if_reset_data,
            if_vise_open_rdm=if_vise_open_rdm,
            if_vise_base_rdm=if_vise_base_rdm,
        )

    start_time_sec = time.time()
    reward_scal = BatchedRewardScaling(num_envs=num_envs, gamma=gamma)

    reward_list = []
    best_warp_success_rate = -1.0
    warp_eval_enabled = config.get('warp_eval_enabled', True)
    warp_eval_freq = max(1, int(config.get('warp_eval_freq', 10)))
    warp_eval_start_episode = max(1, int(config.get('warp_eval_start_episode', 1)))
    warp_eval_min_success_rate = float(config.get('warp_eval_min_success_rate', 0.0))
    warp_eval_episodes = int(config.get('warp_eval_episodes', 512))

    # 1. 初始化 dm_control 环境 (获取 Numpy array)
    reset_env()
    obs = env.get_observation()

    for episode in range(1, max_episodes + 1):
        sac.prep_rollout()
        t0 = time.time()

        current_episode_reward = torch.zeros(num_envs, dtype=torch.float32, device=device)
        reset_counts = torch.zeros(4, dtype=torch.long, device=device)

        epoch_done_reward_sum = torch.tensor(0.0, device=device)
        epoch_done_pos_err_sum = torch.tensor(0.0, device=device)
        epoch_done_count = torch.tensor(0, dtype=torch.long, device=device)
 
        for step in range(num_steps):
            # ==========================================
            # 🌟 2. 观测：Numpy -> Tensor -> Reshape 时序
            # ==========================================
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
            # 处理单环境维度缺失的情况
            if obs_tensor.dim() == 1:
                obs_tensor = obs_tensor.unsqueeze(0)
            obs_seq = obs_tensor.reshape(num_envs, history_len, full_single_obs_dim)

            # ==========================================
            # 🌟 3. 决策：SAC 内部自动融合 Base + Res
            # ==========================================
            # 传入完整观测，actor 会输出相加后的 total_action
            total_action = sac.get_actions(obs_seq, deterministic=False)
            
            # 转回 Numpy 供 dm_control 使用
            action_np = total_action.cpu().numpy()
            if num_envs == 1:
                action_np = action_np.squeeze(0)

            # ==========================================
            # 🌟 4. 物理环境执行 (CPU)
            # ==========================================
            # dm_control env 接收 total_action 即可，无需知道是组合出来的
            next_obs, reward, done, info = env.step(action_np)

            # 解析结果并上 GPU
            next_obs_tensor = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            if next_obs_tensor.dim() == 1:
                next_obs_tensor = next_obs_tensor.unsqueeze(0)
            next_obs_seq = next_obs_tensor.reshape(num_envs, history_len, full_single_obs_dim)

            reward_tensor = ensure_env_batch(reward, torch.float32, num_envs)
            done_tensor = ensure_env_batch(done, torch.bool, num_envs)
            
            time_limit, is_success, ik_fail, drop_fail, pos_err = parse_info(info, num_envs)
            scaled_reward = reward_scal(reward_tensor)

            # ==========================================
            # 🌟 5. 存入 Off-Policy 经验回放池
            # ==========================================
            terminated = done_tensor & (~time_limit)
            buffer.push(
                obs=obs_seq,
                action=total_action,  # 保存总动作，供 Critic 评估
                reward=scaled_reward,
                next_obs=next_obs_seq,
                done=terminated
            )

            current_episode_reward += reward_tensor

            # GPU 端统计死因
            reset_counts[0] += is_success.sum()
            reset_counts[1] += ik_fail.sum()
            reset_counts[2] += drop_fail.sum()
            reset_counts[3] += time_limit.sum()

            epoch_done_reward_sum += torch.where(done_tensor, current_episode_reward, 0.0).sum()
            valid_err = torch.nan_to_num(pos_err, nan=0.0)
            epoch_done_pos_err_sum += torch.where(done_tensor, valid_err, 0.0).sum()
            epoch_done_count += done_tensor.sum()

            current_episode_reward = torch.where(done_tensor, 0.0, current_episode_reward)
            reward_scal.reset(done_tensor)

            obs = next_obs

            # dm_control 的 VectorEnv 通常具备 auto_reset，
            # 如果是自定义的单环境且 done 了，这里需要手动 env.reset()
            if num_envs == 1 and done_tensor.item():
                reset_env()
                obs = env.get_observation()

        # ==========================================
        # 🌟 6. 回合结束：集中进行 SAC 离线更新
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

        # 🌟 抽取历史池数据，高强度更新残差网络和 Critic
        sac.prep_training()
        sac.train(buffer, num_updates=num_updates_per_episode)

        log_training_progress(episode, max_episodes, time.time() - t0, start_time_sec,
                              reward_list, counts_cpu, avg_pos_err)

        should_run_warp_eval = (
            warp_eval_enabled
            and warp_eval_env is not None
            and episode >= warp_eval_start_episode
            and ((episode % warp_eval_freq == 0) or (episode == max_episodes))
        )
        if should_run_warp_eval:
            eval_start = time.time()
            warp_success_rate, warp_successes, warp_fail_reasons = evaluate_policy_on_warp(
                sac=sac,
                eval_env=warp_eval_env,
                config=config,
            )
            eval_cost = time.time() - eval_start

            print(
                f"🧪 [Warp评估] Epi {episode}/{max_episodes} | "
                f"SR: {warp_success_rate*100:.2f}% ({warp_successes}/{warp_eval_episodes}) | "
                f"IK {warp_fail_reasons['ik_fail']} | "
                f"掉落 {warp_fail_reasons['drop_fail']} | "
                f"逃逸 {warp_fail_reasons['runaway_fail']} | "
                f"超时 {warp_fail_reasons['timeout_fail']} | "
                f"Time: {eval_cost:.2f}s"
            )

            if warp_success_rate >= max(best_warp_success_rate, warp_eval_min_success_rate):
                best_warp_success_rate = warp_success_rate
                sac.save_net(save_dir, name="_best")
                print(f"🌟 [模型保存] Warp 评估成功率刷新为 {warp_success_rate*100:.2f}%，已保存至 actor_best.pth")
        elif warp_eval_enabled and warp_eval_env is None and episode == warp_eval_start_episode:
            print("⚠️ 已启用 warp_eval_enabled，但未传入 warp_eval_env，已跳过 Warp 成功率评估。")

        if episode % save_freq == 0:
            sac.save_net(save_dir, name=f"_{episode}")
            with open(os.path.join(save_dir, 'reward.csv'), 'w', newline='') as f:
                csv.writer(f).writerow(reward_list)

    train_info = "训练完成"
    if warp_eval_enabled and best_warp_success_rate >= 0.0:
        train_info += f"\nWarp best success rate: {best_warp_success_rate*100:.2f}%"

    return reward_list, train_info

def log_training_progress(episode, max_episodes, t_cost, train_start_time,
                          reward_list, counts_cpu, avg_pos_err):
    # 完美保留原本的日志打印排版格式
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
