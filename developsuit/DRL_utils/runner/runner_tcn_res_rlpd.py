import os
import time
import datetime
import csv
import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 兼容 dm_control 的 RewardScaling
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
    if isinstance(info, (list, tuple)):
        time_limit = torch.tensor([i.get('time_limit', False) for i in info], dtype=torch.bool, device=device)
        is_success = torch.tensor([i.get('is_success', False) for i in info], dtype=torch.bool, device=device)
        ik_fail = torch.tensor([i.get('ik_fail', False) for i in info], dtype=torch.bool, device=device)
        drop_fail = torch.tensor([i.get('drop_fail', False) for i in info], dtype=torch.bool, device=device)
        pos_err = torch.tensor([i.get('pos_err', 0.0) for i in info], dtype=torch.float32, device=device)
    else:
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
        'ik_fail': 0, 'drop_fail': 0, 'runaway_fail': 0, 'timeout_fail': 0,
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

            eval_env.reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm)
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
                    runaway_fail_count = int(info.get('runaway_fail', torch.zeros_like(done_mask))[new_done_mask].sum().item())
                    timeout_fail_count = newly_finished - newly_success - ik_fail_count - drop_fail_count - runaway_fail_count

                    total_fail_reasons['ik_fail'] += ik_fail_count
                    total_fail_reasons['drop_fail'] += drop_fail_count
                    total_fail_reasons['runaway_fail'] += runaway_fail_count
                    total_fail_reasons['timeout_fail'] += timeout_fail_count

                    retired_mask |= new_done_mask

                    eval_env.reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm, env_mask=new_done_mask)
                    flat_next_obs = eval_env.get_observation()
                    next_obs = flat_next_obs.view(eval_num_envs, history_len, single_obs_dim)

                obs = next_obs

            completed_episodes += batch_target
            total_successes += batch_successes

    success_rate = total_successes / max(total_eval_episodes, 1)
    return success_rate, total_successes, total_fail_reasons

# ==========================================
# 🌟 新增：RLPD 专属先验伪标签收集器 (带详细播报)
# ==========================================
def collect_pseudo_labels(env, base_policy, prior_buffer, config, target_success_episodes=50):
    print(f"\n🎯 启动伪标签收集管线，目标收集 {target_success_episodes} 局成功经验...")
    num_envs = getattr(env, 'num_envs', 1)
    history_len = config['history_len']
    full_single_obs_dim = config.get('full_single_obs_dim', 18)
    min_episode_steps = int(config.get('pseudo_label_min_episode_steps', 150))
    max_episode_steps = int(config.get('pseudo_label_max_episode_steps', 199))
    if_reset_data = config.get('if_reset_data', bool(config.get('env_load_path')))
    if_vise_open_rdm = config.get('if_vise_open_rdm', False)
    if_vise_base_rdm = config.get('if_vise_base_rdm', False)
    
    trajectories = [[] for _ in range(num_envs)]
    episode_steps = [0 for _ in range(num_envs)]
    success_collected = 0
    episodes_run = 0
    
    env.reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm)
    obs = env.get_observation()
    reward_scal = BatchedRewardScaling(num_envs=num_envs, gamma=config.get('gamma', 0.99))
    
    # 论文做法：用 base policy 的动作分布采样伪标签，而不是用未训练好的 residual policy 自采样。
    base_policy.prep_rollout()
    
    t_start = time.time()
    
    while success_collected < target_success_episodes:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
        if obs_tensor.dim() == 1: obs_tensor = obs_tensor.unsqueeze(0)
        obs_seq = obs_tensor.reshape(num_envs, history_len, full_single_obs_dim)
        
        base_action_mean, _, _ = base_policy.get_actions(obs_seq, deterministic=True)
        total_action, _, _ = base_policy.get_actions(obs_seq, deterministic=False)
        action_np = total_action.cpu().numpy()
        if num_envs == 1: action_np = action_np.squeeze(0)
        
        next_obs, reward, done, info = env.step(action_np)
        for i in range(num_envs):
            episode_steps[i] += 1
        
        next_obs_tensor = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        if next_obs_tensor.dim() == 1: next_obs_tensor = next_obs_tensor.unsqueeze(0)
        next_obs_seq = next_obs_tensor.reshape(num_envs, history_len, full_single_obs_dim)
        
        reward_tensor = ensure_env_batch(reward, torch.float32, num_envs)
        done_tensor = ensure_env_batch(done, torch.bool, num_envs)
        time_limit, is_success, ik_fail, drop_fail, pos_err = parse_info(info, num_envs)
        scaled_reward = reward_scal(reward_tensor)
        
        # RL 中真正的终止标志 (剔除超时)
        terminated = done_tensor & (~time_limit)
        
        for i in range(num_envs):
            trans = (
                obs_seq[i:i+1], 
                total_action[i:i+1], 
                scaled_reward[i:i+1], 
                next_obs_seq[i:i+1], 
                terminated[i:i+1]
            )
            trajectories[i].append(trans)
            
            if done_tensor[i]:
                episodes_run += 1
                episode_len = episode_steps[i]
                err_val = pos_err[i].item()
                
                # 优胜劣汰：只有成功的轨迹才配进入 Prior Buffer
                if is_success[i]:
                    if min_episode_steps <= episode_len <= max_episode_steps:
                        for t in trajectories[i]:
                            prior_buffer.push(*t)
                        prior_buffer.record_episode_length(episode_len)
                        success_collected += 1
                        print(
                            f"  -> ✅ [第 {episodes_run:03d} 局] 困难成功样本已收集！"
                            f"耗时: {episode_len} 步, 进度: {success_collected}/{target_success_episodes} "
                            f"(位置误差: {err_val:.4f}m, |a_res|≈{(total_action[i] - base_action_mean[i]).abs().mean().item():.4f})"
                        )
                    else:
                        if episode_len < min_episode_steps:
                            reject_reason = f"成功但不够困难 (< {min_episode_steps} 步)"
                        else:
                            reject_reason = f"成功但超出目标区间 (> {max_episode_steps} 步)"
                        print(
                            f"  -> ↩️ [第 {episodes_run:03d} 局] 成功但未入 Prior Buffer：{reject_reason}，"
                            f"本局耗时 {episode_len} 步。 (位置误差: {err_val:.4f}m)"
                        )
                else:
                    fail_reason = "超时"
                    if ik_fail[i]: fail_reason = "IK无解"
                    elif drop_fail[i]: fail_reason = "掉落"
                    print(
                        f"  -> ❌ [第 {episodes_run:03d} 局] 失败 ({fail_reason})，"
                        f"耗时 {episode_len} 步，已丢弃。 (位置误差: {err_val:.4f}m)"
                    )
                
                trajectories[i].clear()
                episode_steps[i] = 0
                
        reward_scal.reset(done_tensor)
        obs = next_obs
        
        if num_envs == 1 and done_tensor.item():
            env.reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm)
            obs = env.get_observation()
            
    t_cost = time.time() - t_start
    save_path = os.path.join(config.get('save_dir', './result/'), config.get('pseudo_label_filename', 'pseudo_labels.pt'))
    prior_buffer.save_data(save_path)
    print(f"\n🎉 伪标签收集完毕！共耗时 {t_cost:.1f} 秒，提取了 {prior_buffer.size()} 条有效动作至 {save_path}\n")
    return save_path

# ==========================================
# 🌟 RLPD 残差 SAC Runner
# ==========================================
def run_sac_residual_training(env, sac, online_buffer, prior_buffer, config, warp_eval_env=None):
    """
    🌟 核心修改：接收 online_buffer 和 prior_buffer，实现双池联训。
    """
    max_episodes = config.get('max_episodes', 2000)
    num_steps = config.get('num_steps', getattr(env, 'step_max', 200))
    gamma = config.get('gamma', 0.99)
    save_dir = config.get('save_dir', './result/dm_sac_rlpd_train/')
    save_freq = config.get('save_freq', 50)
    if_reset_data = config.get('if_reset_data', bool(config.get('env_load_path')))
    if_vise_open_rdm = config.get('if_vise_open_rdm', False)
    if_vise_base_rdm = config.get('if_vise_base_rdm', False)
    num_updates_per_episode = config.get('num_updates', 200)
    warmup_prior_updates = max(0, int(config.get('warmup_prior_updates', 0)))
    online_warmup_steps = max(0, int(config.get('online_warmup_steps', 0)))

    history_len = config['history_len']
    full_single_obs_dim = config.get('full_single_obs_dim', 18)
    num_envs = getattr(env, 'num_envs', 1)
    
    os.makedirs(save_dir, exist_ok=True)
    print(f"🚀 开始 RLPD 残差训练，环境数: {num_envs}，运行在设备: {device}")

    def reset_env():
        env.reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm)

    start_time_sec = time.time()
    reward_scal = BatchedRewardScaling(num_envs=num_envs, gamma=gamma)
    reward_list = []
    best_warp_success_rate = -1.0
    online_demo_update_enabled = bool(config.get("online_demo_update_enabled", True))
    online_demo_print_freq = max(1, int(config.get("online_demo_print_freq", 5)))
    online_demo_min_improvement_steps = max(1, int(config.get("online_demo_min_improvement_steps", 1)))
    trajectories = [[] for _ in range(num_envs)]
    episode_steps = [0 for _ in range(num_envs)]
    online_demo_accept_count = 0
    
    warp_eval_enabled = config.get('warp_eval_enabled', True)
    warp_eval_freq = max(1, int(config.get('warp_eval_freq', 10)))
    warp_eval_start_episode = max(1, int(config.get('warp_eval_start_episode', 1)))
    warp_eval_min_success_rate = float(config.get('warp_eval_min_success_rate', 0.0))
    warp_eval_episodes = int(config.get('warp_eval_episodes', 512))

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
        epoch_res_pose_abs_sum = torch.tensor(0.0, device=device)
        epoch_res_k_abs_sum = torch.tensor(0.0, device=device)
        epoch_res_all_abs_sum = torch.tensor(0.0, device=device)
        epoch_res_measure_count = torch.tensor(0, dtype=torch.long, device=device)
 
        for step in range(num_steps):
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if obs_tensor.dim() == 1: obs_tensor = obs_tensor.unsqueeze(0)
            obs_seq = obs_tensor.reshape(num_envs, history_len, full_single_obs_dim)

            total_action, action_diag = sac.get_action_diagnostics(obs_seq, deterministic=False)
            action_np = total_action.cpu().numpy()
            if num_envs == 1: action_np = action_np.squeeze(0)

            epoch_res_pose_abs_sum += action_diag["res_pose_abs_mean"]
            epoch_res_k_abs_sum += action_diag["res_k_abs_mean"]
            epoch_res_all_abs_sum += action_diag["res_all_abs_mean"]
            epoch_res_measure_count += 1

            next_obs, reward, done, info = env.step(action_np)

            next_obs_tensor = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            if next_obs_tensor.dim() == 1: next_obs_tensor = next_obs_tensor.unsqueeze(0)
            next_obs_seq = next_obs_tensor.reshape(num_envs, history_len, full_single_obs_dim)

            reward_tensor = ensure_env_batch(reward, torch.float32, num_envs)
            done_tensor = ensure_env_batch(done, torch.bool, num_envs)
            
            time_limit, is_success, ik_fail, drop_fail, pos_err = parse_info(info, num_envs)
            scaled_reward = reward_scal(reward_tensor)
            terminated = done_tensor & (~time_limit)

            for i in range(num_envs):
                trajectories[i].append(
                    (
                        obs_seq[i:i+1],
                        total_action[i:i+1],
                        scaled_reward[i:i+1],
                        next_obs_seq[i:i+1],
                        terminated[i:i+1],
                    )
                )
                episode_steps[i] += 1

            # 🌟 数据只推入在线探索池
            online_buffer.push(
                obs=obs_seq, action=total_action, reward=scaled_reward,
                next_obs=next_obs_seq, done=terminated
            )

            current_episode_reward += reward_tensor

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

            for i in range(num_envs):
                if not done_tensor[i]:
                    continue

                episode_len = episode_steps[i]
                if online_demo_update_enabled and is_success[i]:
                    median_demo_len = prior_buffer.get_episode_length_median()
                    should_promote = (
                        (median_demo_len is None)
                        or (episode_len <= (median_demo_len - online_demo_min_improvement_steps))
                    )
                    if should_promote:
                        for transition in trajectories[i]:
                            prior_buffer.push(*transition)
                        prior_buffer.record_episode_length(episode_len)
                        online_demo_accept_count += 1

                        if (online_demo_accept_count % online_demo_print_freq) == 0:
                            median_after = prior_buffer.get_episode_length_median()
                            print(
                                f"🌟 [Demo Buffer 更新] 已新增 {online_demo_accept_count} 条高质量成功轨迹，"
                                f"最新成功步数 {episode_len}，当前 Demo 中位步数 {median_after:.1f}"
                            )

                trajectories[i].clear()
                episode_steps[i] = 0

            if num_envs == 1 and done_tensor.item():
                reset_env()
                obs = env.get_observation()

        # ==========================================
        # 🌟 RLPD 更新：利用双池进行混合训练
        # ==========================================
        episode_stats_cpu = torch.cat([
            reset_counts.to(torch.float32),
            torch.stack([epoch_done_count.to(torch.float32), epoch_done_reward_sum, epoch_done_pos_err_sum])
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

        if epoch_res_measure_count.item() > 0:
            avg_res_pose = (epoch_res_pose_abs_sum / epoch_res_measure_count).item()
            avg_res_k = (epoch_res_k_abs_sum / epoch_res_measure_count).item()
            avg_res_all = (epoch_res_all_abs_sum / epoch_res_measure_count).item()
        else:
            avg_res_pose = 0.0
            avg_res_k = 0.0
            avg_res_all = 0.0

        sac.prep_training()
        if online_warmup_steps > 0 and online_buffer.size() < online_warmup_steps:
            if prior_buffer.size() >= sac.batch_size and warmup_prior_updates > 0:
                for _ in range(warmup_prior_updates):
                    sac.sac_update(prior_buffer.sample(sac.batch_size))
                print(
                    f"⏳ [Warmup] Online Buffer {online_buffer.size()}/{online_warmup_steps}，"
                    f"本轮仅用 Prior Buffer 预热 {warmup_prior_updates} 次。"
                )
            else:
                print(
                    f"⏳ [Warmup] Online Buffer {online_buffer.size()}/{online_warmup_steps}，"
                    "当前跳过联合更新。"
                )
        else:
            # 传入双池！
            sac.train(online_buffer, prior_buffer, num_updates=num_updates_per_episode)

        log_training_progress(episode, max_episodes, time.time() - t0, start_time_sec,
                              reward_list, counts_cpu, avg_pos_err, avg_res_pose, avg_res_k, avg_res_all)

        should_run_warp_eval = (
            warp_eval_enabled and warp_eval_env is not None
            and episode >= warp_eval_start_episode
            and ((episode % warp_eval_freq == 0) or (episode == max_episodes))
        )
        if should_run_warp_eval:
            eval_start = time.time()
            warp_success_rate, warp_successes, warp_fail_reasons = evaluate_policy_on_warp(sac=sac, eval_env=warp_eval_env, config=config)
            eval_cost = time.time() - eval_start

            print(f"🧪 [Warp评估] Epi {episode}/{max_episodes} | SR: {warp_success_rate*100:.2f}% ({warp_successes}/{warp_eval_episodes}) | "
                  f"IK {warp_fail_reasons['ik_fail']} | 掉落 {warp_fail_reasons['drop_fail']} | "
                  f"逃逸 {warp_fail_reasons['runaway_fail']} | 超时 {warp_fail_reasons['timeout_fail']} | Time: {eval_cost:.2f}s")

            if warp_success_rate >= max(best_warp_success_rate, warp_eval_min_success_rate):
                best_warp_success_rate = warp_success_rate
                sac.save_net(save_dir, name="_best")
                print(f"🌟 [模型保存] Warp 评估成功率刷新为 {warp_success_rate*100:.2f}%，已保存至 actor_best.pth")

        if episode % save_freq == 0:
            sac.save_net(save_dir, name=f"_{episode}")
            with open(os.path.join(save_dir, 'reward.csv'), 'w', newline='') as f:
                csv.writer(f).writerow(reward_list)

    train_info = "训练完成"
    if warp_eval_enabled and best_warp_success_rate >= 0.0:
        train_info += f"\nWarp best success rate: {best_warp_success_rate*100:.2f}%"

    return reward_list, train_info

def log_training_progress(
    episode,
    max_episodes,
    t_cost,
    train_start_time,
    reward_list,
    counts_cpu,
    avg_pos_err,
    avg_res_pose,
    avg_res_k,
    avg_res_all,
):
    avg_reward = reward_list[-1]
    total_resets = np.sum(counts_cpu)
    if total_resets > 0:
        p_succ, p_ik, p_drop, p_time = (counts_cpu / total_resets) * 100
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

    # print(f"[{current_time_str}] Epi {episode}/{max_episodes} | Time: {t_cost:.2f}s | ETA: {eta_str} (剩余 {rem_time_str}) | "
    #       f"Rwd: {avg_reward:6.1f} | PosErr: {pos_err_str} | 死因:{reason_str}")
    
    print(f"[{current_time_str}] Epi {episode}/{max_episodes} | Time: {t_cost:.2f}s | ETA: {eta_str} (剩余 {rem_time_str}) | "
          f"Rwd: {avg_reward:6.1f} | PosErr: {pos_err_str} | "
          f"ResPose: {avg_res_pose:.5f} | ResK: {avg_res_k:.3f} | ResAll: {avg_res_all:.3f}")
