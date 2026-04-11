import torch
import torch.nn as nn
from pathlib import Path
import copy

class RLPD:
    def __init__(self, actor, critic, actor_lr, critic_lr, action_dim, 
                 batch_size=256, gamma=0.99, tau=0.005, alpha_lr=3e-4, 
                 device="cpu", seed=None, l2_reg_coef=0.1,
                 pose_l2_reg_coef=None, k_l2_reg_coef=None, use_compile=False): 
        self.device = device
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.alpha_lr = alpha_lr
        self.l2_reg_coef = l2_reg_coef
        self.pose_l2_reg_coef = l2_reg_coef if pose_l2_reg_coef is None else pose_l2_reg_coef
        self.k_l2_reg_coef = l2_reg_coef if k_l2_reg_coef is None else k_l2_reg_coef
        self.use_compile = use_compile
        
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau

        # 1. 网络初始化 (此时传入的 critic 已经是 EnsembleSACCritic)
        self.actor = actor
        self.critic = critic
        # SAC 核心：创建 Critic 的目标网络 (并冻结其梯度)
        self.critic_target = copy.deepcopy(self.critic)
        for param in self.critic_target.parameters():
            param.requires_grad = False

        # 2. 优化器设置
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr, eps=1e-5)

        # 3. 自动熵温 (Auto-Tuned Alpha) 设置
        # 🌟 核心修改：冻结 Alpha，彻底剥夺 SAC 强行注入噪声的权力
        self.log_alpha = torch.tensor([-6.9], requires_grad=False, device=self.device)

        self.max_grad_norm = 10.0

        if seed is not None:
            torch.manual_seed(seed)

    @property
    def alpha(self):
        return self.log_alpha.exp().detach()

    # ==========================================
    # 🌟 外部公共接口：与环境交互
    # ==========================================
    def get_actions(self, obs, deterministic=False):
        """
        与环境交互时调用。针对 TCN 进行了维度安全加固。
        """
        if obs.dim() == 2:
            obs = obs.unsqueeze(0)
        elif obs.dim() == 1:
            obs = obs.unsqueeze(0)

        with torch.no_grad():
            # 鲁棒解包：Actor 会返回 total_action, log_prob, res_action_norm
            actor_out = self.actor(obs, deterministic)
            raw_actions = actor_out[0]

        # 【金蝉脱壳】：断开计算图关联
        actions = torch.empty_like(raw_actions)
        actions.copy_(raw_actions)
        return actions

    def get_action_diagnostics(self, obs, deterministic=False):
        """
        返回总动作以及残差幅度诊断信息，便于监控 residual 是否真的在起作用。
        """
        if obs.dim() == 2:
            obs = obs.unsqueeze(0)
        elif obs.dim() == 1:
            obs = obs.unsqueeze(0)

        with torch.no_grad():
            actor_out = self.actor(obs, deterministic)
            total_actions = actor_out[0]

            diagnostics = {
                "res_pose_abs_mean": torch.zeros((), dtype=total_actions.dtype, device=total_actions.device),
                "res_k_abs_mean": torch.zeros((), dtype=total_actions.dtype, device=total_actions.device),
                "res_all_abs_mean": torch.zeros((), dtype=total_actions.dtype, device=total_actions.device),
            }

            if len(actor_out) > 2:
                res_actions_norm = actor_out[2]
                res_actions_real = res_actions_norm * self.actor.res_action_scale
                diagnostics["res_pose_abs_mean"] = res_actions_real[:, :6].abs().mean()
                diagnostics["res_k_abs_mean"] = res_actions_real[:, 6:12].abs().mean()
                diagnostics["res_all_abs_mean"] = res_actions_real.abs().mean()

        actions = torch.empty_like(total_actions)
        actions.copy_(total_actions)
        return actions, diagnostics

    # ==========================================
    # 🌟 核心更新逻辑：Ensemble Q 网络、Actor 网络协同更新
    # ==========================================
    def sac_update(self, sample):
        obs_b, actions_b, rewards_b, next_obs_b, dones_b = sample
        
        rewards_b = rewards_b.view(-1, 1)
        dones_b = dones_b.view(-1, 1)

        # ------------------------------------------
        # 1. 更新 Critic (Ensemble Q Networks)
        # ------------------------------------------
        with torch.no_grad():
            next_actor_out = self.actor(next_obs_b, deterministic=False)
            next_actions = next_actor_out[0]
            next_log_probs = next_actor_out[1]

            # target_qs 形状: [num_critics, batch_size, 1]
            target_qs = self.critic_target(next_obs_b, next_actions)
            
            # 🌟 RLPD 极度悲观策略：取 N 个 Critic 中的最小值，彻底压制高估
            min_target_q, _ = torch.min(target_qs, dim=0)
            
            target_q = min_target_q - self.alpha * next_log_probs.view(-1, 1)
            target_q = rewards_b + (1.0 - dones_b) * self.gamma * target_q

        # current_qs 形状: [num_critics, batch_size, 1]
        current_qs = self.critic(obs_b, actions_b)
        
        # 🌟 累加所有 N 个 Critic 的 MSE Loss
        q_loss = 0.0
        for i in range(current_qs.size(0)):
            q_loss += nn.functional.mse_loss(current_qs[i], target_q)

        self.critic_optimizer.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        # ------------------------------------------
        # 2. 更新 Actor (基于 Ensemble 的评价 + L2正则化)
        # ------------------------------------------
        curr_actor_out = self.actor(obs_b, deterministic=False)
        curr_actions = curr_actor_out[0]
        curr_log_probs = curr_actor_out[1]

        # 同样取所有 Critic 评价的最小值
        curr_qs = self.critic(obs_b, curr_actions)
        min_curr_q, _ = torch.min(curr_qs, dim=0)

        # 原本正常的 Actor Loss
        pi_loss = (self.alpha * curr_log_probs.view(-1, 1) - min_curr_q).mean()

        # ==========================================
        # 🌟 核心防线：残差动作 L2 正则化 (Action Penalty)
        # ==========================================
        if len(curr_actor_out) > 2:
            curr_res_actions_norm = curr_actor_out[2]
            # 在真实物理尺度上做惩罚，而不是在 [-1, 1] 归一化空间里做惩罚。
            # 这样 K 分支的正则强度才会和它真实改变的刚度幅值对应起来，
            # 不会出现“归一化惩罚看起来不小，但真实 K 残差已经漂很大”的情况。
            curr_res_actions_real = curr_res_actions_norm * self.actor.res_action_scale

            pose_penalty = self.pose_l2_reg_coef * (curr_res_actions_real[:, :6] ** 2).mean()
            k_penalty = self.k_l2_reg_coef * (curr_res_actions_real[:, 6:12] ** 2).mean()
            action_penalty = pose_penalty + k_penalty
            
            pi_loss += action_penalty

        self.actor_optimizer.zero_grad()
        pi_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # ------------------------------------------
        # 3. 软更新 Target Critic (Polyak Averaging)
        # ------------------------------------------
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        return

    # ==========================================
    # 🌟 RLPD 核心引擎：50/50 混合采样
    # ==========================================
    def train(self, online_buffer, prior_buffer, num_updates):
        """
        online_buffer: 存放当前训练正在收集的新鲜数据
        prior_buffer: 存放离线收集的成功先验数据 (伪标签)
        """
        # 确保两个 Buffer 都有足够的数据凑齐半个 Batch
        half_batch = self.batch_size // 2
        
        # 容错机制：如果是纯离线预训练，或者初期在线数据不足
        if online_buffer.size() < half_batch:
            if prior_buffer.size() < self.batch_size:
                return # 数据太少，暂不更新
            else:
                # 在线数据不够时，纯靠先验数据进行预训练 (Offline Pre-training)
                for _ in range(num_updates):
                    sample = prior_buffer.sample(self.batch_size)
                    self.sac_update(sample)
                return

        if prior_buffer.size() < half_batch:
            # 理论上不该发生。如果发生，退化为普通 SAC
            for _ in range(num_updates):
                sample = online_buffer.sample(self.batch_size)
                self.sac_update(sample)
            return

        # 🚀 RLPD 标准混合采样循环
        for _ in range(num_updates):
            # 1. 各抽取 50% 的数据
            online_sample = online_buffer.sample(half_batch)
            prior_sample = prior_buffer.sample(half_batch)

            # 2. 沿 Batch 维度强制拼接 (obs, action, reward, next_obs, done)
            mixed_sample = tuple(
                torch.cat([o_t, p_t], dim=0) 
                for o_t, p_t in zip(online_sample, prior_sample)
            )

            # 3. 将混血 Batch 送入原版 SAC 计算图
            self.sac_update(mixed_sample)
            
        return

    def prep_training(self):
        self.actor.train()
        self.critic.train()

    def prep_rollout(self):
        self.actor.eval()
        self.critic.eval()

    def load_net(self, save_file, name=None):
        save_dir = Path(save_file)
        if name is None:
            actor_path = save_dir / "actor.pth"
            critic_path = save_dir / "critic.pth"
            alpha_path = save_dir / "alpha.pth"
        else:
            actor_path = save_dir / f"actor{name}.pth"
            critic_path = save_dir / f"critic{name}.pth"
            alpha_path = save_dir / f"alpha{name}.pth"

        actor_state_dict = torch.load(actor_path, map_location=self.device, weights_only=True)
        critic_state_dict = torch.load(critic_path, map_location=self.device, weights_only=True)
        
        # 兼容 _orig_mod. 前缀 (防编译权重污染)
        actor_state_dict = {k.replace('_orig_mod.', ''): v for k, v in actor_state_dict.items()}
        critic_state_dict = {k.replace('_orig_mod.', ''): v for k, v in critic_state_dict.items()}

        self.actor.load_state_dict(actor_state_dict)
        self.critic.load_state_dict(critic_state_dict)
        self.critic_target = copy.deepcopy(self.critic)

        if alpha_path.exists():
            alpha_tensor = torch.load(alpha_path, map_location=self.device, weights_only=True)
            self.log_alpha.data.copy_(alpha_tensor)

    def save_net(self, save_file, name=None):
        save_dir = Path(save_file)
        save_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".pth" if name is None else f"{name}.pth"
        
        torch.save(self.actor.state_dict(), save_dir / f"actor{suffix}")
        torch.save(self.critic.state_dict(), save_dir / f"critic{suffix}")
        torch.save(self.log_alpha.data, save_dir / f"alpha{suffix}")
