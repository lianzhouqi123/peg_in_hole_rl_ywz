import torch
import torch.nn as nn
from pathlib import Path
import copy

class SAC:
    def __init__(self, actor, critic, actor_lr, critic_lr, action_dim, 
                 batch_size=256, gamma=0.99, tau=0.005, alpha_lr=3e-4, 
                 device="cpu", seed=None, use_compile=True):
        self.device = device
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.alpha_lr = alpha_lr
        self.use_compile = use_compile
        
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau

        # 1. 网络初始化
        self.actor = actor
        self.critic = critic
        # SAC 核心：创建 Critic 的目标网络 (并冻结其梯度)
        self.critic_target = copy.deepcopy(self.critic)
        for param in self.critic_target.parameters():
            param.requires_grad = False

        # 2. 优化器设置
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr, eps=1e-5)
        # 注意：SAC 的 critic 通常是 TwinQ 网络，此处假设传入的 critic 内部包含了 Q1 和 Q2
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr, eps=1e-5)

        # 3. 自动熵温 (Auto-Tuned Alpha) 设置
        self.target_entropy = -float(action_dim) # 启发式目标熵，通常设为 -action_dim
        self.log_alpha = torch.tensor([-2.0], requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.alpha_lr, eps=1e-5)

        self.max_grad_norm = 10.0

        # 统计变量
        self.q_loss_epoch = torch.zeros(1, device=self.device)
        self.pi_loss_epoch = torch.zeros(1, device=self.device)
        self.alpha_loss_epoch = torch.zeros(1, device=self.device)

        if seed is not None:
            torch.manual_seed(seed)

    @property
    def alpha(self):
        return self.log_alpha.exp().detach()

    # ==========================================
    # 🌟 内部核心函数：被 CUDA Graph 完全接管，极致加速
    # ==========================================
    @torch.compile()
    def _compiled_get_actions_core(self, obs, deterministic):
        with torch.no_grad():
            # SAC 测试时使用均值 (deterministic=True)，探索时采样 (deterministic=False)
            # 假设 actor 返回 (action, log_prob)
            action, _ = self.actor(obs, deterministic)
            return action

    # ==========================================
    # 🌟 外部公共接口：与环境交互
    # ==========================================
    def get_actions(self, obs, deterministic=False):
        """
        与环境交互时调用。SAC 只需要 action，不需要存 log_probs 到 buffer。
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        if self.use_compile:
            raw_actions = self._compiled_get_actions_core(obs, deterministic)
        else:
            with torch.no_grad():
                raw_actions, _ = self.actor(obs, deterministic)

        # 【金蝉脱壳】：在编译区之外显式分配动态张量并 copy_
        actions = torch.empty_like(raw_actions)
        actions.copy_(raw_actions)
        return actions

    # ==========================================
    # 🌟 核心更新逻辑：Q 网络、Actor 网络、Alpha 协同更新
    # ==========================================
    def sac_update(self, sample):
        # SAC 的 Buffer 采样结构通常为 (obs, action, reward, next_obs, done)
        obs_b, actions_b, rewards_b, next_obs_b, dones_b = sample
        
        # 确保维度对齐
        rewards_b = rewards_b.view(-1, 1)
        dones_b = dones_b.view(-1, 1)

        # ------------------------------------------
        # 1. 更新 Critic (Twin Q Networks)
        # ------------------------------------------
        with torch.no_grad():
            next_actions, next_log_probs = self.actor(next_obs_b, deterministic=False)
            # 获取目标双 Q 值
            target_q1, target_q2 = self.critic_target(next_obs_b, next_actions)
            # 取最小值缓解过估计，并减去熵正则项
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs.view(-1, 1)
            target_q = rewards_b + (1.0 - dones_b) * self.gamma * target_q

        current_q1, current_q2 = self.critic(obs_b, actions_b)
        q_loss = nn.functional.mse_loss(current_q1, target_q) + nn.functional.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        # ------------------------------------------
        # 2. 更新 Actor
        # ------------------------------------------
        # 重新评估当前状态的动作 (因为策略梯度需要反向传播到 actor)
        curr_actions, curr_log_probs = self.actor(obs_b, deterministic=False)
        curr_q1, curr_q2 = self.critic(obs_b, curr_actions)
        curr_q = torch.min(curr_q1, curr_q2)

        # Actor 的目标是最大化 Q 值，同时最大化熵 (即最小化 -Q + alpha * log_prob)
        pi_loss = (self.alpha * curr_log_probs.view(-1, 1) - curr_q).mean()

        self.actor_optimizer.zero_grad()
        pi_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # ------------------------------------------
        # 3. 更新 Alpha (温度系数)
        # ------------------------------------------
        alpha_loss = -(self.log_alpha * (curr_log_probs.view(-1, 1) + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # ------------------------------------------
        # 4. 软更新 Target Critic (Polyak Averaging)
        # ------------------------------------------
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        # 返回分离的 Loss 用于记录
        # return q_loss.detach(), pi_loss.detach(), alpha_loss.detach()
        return

    def train(self, buffer, num_updates):
        """
        SAC 的训练逻辑：不再需要 Epoch，而是直接从 Replay Buffer 中采样 num_updates 次。
        """
        # self.q_loss_epoch.zero_()
        # self.pi_loss_epoch.zero_()
        # self.alpha_loss_epoch.zero_()

        # 如果 buffer 里数据太少，则跳过训练
        if buffer.size() < self.batch_size:
            # return [0.0], [0.0], [0.0]
            return

        for _ in range(num_updates):
            # 假设 buffer.sample 返回的是 device 上的 tensors
            sample = buffer.sample(self.batch_size) 
            self.sac_update(sample)
            # q_loss, pi_loss, alpha_loss = self.sac_update(sample)

        #     self.q_loss_epoch += q_loss
        #     self.pi_loss_epoch += pi_loss
        #     self.alpha_loss_epoch += alpha_loss

        # # 计算平均 loss
        # avg_q_loss = (self.q_loss_epoch / num_updates).item()
        # avg_pi_loss = (self.pi_loss_epoch / num_updates).item()
        # avg_alpha_loss = (self.alpha_loss_epoch / num_updates).item()

        # return [avg_q_loss], [avg_pi_loss], [avg_alpha_loss]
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
            alpha_path = save_dir / "alpha.pth" # SAC 需要存 alpha
        else:
            actor_path = save_dir / f"actor{name}.pth"
            critic_path = save_dir / f"critic{name}.pth"
            alpha_path = save_dir / f"alpha{name}.pth"

        actor_state_dict = torch.load(actor_path, map_location=self.device, weights_only=True)
        critic_state_dict = torch.load(critic_path, map_location=self.device, weights_only=True)
        
        # 兼容 _orig_mod. 前缀
        actor_state_dict = {k.replace('_orig_mod.', ''): v for k, v in actor_state_dict.items()}
        critic_state_dict = {k.replace('_orig_mod.', ''): v for k, v in critic_state_dict.items()}

        self.actor.load_state_dict(actor_state_dict)
        self.critic.load_state_dict(critic_state_dict)
        self.critic_target = copy.deepcopy(self.critic) # 同步 target 网络

        if alpha_path.exists():
            alpha_tensor = torch.load(alpha_path, map_location=self.device, weights_only=True)
            self.log_alpha.data.copy_(alpha_tensor)

    def save_net(self, save_file, name=None):
        save_dir = Path(save_file)
        save_dir.mkdir(parents=True, exist_ok=True)
        if name is None:
            torch.save(self.actor.state_dict(), save_dir / "actor.pth")
            torch.save(self.critic.state_dict(), save_dir / "critic.pth")
            torch.save(self.log_alpha.data, save_dir / "alpha.pth")
        else:
            torch.save(self.actor.state_dict(), save_dir / f"actor{name}.pth")
            torch.save(self.critic.state_dict(), save_dir / f"critic{name}.pth")
            torch.save(self.log_alpha.data, save_dir / f"alpha{name}.pth")