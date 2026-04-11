import torch
import torch.nn as nn
from pathlib import Path
import copy

class SAC:
    def __init__(self, actor, critic, actor_lr, critic_lr, action_dim, 
                 batch_size=256, gamma=0.99, tau=0.005, alpha_lr=3e-4, 
                 device="cpu", seed=None, use_compile=False): # ⚠️ 建议真机/评估默认关闭 compile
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
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr, eps=1e-5)

        # 3. 自动熵温 (Auto-Tuned Alpha) 设置
        # self.target_entropy = -float(action_dim)
        # self.log_alpha = torch.tensor([-2.0], requires_grad=True, device=self.device)
        # self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.alpha_lr, eps=1e-5)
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
        与环境交互时调用。
        针对 TCN 进行了维度安全加固。
        """
        # 针对 TCN：如果传入的是单帧时序序列 (history_len, obs_dim)，补齐 Batch 维度
        if obs.dim() == 2:
            obs = obs.unsqueeze(0)
        elif obs.dim() == 1:
            obs = obs.unsqueeze(0)

        with torch.no_grad():
            # ⚠️ 鲁棒解包：无论 Actor 返回多少个参数(比如附带了 res_action_norm 用于 log)，只取前两个
            actor_out = self.actor(obs, deterministic)
            raw_actions = actor_out[0]

        # 【金蝉脱壳】：断开计算图关联
        actions = torch.empty_like(raw_actions)
        actions.copy_(raw_actions)
        return actions

    # ==========================================
    # 🌟 核心更新逻辑：Q 网络、Actor 网络、Alpha 协同更新
    # ==========================================
    def sac_update(self, sample):
        obs_b, actions_b, rewards_b, next_obs_b, dones_b = sample
        
        # 确保维度对齐
        rewards_b = rewards_b.view(-1, 1)
        dones_b = dones_b.view(-1, 1)

        # ------------------------------------------
        # 1. 更新 Critic (Twin Q Networks)
        # ------------------------------------------
        with torch.no_grad():
            next_actor_out = self.actor(next_obs_b, deterministic=False)
            next_actions = next_actor_out[0]
            next_log_probs = next_actor_out[1]

            target_q1, target_q2 = self.critic_target(next_obs_b, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs.view(-1, 1)
            target_q = rewards_b + (1.0 - dones_b) * self.gamma * target_q

        current_q1, current_q2 = self.critic(obs_b, actions_b)
        q_loss = nn.functional.mse_loss(current_q1, target_q) + nn.functional.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        # ------------------------------------------
        # 2. 更新 Actor (加入残差正则化)
        # ------------------------------------------
        curr_actor_out = self.actor(obs_b, deterministic=False)
        curr_actions = curr_actor_out[0]
        curr_log_probs = curr_actor_out[1]

        curr_q1, curr_q2 = self.critic(obs_b, curr_actions)
        curr_q = torch.min(curr_q1, curr_q2)

        # 原本正常的 Actor Loss
        pi_loss = (self.alpha * curr_log_probs.view(-1, 1) - curr_q).mean()

        # ==========================================
        # 🌟 核心防线：残差动作 L2 正则化 (Action Penalty)
        # 像一条无形的橡皮筋，死死把残差动作拉向 0。
        # 只有当非零动作能带来巨大的 Q 值提升时，它才敢输出。
        # ==========================================
        if len(curr_actor_out) > 2:
            curr_res_actions_norm = curr_actor_out[2]
            
            # 正则化系数：数值越大，残差网络越“懒”（越倾向于输出 0）
            # 建议从 0.05 或 0.1 开始尝试
            l2_reg_coef = 0.1 
            action_penalty = l2_reg_coef * (curr_res_actions_norm ** 2).mean()
            
            # 将惩罚加到总 Loss 中
            pi_loss += action_penalty

        self.actor_optimizer.zero_grad()
        pi_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # ------------------------------------------
        # 4. 软更新 Target Critic (Polyak Averaging)
        # ------------------------------------------
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        return

    def train(self, buffer, num_updates):
        """
        每次回合结束从 Buffer 中狂暴采样更新
        """
        if buffer.size() < self.batch_size:
            return

        for _ in range(num_updates):
            sample = buffer.sample(self.batch_size) 
            self.sac_update(sample)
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