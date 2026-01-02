import numpy as np
import torch
import torch.nn as nn
from developsuit.DRL_utils.utils.util import update_linear_schedule


class PPO:
    def __init__(self, actor, critic, actor_lr, critic_lr, ppo_epoch, mini_batch_size, device, seed=None):
        self.device = device
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr

        self.actor = actor
        self.critic = critic

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr, eps=1e-5,
                                                weight_decay=0)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr, eps=1e-5,
                                                 weight_decay=0)

        self.ppo_epoch = ppo_epoch
        self.mini_batch_size = mini_batch_size
        self.clip_param = 0.2
        self.num_mini_batch = 1
        self.entropy_coef = 1e-3
        self.max_grad_norm = 10
        if seed is not None:
            torch.manual_seed(seed)

    def lr_decay(self, episode, episodes, min_lr=None):
        update_linear_schedule(self.actor_optimizer, episode, episodes, self.actor_lr, min_lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr, min_lr)

    def get_actions(self, obs, deterministic=False):
        obs = torch.tensor(obs, dtype=torch.float32, device=self.device)
        actions, action_log_probs, action_probs = self.actor(obs, deterministic)

        return actions, action_log_probs, action_probs

    def get_values(self, critic_obs):
        critic_obs = torch.tensor(critic_obs, dtype=torch.float32, device=self.device)
        values = self.critic(critic_obs)
        return values

    def evaluate_actions(self, obs, action):
        obs = torch.tensor(np.expand_dims(obs, axis=0), dtype=torch.float32, device=self.device)
        action = torch.tensor(np.expand_dims(action, axis=0), dtype=torch.float32, device=self.device)
        action_log_probs, dist_entropy = self.actor.evaluate_actions(obs, action)

        return action_log_probs.squeeze(axis=0), dist_entropy

    def cal_value_loss(self, values, return_batch):
        value_loss_original = nn.functional.mse_loss(return_batch, values)
        value_loss = value_loss_original.mean()

        return value_loss

    def ppo_update(self, sample):
        # 解包数据，并转为tensor
        critic_obs_b, obs_b, actions_b, return_b, old_action_log_probs_b, action_probs_b, adv_targ \
            = sample
        return_b = torch.tensor(return_b, dtype=torch.float32, device=self.device)
        old_action_log_probs_b = torch.tensor(old_action_log_probs_b, dtype=torch.float32, device=self.device)
        adv_targ = torch.tensor(adv_targ, dtype=torch.float32, device=self.device)

        # 评估动作
        action_log_probs, dist_entropy = self.evaluate_actions(obs_b, action_probs_b)
        # 更新actor
        imp_weights = torch.exp(action_log_probs - old_action_log_probs_b)
        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        policy_loss = (-torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()
                       - dist_entropy * self.entropy_coef)  # 损失函数

        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # 更新critic
        values = self.get_values(critic_obs_b)
        value_loss = self.cal_value_loss(values, return_b)
        self.critic_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        return value_loss.cpu().detach().numpy(), policy_loss.cpu().detach().numpy()

    def train(self, buffer, same_length=False):
        # 计算优势函数
        if not same_length:
            advantages = buffer.returns - buffer.values[:-1]
        else:
            advantages = buffer.returns - buffer.values
        advantages_copy = advantages.copy()
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        value_losses = []
        policy_losses = []

        for _ in range(self.ppo_epoch):
            data_generator = buffer.mpl_generator(advantages, self.num_mini_batch, self.mini_batch_size)

            for sample in data_generator:
                value_loss, policy_loss = self.ppo_update(sample)
                value_losses.append(value_loss)
                policy_losses.append(policy_loss)

        return value_losses, policy_losses

    def prep_training(self):
        self.actor.train()
        self.critic.train()

    def prep_rollout(self):
        self.actor.eval()
        self.critic.eval()

    def load_net(self, save_file, name=None):
        if name is None:
            actor_path = save_file + "actor.pth"
            critic_path = save_file + "critic.pth"
        else:
            actor_path = save_file + "actor" + name + ".pth"
            critic_path = save_file + "critic" + name + ".pth"
        self.actor.load_state_dict(torch.load(actor_path, map_location='cuda', weights_only=True))
        self.critic.load_state_dict(torch.load(critic_path, map_location='cuda', weights_only=True))

    def save_net(self, save_file, name=None):
        if name is None:
            torch.save(self.actor.state_dict(), f"{save_file}/actor.pth")
            torch.save(self.critic.state_dict(), f"{save_file}/critic.pth")
        else:
            torch.save(self.actor.state_dict(), f"{save_file}/actor" + name + ".pth")
            torch.save(self.critic.state_dict(), f"{save_file}/critic" + name + ".pth")
