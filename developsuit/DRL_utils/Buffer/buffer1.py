import torch
import numpy as np


class Buffer:
    def __init__(self):
        self.critic_obs, self.obs, self.values, self.returns, self.rewards, self.dones, \
            self.actions, self.action_log_probs, self.action_norms \
            = (np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]),
               np.array([]), np.array([]), np.array([]))

    def insert(self, buffer_all):
        self.critic_obs, self.obs, self.values, self.returns, self.rewards, self.dones, \
            self.actions, self.action_log_probs, self.action_norms \
            = [], [], [], [], [], [], [], [], []
        for ii in range(len(buffer_all)):
            buffer = buffer_all[ii]
            self.obs.append(buffer["obs"])
            self.critic_obs.append(buffer["critic_obs"])
            self.actions.append(buffer["actions"])
            self.action_log_probs.append(buffer["action_log_probs"])
            self.action_norms.append(buffer["action_norms"])
            self.values.append(buffer["values"])
            self.returns.append(buffer["returns"])
            self.rewards.append(buffer["rewards"])
            self.dones.append(buffer["dones"])

        self.obs = np.concatenate(self.obs, axis=0)
        self.critic_obs = np.concatenate(self.critic_obs, axis=0)
        self.actions = np.concatenate(self.actions, axis=0)
        self.action_log_probs = np.concatenate(self.action_log_probs, axis=0)
        self.action_norms = np.concatenate(self.action_norms, axis=0)
        self.values = np.concatenate(self.values, axis=0)
        self.returns = np.concatenate(self.returns, axis=0)
        self.rewards = np.concatenate(self.rewards, axis=0)
        self.dones = np.concatenate(self.dones, axis=0)

    def mpl_generator(self, advantages, num_mini_batch, mini_batch_size):
        episode_length, n_rollout_threads, num_agents = self.obs.shape[0:3]
        batch_size = n_rollout_threads * episode_length * num_agents

        rand = torch.randperm(batch_size).numpy()
        sampler = [rand[i * mini_batch_size:(i + 1) * mini_batch_size] for i in range(num_mini_batch)]

        obs = self.obs.reshape(-1, *self.obs.shape[3:])
        actions = self.actions.reshape(-1, self.actions.shape[-1])
        action_log_probs = self.action_log_probs.reshape(-1, self.action_log_probs.shape[-1])
        action_norms = self.action_norms.reshape(-1, self.action_norms.shape[-1])
        critic_obs = self.critic_obs.reshape(-1, *self.critic_obs.shape[3:])
        returns = self.returns.reshape(-1, 1)
        advantages = advantages.reshape(-1, 1)

        for indices in sampler:
            critic_obs_b = critic_obs[indices]
            obs_b = obs[indices]
            actions_b = actions[indices]
            return_b = returns[indices]
            old_action_log_probs_b = action_log_probs[indices]
            action_norms_b = action_norms[indices]
            adv_targ = advantages[indices]

            yield critic_obs_b, obs_b, actions_b, return_b, old_action_log_probs_b, action_norms_b, adv_targ
