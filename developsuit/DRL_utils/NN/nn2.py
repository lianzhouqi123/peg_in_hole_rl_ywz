import torch
import torch.nn as nn
import torch.nn.functional as F
from  torch.distributions import Normal


def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, max_act, device):
        super(Actor, self).__init__()
        self.device = device
        self.obs_dim = obs_dim
        self.hidden_dim = 128
        self.act_dim = act_dim
        self.max_act = torch.tensor(max_act, device=self.device)

        self.dist = Normal(torch.tensor([1], dtype=torch.float32, device=self.device),
                           torch.tensor([1], dtype=torch.float32, device=self.device))

        self.fc1 = nn.Linear(obs_dim, self.hidden_dim)
        self.layernorm1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.layernorm2 = nn.LayerNorm(self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.layernorm3 = nn.LayerNorm(self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, self.act_dim)
        self.out_log_std = nn.Linear(self.hidden_dim, self.act_dim)

        orthogonal_init(self.fc1, gain=1.0)
        orthogonal_init(self.fc2, gain=1.0)
        orthogonal_init(self.fc3, gain=1.0)
        orthogonal_init(self.out, gain=0.01)
        orthogonal_init(self.out_log_std, gain=0.01)

        self.to(device)

    def forward(self, x, deterministic=False):
        # 向前
        x = F.relu(self.fc1(x))
        x = self.layernorm1(x)
        x = F.relu(self.fc2(x))
        x = self.layernorm2(x)
        x = F.relu(self.fc3(x))
        x = self.layernorm3(x)
        mu = self.out(x)
        log_std = self.out_log_std(x)
        log_std = torch.clamp(log_std, min=-20, max=2)
        std = torch.exp(log_std)

        self.dist.loc = mu
        self.dist.scale = std
        self.dist._batch_shape = mu.shape
        if deterministic:
            action_norm = mu
        else:
            action_norm = self.dist.rsample()  # 采样

        log_prob = self.dist.log_prob(action_norm).sum(dim=2, keepdim=True)
        action = torch.tanh(action_norm) * self.max_act

        return action, log_prob, action_norm

    def evaluate_actions(self, x, action):
        # 向前
        x = F.relu(self.fc1(x))
        x = self.layernorm1(x)
        x = F.relu(self.fc2(x))
        x = self.layernorm2(x)
        x = F.relu(self.fc3(x))
        x = self.layernorm3(x)
        mu = self.out(x)
        log_std = self.out_log_std(x)
        log_std = torch.clamp(log_std, min=-20, max=2)
        std = torch.exp(log_std)

        self.dist.loc = mu
        self.dist.scale = std
        self.dist._batch_shape = mu.shape

        log_prob = self.dist.log_prob(action).sum(dim=2, keepdim=True)
        dist_entropy = self.dist.entropy().mean()

        return log_prob, dist_entropy


class Critic(nn.Module):
    def __init__(self, critic_obs_dim, device):
        super(Critic, self).__init__()
        self.critic_obs_dim = critic_obs_dim
        self.hidden_dim = 128
        self.fc1 = nn.Linear(self.critic_obs_dim, self.hidden_dim)
        self.layernorm1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.layernorm2 = nn.LayerNorm(self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.layernorm3 = nn.LayerNorm(self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, 1)

        orthogonal_init(self.fc1, gain=1.0)
        orthogonal_init(self.fc2, gain=1.0)
        orthogonal_init(self.fc3, gain=1.0)
        orthogonal_init(self.out, gain=0.01)

        self.to(device)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.layernorm1(x)
        x = F.relu(self.fc2(x))
        x = self.layernorm2(x)
        x = F.relu(self.fc3(x))
        x = self.layernorm3(x)
        x = self.out(x)

        return x
