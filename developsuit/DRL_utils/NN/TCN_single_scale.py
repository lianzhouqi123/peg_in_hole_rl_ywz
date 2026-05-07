import math

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SingleScaleTCNFeatureExtractor(nn.Module):
    """
    Full-observation TCN feature extractor with a single temporal scale.

    Input shape: [batch, history_len, kin_dim + force_dim].
    All observation channels from all history steps go through one Conv1d
    branch with kernel_size=3.
    """

    def __init__(self, kin_dim=12, force_dim=6, history_len=8, tcn_feature_dim=128):
        super().__init__()
        if history_len < 3:
            raise ValueError("SingleScaleTCNFeatureExtractor requires history_len >= 3 for kernel_size=3.")

        self.kin_dim = kin_dim
        self.force_dim = force_dim
        self.obs_dim = kin_dim + force_dim
        self.history_len = history_len

        self.conv = nn.Conv1d(in_channels=self.obs_dim, out_channels=32, kernel_size=3)
        self.tcn_flatten_dim = 32 * (history_len - 3 + 1)

        self.temporal_mlp = nn.Sequential(
            nn.Linear(self.tcn_flatten_dim, tcn_feature_dim),
            nn.LayerNorm(tcn_feature_dim),
            nn.ReLU(),
        )
        self.output_dim = tcn_feature_dim

    def forward(self, obs_seq):
        if obs_seq.dim() != 3:
            raise ValueError(
                "SingleScaleTCNFeatureExtractor expects [batch, history_len, obs_dim], "
                f"got shape={tuple(obs_seq.shape)}"
            )

        if obs_seq.size(1) != self.history_len or obs_seq.size(2) != self.obs_dim:
            raise ValueError(
                "SingleScaleTCNFeatureExtractor input shape mismatch: "
                f"expected [batch, {self.history_len}, {self.obs_dim}], "
                f"got {tuple(obs_seq.shape)}"
            )

        obs_input = obs_seq.transpose(1, 2)
        temporal_features = F.relu(self.conv(obs_input)).flatten(1)
        return self.temporal_mlp(temporal_features)


class ActorNetwork(nn.Module):
    def __init__(
        self,
        kin_dim=12,
        force_dim=6,
        action_dim=12,
        history_len=8,
        hidden_dim=256,
        action_scale=1.0,
        action_bias=0.0,
    ):
        super().__init__()

        self.extractor = SingleScaleTCNFeatureExtractor(
            kin_dim=kin_dim,
            force_dim=force_dim,
            history_len=history_len,
        )

        self.net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5, dtype=torch.float32))

        if isinstance(action_scale, (int, float)):
            scale_tensor = torch.full((action_dim,), action_scale, dtype=torch.float32)
        else:
            scale_tensor = torch.as_tensor(action_scale, dtype=torch.float32).clone().detach()

        if isinstance(action_bias, (int, float)):
            bias_tensor = torch.full((action_dim,), action_bias, dtype=torch.float32)
        else:
            bias_tensor = torch.as_tensor(action_bias, dtype=torch.float32).clone().detach()

        self.register_buffer("action_scale", scale_tensor)
        self.register_buffer("action_bias", bias_tensor)

        self.to(device)

    def forward(self, obs_seq, deterministic=False):
        features = self.extractor(obs_seq)
        x = self.net(features)
        mean = torch.tanh(self.mean_layer(x))
        std = torch.exp(self.log_std).expand_as(mean)

        if deterministic:
            z = mean
            noise_sq = torch.zeros_like(mean)
        else:
            noise = torch.randn_like(mean)
            z = mean + std * noise
            noise_sq = noise.pow(2)

        log_scale = self.log_std.expand_as(mean)
        action_log_probs = -0.5 * (noise_sq + 2 * log_scale + math.log(2 * math.pi))
        action_log_probs = action_log_probs.sum(dim=-1)

        norm_action = torch.clamp(z, min=-1.0, max=1.0)
        real_action = norm_action * self.action_scale + self.action_bias

        return real_action, action_log_probs, z

    def evaluate_actions(self, obs_seq, z):
        features = self.extractor(obs_seq)
        x = self.net(features)
        mean = torch.tanh(self.mean_layer(x))
        std = torch.exp(self.log_std).expand_as(mean)
        var = std.pow(2)
        log_scale = self.log_std.expand_as(mean)

        action_log_probs = -0.5 * (((z - mean) ** 2) / var + 2 * log_scale + math.log(2 * math.pi)).sum(dim=-1)
        dist_entropy = (0.5 + 0.5 * math.log(2 * math.pi) + log_scale).sum(dim=-1).mean()

        return action_log_probs, dist_entropy


class PPOValueNetwork(nn.Module):
    def __init__(self, kin_dim=12, force_dim=6, history_len=8, hidden_dim=256):
        super().__init__()

        self.extractor = SingleScaleTCNFeatureExtractor(
            kin_dim=kin_dim,
            force_dim=force_dim,
            history_len=history_len,
        )

        self.v_net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.to(device)

    def forward(self, obs_seq):
        features = self.extractor(obs_seq)
        return self.v_net(features)
