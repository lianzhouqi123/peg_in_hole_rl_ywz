import torch
import torch.nn as nn
import torch.nn.functional as F
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DualStreamTCNFeatureExtractor(nn.Module):
    """
    【新架构】：位置历史全展平 (60维) + 力觉TCN (64维)
    """
    def __init__(self, kin_dim=12, force_dim=6, history_len=5, force_feature_dim=64):
        super().__init__()
        self.kin_dim = kin_dim
        self.force_dim = force_dim
        self.history_len = history_len

        # ==========================================
        # 针对 6维力觉 的三分支 TCN
        # ==========================================
        self.conv_high = nn.Conv1d(in_channels=force_dim, out_channels=16, kernel_size=2)
        self.conv_mid  = nn.Conv1d(in_channels=force_dim, out_channels=16, kernel_size=3)
        self.conv_low  = nn.Conv1d(in_channels=force_dim, out_channels=16, kernel_size=history_len)

        len_high = history_len - 2 + 1
        len_mid  = history_len - 3 + 1
        len_low  = history_len - history_len + 1
        self.tcn_flatten_dim = 16 * (len_high + len_mid + len_low)

        self.force_mlp = nn.Sequential(
            nn.Linear(self.tcn_flatten_dim, force_feature_dim),
            nn.LayerNorm(force_feature_dim),
            nn.ReLU()
        )

        # ==========================================
        # 🌟 核心修改：动态计算输出维度
        # 输出 = (5帧 * 12维) + 64维力觉 = 60 + 64 = 124维
        # ==========================================
        self.output_dim = (self.kin_dim * self.history_len) + force_feature_dim

    def forward(self, obs_seq):
        # ==========================================
        # 🌟 拆分与展平逻辑
        # ==========================================
        # 1. 提取完整的 5 帧位置信息，并直接横向展平
        kinematics_history = obs_seq[:, :, :self.kin_dim]        # 形状: [Batch, 5, 12]
        kinematics_flat = kinematics_history.flatten(start_dim=1) # 形状: [Batch, 60]

        # 2. 提取完整的 5 帧力觉信息，送入 TCN
        force_history = obs_seq[:, :, self.kin_dim:]             # 形状: [Batch, 5, 6]
        force_input = force_history.transpose(1, 2)              # 形状: [Batch, 6, 5]

        out_high = F.relu(self.conv_high(force_input))
        out_mid  = F.relu(self.conv_mid(force_input))
        out_low  = F.relu(self.conv_low(force_input))

        force_features_flat = torch.cat([
            out_high.flatten(1), 
            out_mid.flatten(1), 
            out_low.flatten(1)
        ], dim=1)

        force_encoded = self.force_mlp(force_features_flat)      # 形状: [Batch, 64]

        # ==========================================
        # 3. 晚期融合拼接
        # ==========================================
        fused_features = torch.cat([kinematics_flat, force_encoded], dim=1) # 形状: [Batch, 124]

        return fused_features


class ActorNetwork(nn.Module):
    def __init__(self, kin_dim=12, force_dim=6, action_dim=12, history_len=5, hidden_dim=256, action_scale=1.0, action_bias=0.0):
        super().__init__()

        # 1. 接入新的 特征提取器 (它会自动计算出 output_dim = 124)
        self.extractor = DualStreamTCNFeatureExtractor(kin_dim=kin_dim, force_dim=force_dim, history_len=history_len)

        # 2. 时序特征再经 MLP 决策
        # 这里的 self.extractor.output_dim 现在是 124
        self.net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5, dtype=torch.float32))

        # Tensor 注册保持不变...
        if isinstance(action_scale, (int, float)):
            scale_tensor = torch.full((action_dim,), action_scale, dtype=torch.float32)
        else:
            scale_tensor = torch.tensor(action_scale, dtype=torch.float32)

        if isinstance(action_bias, (int, float)):
            bias_tensor = torch.full((action_dim,), action_bias, dtype=torch.float32)
        else:
            bias_tensor = torch.tensor(action_bias, dtype=torch.float32)

        self.register_buffer('action_scale', scale_tensor)
        self.register_buffer('action_bias', bias_tensor)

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
    def __init__(self, kin_dim=12, force_dim=6, history_len=5, force_feature_dim=64, hidden_dim=256):
        super().__init__()
        
        # ==========================================
        # 🌟 为 Critic 实例化一个【独立】的新版特征提取器
        # 此时 self.extractor.output_dim 会自动计算为 124
        # (60维展平位置历史 + 64维 TCN 力觉特征)
        # ==========================================
        self.extractor = DualStreamTCNFeatureExtractor(
            kin_dim=kin_dim,
            force_dim=force_dim,
            history_len=history_len,
            force_feature_dim=force_feature_dim
        )
        
        # ==========================================
        # 价值网络的 MLP 大脑
        # 输入：124 维的时空拼接特征
        # 输出：1 维的标量 (State Value)，用于计算 GAE
        # ==========================================
        self.v_net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.to(device)

    def forward(self, obs_seq):
        # 1. 提取与 Actor 完全同时空视角的 124 维拼接特征
        features = self.extractor(obs_seq)
        
        # 2. 评估当前状态的价值 V(s)
        return self.v_net(features)
