import torch
import torch.nn as nn
import torch.nn.functional as F
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TCNFeatureExtractor(nn.Module):
    """
    通用 TCN 特征提取器 (适配 SAC 的残差观测)
    """
    def __init__(self, obs_dim=12, history_len=5, tcn_feature_dim=128):
        super().__init__()
        self.obs_dim = obs_dim
        self.history_len = history_len

        # 三分支多尺度时序卷积
        self.conv_high = nn.Conv1d(in_channels=self.obs_dim, out_channels=32, kernel_size=2)
        self.conv_mid = nn.Conv1d(in_channels=self.obs_dim, out_channels=32, kernel_size=3)
        self.conv_low = nn.Conv1d(in_channels=self.obs_dim, out_channels=32, kernel_size=history_len)

        len_high = history_len - 2 + 1
        len_mid = history_len - 3 + 1
        len_low = history_len - history_len + 1
        self.tcn_flatten_dim = 32 * (len_high + len_mid + len_low)

        self.temporal_mlp = nn.Sequential(
            nn.Linear(self.tcn_flatten_dim, tcn_feature_dim),
            nn.LayerNorm(tcn_feature_dim),
            nn.ReLU()
        )
        self.output_dim = tcn_feature_dim

    def forward(self, obs_seq):
        if obs_seq.dim() != 3:
            raise ValueError(f"期望 3D 输入 [batch, history_len, obs_dim]")

        obs_input = obs_seq.transpose(1, 2)  # [Batch, obs_dim, history_len]

        out_high = F.relu(self.conv_high(obs_input))
        out_mid = F.relu(self.conv_mid(obs_input))
        out_low = F.relu(self.conv_low(obs_input))

        temporal_features_flat = torch.cat([
            out_high.flatten(1),
            out_mid.flatten(1),
            out_low.flatten(1)
        ], dim=1)

        return self.temporal_mlp(temporal_features_flat)


class SACActorNetwork(nn.Module):
    def __init__(self, obs_dim=12, action_dim=6, history_len=5, hidden_dim=256):
        super().__init__()

        # 1. TCN 特征提取
        self.extractor = TCNFeatureExtractor(obs_dim=obs_dim, history_len=history_len)

        # 2. 共享特征 MLP
        self.net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # 3. SAC 专属：输出均值 (mean) 和 状态相关的标准差 (log_std)
        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.log_std_layer = nn.Linear(hidden_dim, action_dim)

        # 🌟 核心魔法：均值零初始化 (Zero-Initialization)
        # nn.init.uniform_(self.mean_layer.weight, -1e-0, 1e-0)
        # nn.init.uniform_(self.mean_layer.bias, -1e-0, 1e-0)

        # ==========================================
        # 🌟 新增：极小方差初始化 (Tiny Variance Init)
        # 强制 log_std 初始输出为一个很小的负数 (比如 -3.0)
        # 这样初始标准差 std = exp(-3.0) ≈ 0.05
        # 实习生一开始的试探动作会极小，绝不会把老司机抖偏！
        # ==========================================
        # nn.init.uniform_(self.log_std_layer.weight, -1e-4, 1e-4)
        # nn.init.constant_(self.log_std_layer.bias, -2.0)

        self.to(device)

    def forward(self, obs_seq, deterministic=False):
        features = self.extractor(obs_seq)
        x = self.net(features)
        
        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x)
        # 限制 log_std 的范围，防止数值爆炸或坍缩
        log_std = torch.clamp(log_std, min=-20, max=2)
        std = torch.exp(log_std)

        if deterministic:
            # 评估模式直接输出均值的 tanh 压缩
            action = torch.tanh(mean)
            return action, None
        else:
            # 🌟 探索模式：Reparameterization Trick (重参数化技巧)
            normal = torch.distributions.Normal(mean, std)
            z = normal.rsample() # 允许梯度反向传播的回传采样
            action = torch.tanh(z)
            
            # 计算受 tanh 压缩后的对数概率 (SAC 标准公式)
            log_prob = normal.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(dim=-1, keepdim=True)
            
            return action, log_prob


class SACCriticNetwork(nn.Module):
    def __init__(self, obs_dim=12, action_dim=6, history_len=5, hidden_dim=256):
        super().__init__()
        
        # ==========================================
        # 🌟 SAC 专属：Twin-Q 网络 (双 Q 架构防过估计)
        # 注意：Q 网络不仅要输入 obs，还要输入 action！
        # ==========================================
        
        # Q1 网络分支
        self.extractor1 = TCNFeatureExtractor(obs_dim=obs_dim, history_len=history_len)
        self.q1_net = nn.Sequential(
            # 将 TCN 特征与 action 拼接后送入 MLP
            nn.Linear(self.extractor1.output_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # 输出标量 Q1
        )

        # Q2 网络分支 (结构与 Q1 相同，但权重独立)
        self.extractor2 = TCNFeatureExtractor(obs_dim=obs_dim, history_len=history_len)
        self.q2_net = nn.Sequential(
            nn.Linear(self.extractor2.output_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # 输出标量 Q2
        )
        
        self.to(device)

    def forward(self, obs_seq, action):
        # 提取两个独立的 TCN 特征
        feat1 = self.extractor1(obs_seq)
        feat2 = self.extractor2(obs_seq)
        
        # 分别与 action 拼接
        q1_input = torch.cat([feat1, action], dim=-1)
        q2_input = torch.cat([feat2, action], dim=-1)
        
        # 评估动作价值 Q(s,a)
        q1 = self.q1_net(q1_input)
        q2 = self.q2_net(q2_input)
        
        return q1, q2