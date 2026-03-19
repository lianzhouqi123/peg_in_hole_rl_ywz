import torch
import torch.nn as nn
import torch.nn.functional as F
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DualStreamTCNFeatureExtractor(nn.Module):
    """
    双流特征提取器：明确切分 12维位置 与 6维力觉
    （🌟 已恢复三分支全频段 TCN，专治“悬空不敢下压”综合征）
    """
    def __init__(self, kin_dim=12, force_dim=6, history_len=5, force_feature_dim=64):
        super().__init__()
        self.kin_dim = kin_dim      # 12维运动学 (位置+姿态+速度)
        self.force_dim = force_dim  # 6维力觉
        self.history_len = history_len

        # ==========================================
        # 1. 针对【6维力觉】的三分支 TCN 多尺度卷积核
        # ==========================================
        # 高频：捕捉瞬间碰撞尖峰 (硬刚性接触)
        self.conv_high = nn.Conv1d(in_channels=force_dim, out_channels=16, kernel_size=2)
        
        # 中频：捕捉倒角处的滑动摩擦 (极其关键！让机械臂学会顺势滑入)
        self.conv_mid  = nn.Conv1d(in_channels=force_dim, out_channels=16, kernel_size=3)
        
        # 低频：捕捉宏观按压与卡死状态 (稳态特征)
        self.conv_low  = nn.Conv1d(in_channels=force_dim, out_channels=16, kernel_size=history_len)

        # 计算卷积展平后的维度
        len_high = history_len - 2 + 1
        len_mid  = history_len - 3 + 1
        len_low  = history_len - history_len + 1
        
        # 展平维度: 16*4 + 16*3 + 16*1 = 128维 (在 history_len=5 时)
        self.tcn_flatten_dim = 16 * (len_high + len_mid + len_low)

        # 将 TCN 提炼出的力觉特征压缩到 64 维
        self.force_mlp = nn.Sequential(
            nn.Linear(self.tcn_flatten_dim, force_feature_dim),
            nn.LayerNorm(force_feature_dim), # 防止力觉尖峰破坏梯度
            nn.ReLU()
        )

        # 最终输出维度：12维直通位置 + 64维力觉特征 = 76维
        self.output_dim = self.kin_dim + force_feature_dim

    def forward(self, obs_seq):
        # 输入 obs_seq 形状: [Batch, history_len, kin_dim + force_dim]
        if obs_seq.dim() != 3:
            raise ValueError(
                f"DualStreamTCNFeatureExtractor 期望 3D 输入 [batch, history_len, obs_dim]，"
                f"实际收到 shape={tuple(obs_seq.shape)}"
            )

        expected_obs_dim = self.kin_dim + self.force_dim
        if obs_seq.size(1) != self.history_len or obs_seq.size(2) != expected_obs_dim:
            raise ValueError(
                f"DualStreamTCNFeatureExtractor 输入维度不匹配："
                f"期望 [batch, {self.history_len}, {expected_obs_dim}]，"
                f"实际收到 {tuple(obs_seq.shape)}"
            )

        # ==========================================
        # 🌟 核心拆分逻辑
        # ==========================================
        # 1. 剥离位置信息：取前 12 维，并且只取最新的一帧 (索引 -1)
        kinematics_current = obs_seq[:, -1, :self.kin_dim]  # 形状: [Batch, 12]

        # 2. 剥离力觉信息：取后 6 维，保留完整的历史帧
        force_history = obs_seq[:, :, self.kin_dim:]        # 形状: [Batch, history_len, 6]

        # ==========================================
        # 力觉流 TCN 处理 (三分支并行提取)
        # ==========================================
        force_input = force_history.transpose(1, 2)         # 转置为 [Batch, 6, history_len]
        
        out_high = F.relu(self.conv_high(force_input))
        out_mid  = F.relu(self.conv_mid(force_input))
        out_low  = F.relu(self.conv_low(force_input))

        # 展平并过 MLP 提炼
        force_features_flat = torch.cat([
            out_high.flatten(1), 
            out_mid.flatten(1), 
            out_low.flatten(1)
        ], dim=1)
        
        force_encoded = self.force_mlp(force_features_flat) # 形状: [Batch, 64]

        # ==========================================
        # 🌟 晚期融合 (Late Fusion)
        # ==========================================
        # 将 [Batch, 12] 的绝对位置 和 [Batch, 64] 的时序力觉 强强联合
        fused_features = torch.cat([kinematics_current, force_encoded], dim=1) # 形状: [Batch, 76]

        return fused_features


class ActorNetwork(nn.Module):
    def __init__(self, kin_dim=12, force_dim=6, action_dim=12, history_len=5, hidden_dim=256, action_scale=1.0, action_bias=0.0):
        super().__init__()

        # 1. 接入特征提取器
        self.extractor = DualStreamTCNFeatureExtractor(kin_dim=kin_dim, force_dim=force_dim, history_len=history_len)

        # 2. 你的想法：“融合后再过两个MLP” -> 这里就是！
        # 输入维度是提取器的 76 维，过两层 256 的全连接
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
        # 1. 提取出 [Batch, 76] 的时空联合特征
        features = self.extractor(obs_seq)
        
        # 2. 决策推理 (过你的两个 MLP)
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
    def __init__(self, kin_dim=12, force_dim=6, history_len=5, hidden_dim=256):
        super().__init__()
        
        # ==========================================
        # 🌟 为 Critic 实例化一个【独立】的双流特征提取器
        # 保持 Actor 和 Critic 特征解耦，防止价值函数的梯度干扰动作策略的特征提取
        # ==========================================
        self.extractor = DualStreamTCNFeatureExtractor(
            kin_dim=kin_dim,
            force_dim=force_dim,
            history_len=history_len
        )
        
        # ==========================================
        # 价值网络的 MLP 大脑
        # 输入：76 维的时空联合特征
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
        # 1. 提取与 Actor 完全同时空视角的 76 维联合特征
        features = self.extractor(obs_seq)
        
        # 2. 评估当前状态的价值 V(s)
        return self.v_net(features)
