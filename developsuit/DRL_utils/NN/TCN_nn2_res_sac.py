import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.distributions import Normal

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG_STD_MAX = 2.0
LOG_STD_MIN = -20.0

class DualStreamTCNFeatureExtractor(nn.Module):
    """
    全观测 TCN 特征提取器 (与 PPO 版本保持完全一致，以确保权重完美加载)
    """
    def __init__(self, kin_dim=12, force_dim=6, history_len=5, tcn_feature_dim=128):
        super().__init__()
        self.kin_dim = kin_dim
        self.force_dim = force_dim
        self.obs_dim = kin_dim + force_dim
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


class ResidualSACActor(nn.Module):
    """
    残差 SAC Actor:
    包含冻结的 Base Model (提取特征 + 输出宏观动作)
    以及可训练的 Res Model (根据特征输出微调残差动作)
    """
    def __init__(self, kin_dim=12, force_dim=6, action_dim=12, history_len=5, hidden_dim=256, 
                 base_action_scale=1.0, base_action_bias=0.0, 
                 res_action_scale=0.1): # 默认残差动作幅度限制为原来的十分之一
        super().__init__()

        # ==========================================
        # 1. Base Model (预留给 PPO 权重，前向传播时会自动切断梯度)
        # ==========================================
        self.extractor = DualStreamTCNFeatureExtractor(kin_dim=kin_dim, force_dim=force_dim, history_len=history_len)
        
        # PPO 中的网路结构 (名字与 PPO 保持一致，方便 strict=False 加载)
        self.net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_layer = nn.Linear(hidden_dim, action_dim)

        # ==========================================
        # 2. Res Model (残差分支，SAC 专属，从头开始训练)
        # ==========================================
        # 从 extractor.output_dim (128维) 分流出一个极小的 MLP
        res_hidden_dim = 64
        self.res_net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, res_hidden_dim),
            nn.ReLU()
        )
        # SAC 需要输出均值和标准差来构造随机探索分布
        self.res_mean_layer = nn.Linear(res_hidden_dim, action_dim)
        self.res_log_std_layer = nn.Linear(res_hidden_dim, action_dim)

        # ==========================================
        # 3. 动作边界注册 (Buffers)
        # ==========================================
        self.register_buffer('base_action_scale', torch.tensor(base_action_scale, dtype=torch.float32) if not isinstance(base_action_scale, (int, float)) else torch.full((action_dim,), base_action_scale, dtype=torch.float32))
        self.register_buffer('base_action_bias', torch.tensor(base_action_bias, dtype=torch.float32) if not isinstance(base_action_bias, (int, float)) else torch.full((action_dim,), base_action_bias, dtype=torch.float32))
        
        # 这里的 res_action_scale 是硬裁剪的上限！非常关键。
        self.register_buffer('res_action_scale', torch.tensor(res_action_scale, dtype=torch.float32) if not isinstance(res_action_scale, (int, float)) else torch.full((action_dim,), res_action_scale, dtype=torch.float32))

        self.to(device)

    def freeze_base_model(self):
        """调用此方法以彻底冻结 Base Model 的权重"""
        for param in self.extractor.parameters():
            param.requires_grad = False
        for param in self.net.parameters():
            param.requires_grad = False
        for param in self.mean_layer.parameters():
            param.requires_grad = False

    def forward(self, obs_seq, deterministic=False):
        # 1. Base Model 前向传播 (使用 no_grad 避免多余的显存占用，因为这部分已冻结)
        with torch.no_grad():
            features = self.extractor(obs_seq)
            base_x = self.net(features)
            base_mean = torch.tanh(self.mean_layer(base_x))
            base_real_action = base_mean * self.base_action_scale + self.base_action_bias

        # 2. Res Model 前向传播 (特征是从冻结层拿来的，直接输入 res_net)
        res_x = self.res_net(features)
        res_mean = self.res_mean_layer(res_x)
        res_log_std = self.res_log_std_layer(res_x)
        res_log_std = torch.clamp(res_log_std, LOG_STD_MIN, LOG_STD_MAX)
        res_std = torch.exp(res_log_std)

        # 3. SAC 重参数化采样 (Reparameterization trick)
        normal = Normal(res_mean, res_std)
        if deterministic:
            res_z = res_mean
        else:
            res_z = normal.rsample()

        # 残差动作被严格限制在 [-1, 1] 之间
        res_action_norm = torch.tanh(res_z)

        # 4. 计算 SAC 的 log_prob (注意对 Tanh 映射带来的概率畸变进行修正)
        log_prob = normal.log_prob(res_z).sum(axis=-1)
        # 使用更稳定的 Softplus 表达式代替 torch.log(1 - tanh(z)^2)
        log_prob -= (2 * (math.log(2) - res_z - F.softplus(-2 * res_z))).sum(axis=-1)

        # 5. 组合最终动作
        res_real_action = res_action_norm * self.res_action_scale
        total_real_action = base_real_action + res_real_action

        # 返回总动作给物理环境执行，返回 log_prob 供 SAC 优化
        return total_real_action, log_prob


class TwinSACCritic(nn.Module):
    """
    SAC 专用的双头 Critic 网络:
    复用预训练的 TCN 特征提取器（冻结），然后将 State Feature 与 Action 拼接，
    输入两个独立的全新 MLP 评估 Q1 和 Q2。
    """
    def __init__(self, kin_dim=12, force_dim=6, action_dim=12, history_len=5, hidden_dim=256):
        super().__init__()
        
        # 1. 冻结的特征提取器 (从 PPO 的 ValueNet 或是 Actor 拿都可以，反正是相同结构)
        self.extractor = DualStreamTCNFeatureExtractor(
            kin_dim=kin_dim, force_dim=force_dim, history_len=history_len
        )
        
        # State Feature Dim (128) + Action Dim
        q_input_dim = self.extractor.output_dim + action_dim

        # 2. Q1 网络 (从头开始学真机的接触动态)
        self.q1_net = nn.Sequential(
            nn.Linear(q_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), # 网络可以比 Base 稍微小一点，加速真机收敛
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # 3. Q2 网络 (独立初始化，缓解高估问题)
        self.q2_net = nn.Sequential(
            nn.Linear(q_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.to(device)

    def freeze_extractor(self):
        """冻结 Critic 中的特征提取层，让网络只需拟合真机 Q 值映射"""
        for param in self.extractor.parameters():
            param.requires_grad = False

    def forward(self, obs_seq, action):
        # 1. 提取冻结的时序特征 (State)
        with torch.no_grad():
            features = self.extractor(obs_seq)
        
        # 2. 拼接 State 和 Action [Batch, feature_dim + action_dim]
        xu = torch.cat([features, action], dim=1)

        # 3. 双 Q 评估
        q1 = self.q1_net(xu)
        q2 = self.q2_net(xu)
        
        return q1, q2
    
    
def load_residual_models(actor, critic, model_path, mode="pretrain", device="cuda"):
    """
    针对残差强化学习设计的模型权重加载器。

    参数:
        actor: ResidualSACActor 实例
        critic: TwinSACCritic 实例
        model_path: 权重文件路径 (.pth)
        mode: 
            - "pretrain": 导入仿真训练好的 PPO (TCN_nn2) Base 模型，并随机初始化残差层。
            - "full": 导入真机上训练好的完整残差 SAC 模型 (包含 Base 和 Res)。
        device: "cuda" 或 "cpu"
    """
    print(f"\n[{'='*40}]")
    state_dict = torch.load(model_path, map_location=device)

    if mode == "pretrain":
        print(f"🔄 模式: [Pretrain] - 正在提取 PPO Base Model\n📂 文件: {model_path}")
        
        # ==========================================
        # 1. 加载 Actor (自动过滤残差层)
        # ==========================================
        # strict=False 是核心：它会完美加载 extractor, net, mean_layer
        # 并且自动忽略 state_dict 中多余的层 (如 PPO 的 log_std)，同时保留 actor 中 res_net 层的随机初始化
        missing_keys, unexpected_keys = actor.load_state_dict(state_dict, strict=False)
        
        # 过滤掉关于 action_scale/bias 这类 buffer 的警告，让日志更清爽
        missing_real = [k for k in missing_keys if 'action_scale' not in k and 'action_bias' not in k]
        print(f"\n[Actor 加载报告]")
        print(f" -> 随机初始化(待真机训练)的层: {missing_real}")
        
        # ==========================================
        # 2. 加载 Critic 的特征提取器
        # ==========================================
        # 把 PPO Actor 训练好的 TCN 提取器权重，原封不动地复制给 Critic
        critic_extractor_dict = {
            k: v for k, v in state_dict.items() if k.startswith('extractor.')
        }
        if critic is not None:
            critic.load_state_dict(critic_extractor_dict, strict=False)
            print(f"[Critic 加载报告]\n -> 已成功复用 TCN extractor 权重，Q1/Q2 网络保持全新随机初始化。")

    elif mode == "full":
        print(f"📦 模式: [Full] - 正在加载完整残差 SAC 模型\n📂 文件: {model_path}")
        
        # 在 SAC 算法中，通常我们会将 actor 和 critic 打包成一个 dict 保存
        # 检查是否为打包格式
        if 'actor' in state_dict and 'critic' in state_dict:
            actor.load_state_dict(state_dict['actor'], strict=True)
            if critic is not None:
                critic.load_state_dict(state_dict['critic'], strict=True)
            print(" -> ✅ 成功从完整字典中解析并加载 Actor 和 Critic！")
        else:
            # 如果只存了单体网络（比如部署推理时不需要 Critic）
            actor.load_state_dict(state_dict, strict=False)
            print(" -> ⚠️ 注意: 仅检测到单体网络权重，已加载到 Actor。")

    else:
        raise ValueError("mode 参数必须为 'pretrain' 或 'full'")

    # ==========================================
    # 3. 强制上锁冻结 Base Model
    # ==========================================
    actor.freeze_base_model()
    if critic is not None:
        critic.freeze_extractor()
    print("\n❄️ Base Model 和 时序特征提取器 已全部锁定 (requires_grad=False)！")
    print(f"[{'='*40}]\n")
    
    return actor, critic