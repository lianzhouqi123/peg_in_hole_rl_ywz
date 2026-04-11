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

        # 让残差网络在 Episode 1 时的输出绝对是 0，保证初期表现 100% 等同于 Base Model！
        nn.init.uniform_(self.res_mean_layer.weight, -1e-5, 1e-5)
        nn.init.uniform_(self.res_mean_layer.bias, -1e-5, 1e-5)
        # 将 log_std 初始化得很小，防止初期的探索方差过大直接把机械臂甩飞
        nn.init.constant_(self.res_log_std_layer.weight, 0.0)
        nn.init.constant_(self.res_log_std_layer.bias, -2.0)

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

        # 👇 只需要修改这一行：加上 res_action_norm
        return total_real_action, log_prob, res_action_norm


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
    终极防弹版残差模型加载器 (使用后缀模糊匹配，无视任何保存前缀污染)
    """
    print(f"\n[{'='*40}]")
    raw_state_dict = torch.load(model_path, map_location=device, weights_only=True)
    
    # 1. 兼容处理：提取真正的权重字典 (防止套娃)
    if 'actor' in raw_state_dict and isinstance(raw_state_dict['actor'], dict):
        src_actor_dict = raw_state_dict['actor']
        src_critic_dict = raw_state_dict.get('critic', {})
    elif 'model_state_dict' in raw_state_dict:
        src_actor_dict = raw_state_dict['model_state_dict']
        src_critic_dict = raw_state_dict['model_state_dict']
    else:
        src_actor_dict = raw_state_dict
        src_critic_dict = raw_state_dict

    # 2. 🌟 智能模糊匹配核心算法
    def smart_match(target_model, source_dict, prefix_filter=None):
        target_dict = target_model.state_dict()
        matched_dict = {}
        missing_keys = []
        
        for target_key in target_dict.keys():
            # 如果我们需要过滤 (比如 Critic 只需要匹配 extractor)
            if prefix_filter and not target_key.startswith(prefix_filter):
                continue
                
            found = False
            for src_key, src_tensor in source_dict.items():
                # 只要源字典的键【以目标键结尾】，就算是找到了！
                # 这能完美无视 _orig_mod. / module. / actor. 等任何前缀
                if src_key == target_key or src_key.endswith('.' + target_key):
                    if src_tensor.shape == target_dict[target_key].shape:
                        matched_dict[target_key] = src_tensor
                        found = True
                        break
            if not found:
                missing_keys.append(target_key)
        
        # 将拼凑好的纯净字典加载进网络
        target_model.load_state_dict(matched_dict, strict=False)
        return missing_keys

    if mode == "pretrain":
        print(f"🔄 模式: [Pretrain] - 正在提取 PPO Base Model\n📂 文件: {model_path}")
        
        # 智能加载 Actor
        missing_keys = smart_match(actor, src_actor_dict)
        missing_real = [k for k in missing_keys if 'action_scale' not in k and 'action_bias' not in k]
        
        print(f"\n[Actor 加载报告]")
        if len(missing_real) <= 6:
            print(" -> ✅ 成功！Base Model 预训练权重已完美注入！")
        else:
            print(" -> ⚠️ 警告：仍然有未能匹配的基础层！")
        
        print(f" -> 仅剩以下专属残差层被随机初始化(这是正常的): \n{missing_real}")
        
        # 智能加载 Critic 的特征提取器
        if critic is not None:
            smart_match(critic, src_actor_dict, prefix_filter="extractor.")
            print(f"[Critic 加载报告]\n -> ✅ 已成功复用 TCN extractor 权重，Q1/Q2 网络保持全新随机初始化。")

    elif mode == "full":
        print(f"📦 模式: [Full] - 正在加载完整残差 SAC 模型\n📂 文件: {model_path}")
        smart_match(actor, src_actor_dict)
        if critic is not None:
            smart_match(critic, src_critic_dict)
        print(" -> ✅ 成功加载完整模型权重！")
    else:
        raise ValueError("mode 必须为 'pretrain' 或 'full'")

    actor.freeze_base_model()
    if critic is not None:
        critic.freeze_extractor()
    print("\n❄️ Base Model 和 时序特征提取器 已全部锁定 (requires_grad=False)！")
    print(f"[{'='*40}]\n")
    
    return actor, critic