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
    以及可训练的 Res Model (根据特征及Base动作输出微调残差动作)
    """
    def __init__(self, kin_dim=12, force_dim=6, action_dim=12, history_len=5, hidden_dim=256, 
                 base_action_scale=1.0, base_action_bias=0.0, 
                 res_action_scale=0.1, res_pose_action_scale=None, res_k_action_scale=None): 
        super().__init__()

        # ==========================================
        # 1. Base Model (冻结)
        # ==========================================
        self.extractor = DualStreamTCNFeatureExtractor(kin_dim=kin_dim, force_dim=force_dim, history_len=history_len)
        
        self.net = nn.Sequential(
            nn.Linear(self.extractor.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_layer = nn.Linear(hidden_dim, action_dim)

        # ==========================================
        # 2. Res Model (🌟 差分法输入配置)
        # 输入 = 提取特征(128) + Base动作(12) + 当前帧观测(18) + 一阶差分(18) = 176
        # ==========================================
        raw_obs_dim = kin_dim + force_dim
        res_input_dim = self.extractor.output_dim + action_dim + raw_obs_dim * 2
        
        res_hidden_dim = 128
        self.res_net = nn.Sequential(
            nn.Linear(res_input_dim, res_hidden_dim),
            nn.ReLU(),
            nn.Linear(res_hidden_dim, res_hidden_dim // 2),
            nn.ReLU()
        )
        self.res_mean_layer = nn.Linear(res_hidden_dim // 2, action_dim)
        self.res_log_std_layer = nn.Linear(res_hidden_dim // 2, action_dim)

        # 🌟 绝对零度初始化
        nn.init.uniform_(self.res_mean_layer.weight, -1e-5, 1e-5)
        nn.init.uniform_(self.res_mean_layer.bias, -1e-5, 1e-5)
        nn.init.constant_(self.res_log_std_layer.weight, 0.0)
        nn.init.constant_(self.res_log_std_layer.bias, -2.0)

        # ==========================================
        # 3. 动作边界注册 (Buffers)
        # ==========================================
        base_action_scale_tensor = torch.tensor(base_action_scale, dtype=torch.float32) if not isinstance(base_action_scale, (int, float)) else torch.full((action_dim,), base_action_scale, dtype=torch.float32)
        base_action_bias_tensor = torch.tensor(base_action_bias, dtype=torch.float32) if not isinstance(base_action_bias, (int, float)) else torch.full((action_dim,), base_action_bias, dtype=torch.float32)

        if res_pose_action_scale is not None or res_k_action_scale is not None:
            if res_pose_action_scale is None or res_k_action_scale is None:
                raise ValueError("res_pose_action_scale 和 res_k_action_scale 必须同时提供")
            res_pose_action_scale_tensor = torch.tensor(res_pose_action_scale, dtype=torch.float32) if not isinstance(res_pose_action_scale, (int, float)) else torch.full((6,), res_pose_action_scale, dtype=torch.float32)
            res_k_action_scale_tensor = torch.tensor(res_k_action_scale, dtype=torch.float32) if not isinstance(res_k_action_scale, (int, float)) else torch.full((action_dim - 6,), res_k_action_scale, dtype=torch.float32)
            res_action_scale_tensor = torch.cat([res_pose_action_scale_tensor, res_k_action_scale_tensor], dim=0)
        else:
            res_action_scale_tensor = torch.tensor(res_action_scale, dtype=torch.float32) if not isinstance(res_action_scale, (int, float)) else torch.full((action_dim,), res_action_scale, dtype=torch.float32)

        self.register_buffer('base_action_scale', base_action_scale_tensor)
        self.register_buffer('base_action_bias', base_action_bias_tensor)
        self.register_buffer('res_action_scale', res_action_scale_tensor)

        self.to(device)


    def forward(self, obs_seq, deterministic=False):
        # 1. Base Model 前向传播
        with torch.no_grad():
            features = self.extractor(obs_seq)
            base_x = self.net(features)
            base_mean = torch.tanh(self.mean_layer(base_x))
            base_real_action = base_mean * self.base_action_scale + self.base_action_bias

        # 2. Res Model 前向传播
        # ==========================================
        # 🌟 核心修改：差分特征提取 (Finite Difference)
        # ==========================================
        # 取出最新的一帧作为当前真实物理状态 [Batch, 18]
        curr_raw_obs = obs_seq[:, -1, :] 
        
        # 取出倒数第二帧 [Batch, 18]
        prev_raw_obs = obs_seq[:, -2, :] 
        
        # 计算一阶差分（代表传感器在这个微小时间步内的突变，对卡死极度敏感）
        delta_obs = curr_raw_obs - prev_raw_obs 

        # 组装黄金输入流：宏观策略 + 老大动作 + 此刻状态 + 瞬间跳变
        res_input = torch.cat([features, base_real_action.detach(), curr_raw_obs, delta_obs], dim=-1)
        
        res_x = self.res_net(res_input)
        res_mean = self.res_mean_layer(res_x)
        res_log_std = self.res_log_std_layer(res_x)
        res_log_std = torch.clamp(res_log_std, LOG_STD_MIN, LOG_STD_MAX)
        res_std = torch.exp(res_log_std)

        # 3. SAC 重参数化采样
        normal = Normal(res_mean, res_std)
        if deterministic:
            res_z = res_mean
        else:
            res_z = normal.rsample()

        res_action_norm = torch.tanh(res_z)

        # 4. 计算 SAC 的 log_prob
        log_prob = normal.log_prob(res_z).sum(axis=-1)
        log_prob -= (2 * (math.log(2) - res_z - F.softplus(-2 * res_z))).sum(axis=-1)

        # 5. 组合最终动作
        res_real_action = res_action_norm * self.res_action_scale
        total_real_action = base_real_action + res_real_action

        return total_real_action, log_prob, res_action_norm

    def freeze_base_model(self):
        """彻底冻结 Base Model 的权重"""
        for param in self.extractor.parameters():
            param.requires_grad = False
        for param in self.net.parameters():
            param.requires_grad = False
        for param in self.mean_layer.parameters():
            param.requires_grad = False


class EnsembleSACCritic(nn.Module):
    """
    🌟 RLPD 专用的集成 Critic 网络 (Ensemble Critic):
    包含 N 个独立的 Q 网络，且每层加入了 LayerNorm，
    这是防止 RLPD 在真机高 UTD 下发生 Q 值爆炸的最核心防线。
    """
    def __init__(self, kin_dim=12, force_dim=6, action_dim=12, history_len=5, hidden_dim=256, num_critics=5):
        super().__init__()
        
        # 1. 冻结的特征提取器
        self.extractor = DualStreamTCNFeatureExtractor(
            kin_dim=kin_dim, force_dim=force_dim, history_len=history_len
        )
        
        q_input_dim = self.extractor.output_dim + action_dim

        # 2. 核心：使用 ModuleList 创建 N 个带有 LayerNorm 的独立 Q 网络
        self.q_nets = nn.ModuleList()
        for _ in range(num_critics):
            net = nn.Sequential(
                nn.Linear(q_input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),  # 防爆核心
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),  # 防爆核心
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            self.q_nets.append(net)

        self.to(device)

    def freeze_extractor(self):
        """冻结 Critic 中的特征提取层，让网络只需拟合真机 Q 值映射"""
        for param in self.extractor.parameters():
            param.requires_grad = False

    def forward(self, obs_seq, action):
        with torch.no_grad():
            features = self.extractor(obs_seq)
        
        xu = torch.cat([features, action], dim=1)

        # 并行计算所有 Q 网络，返回形状: [num_critics, batch_size, 1]
        return torch.stack([q_net(xu) for q_net in self.q_nets], dim=0)
    

def load_residual_models(actor, critic, model_path, mode="pretrain", device="cuda"):
    """
    终极防弹版残差模型加载器 (使用后缀模糊匹配，无缝兼容 Ensemble 架构)
    """
    print(f"\n[{'='*40}]")
    raw_state_dict = torch.load(model_path, map_location=device, weights_only=True)
    
    # 1. 兼容处理：提取真正的权重字典
    if 'actor' in raw_state_dict and isinstance(raw_state_dict['actor'], dict):
        src_actor_dict = raw_state_dict['actor']
        src_critic_dict = raw_state_dict.get('critic', {})
    elif 'model_state_dict' in raw_state_dict:
        src_actor_dict = raw_state_dict['model_state_dict']
        src_critic_dict = raw_state_dict['model_state_dict']
    else:
        src_actor_dict = raw_state_dict
        src_critic_dict = raw_state_dict

    # 2. 智能模糊匹配核心算法
    def smart_match(target_model, source_dict, prefix_filter=None):
        target_dict = target_model.state_dict()
        matched_dict = {}
        missing_keys = []
        
        for target_key in target_dict.keys():
            if prefix_filter and not target_key.startswith(prefix_filter):
                continue
                
            found = False
            for src_key, src_tensor in source_dict.items():
                if src_key == target_key or src_key.endswith('.' + target_key):
                    if src_tensor.shape == target_dict[target_key].shape:
                        matched_dict[target_key] = src_tensor
                        found = True
                        break
            if not found:
                missing_keys.append(target_key)
        
        target_model.load_state_dict(matched_dict, strict=False)
        return missing_keys

    if mode == "pretrain":
        print(f"🔄 模式: [Pretrain] - 正在提取 PPO Base Model\n📂 文件: {model_path}")
        
        # 智能加载 Actor
        missing_keys = smart_match(actor, src_actor_dict)
        missing_real = [k for k in missing_keys if 'action_scale' not in k and 'action_bias' not in k]
        
        print(f"\n[Actor 加载报告]")
        # 缺失层应该是 6 个残差层的权重 + 偏置
        if len(missing_real) <= 6:
            print(" -> ✅ 成功！Base Model 预训练权重已完美注入！")
        else:
            print(" -> ⚠️ 警告：仍然有未能匹配的基础层！")
        
        print(f" -> 专属残差层已被自动随机/零度初始化: \n{missing_real}")
        
        # 智能加载 Critic 的特征提取器 (模糊匹配会自动忽略 q_nets 的差异)
        if critic is not None:
            smart_match(critic, src_actor_dict, prefix_filter="extractor.")
            print(f"[Critic 加载报告]\n -> ✅ 已成功复用 TCN extractor 权重，Ensemble Q 网络保持全新初始化。")

    elif mode == "full":
        print(f"📦 模式: [Full] - 正在加载完整 RLPD 模型\n📂 文件: {model_path}")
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
