import os, sys
import time
import csv
import torch
import numpy as np
import inspect
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"
LOG_ROOT = PROJECT_ROOT / "log"

torch.set_float32_matmul_precision('high')

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu",
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path


# 导入 TCN5 版环境与网络
from developsuit.envs.pibot_fc.env_fc_tcnhf2_adm_comp import Env
from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork, PPOValueNetwork
from developsuit.DRL_utils.PPO.Policy import PPO

# 停下torch编译
import torch._dynamo
torch._dynamo.disable()


RBF_NUM_BASIS = 128
RBF_FEATURE_DIM = 6
RBF_PARAMETER_NAMES = ["kx", "ky", "krz", "dx", "dy", "drz"]


def build_placeholder_rbf_config(
    *,
    num_basis,
    parameter_names,
    feature_dim=RBF_FEATURE_DIM,
):
    num_basis = int(num_basis)
    parameter_names = list(parameter_names)
    if num_basis <= 0:
        raise ValueError("`num_basis` must be positive.")
    if not parameter_names:
        raise ValueError("`parameter_names` must not be empty.")

    parameter_index = {name: idx for idx, name in enumerate(parameter_names)}
    centers = np.zeros((num_basis, feature_dim), dtype=np.float32)
    widths = np.tile(
        np.array([[2.0, 2.0, 2.0, 1.0, 1.0, 1.0]], dtype=np.float32),
        (num_basis, 1),
    )
    weights = np.zeros((num_basis, len(parameter_names)), dtype=np.float32)

    # 基函数 0 放在原点附近，保持“无接触 / 轻接触”时几乎不修正。
    # 其余基函数给一版保守的手工先验：
    # 某方向特征大 -> 该方向刚度略降、阻尼略升。
    if num_basis >= 2:
        centers[1, 0] = 3.0  # sx
        if "kx" in parameter_index:
            weights[1, parameter_index["kx"]] = -1.2
        if "dx" in parameter_index:
            weights[1, parameter_index["dx"]] = 5.0
    if num_basis >= 3:
        centers[2, 1] = 3.0  # sy
        if "ky" in parameter_index:
            weights[2, parameter_index["ky"]] = -1.2
        if "dy" in parameter_index:
            weights[2, parameter_index["dy"]] = 5.0
    if num_basis >= 4:
        centers[3, 5] = 0.8  # sr*
        if "krz" in parameter_index:
            weights[3, parameter_index["krz"]] = -1.0
        if "drz" in parameter_index:
            weights[3, parameter_index["drz"]] = 4.0

    return {
        "parameter_names": parameter_names,
        "centers": centers.tolist(),
        "widths": widths.tolist(),
        "weights": weights.tolist(),
    }


RBF_PLACEHOLDER_CONFIG = build_placeholder_rbf_config(
    num_basis=RBF_NUM_BASIS,
    parameter_names=RBF_PARAMETER_NAMES,
)


run_mode = "train"
run_mode = "test"

# 路径设置
# load_file_test = RESULT_ROOT / "warp_train_tcn" / "1002"
load_file_test = RESULT_ROOT / "warp_train_fc" / "128"
# load_name = None
load_name = "_best"
# load_name = "_120"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_FC_wrench_bias_wide_1e5.pt"

show_mode = "show"
show_mode = "no_show"

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = False
# done_stop = True
done_sleep = True
# show_first_episode_wrench_plot = True
show_first_episode_wrench_plot = False
rbf_episode_log_enabled = True
rbf_run_tag = "sim_rbf_probe"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 统一超参数配置 =================
test_episodes = 50
config = {
    'num_envs': 2048,

    # 🌟 【架构升级】：替换原本的 obs_dim，显式定义 TCN 时序结构
    'history_len': 8,          # 5 步历史视野 (50ms)
    'kin_obs_dim': None,
    'force_obs_dim': None,
    'single_obs_dim': None,      # 单帧维度 (12维运动学直通 + 6维力觉TCN)
    'action_dim': None,
    'action_min': np.array([-0.01] * 6 + [50.0] * 6, dtype=np.float32),
    'action_max': np.array([0.01] * 6 + [200.0] * 6, dtype=np.float32),
    'hidden_dim': 256,

    'num_steps': 1000, 
    'step_max': 2000,

    'ppo_epoch': 5, 
    'mini_batch_size': 32768,  # 8 个 batch，共更新 24 次

    # 学习率保持平稳
    'actor_lr': 3e-5,
    'critic_lr': 1e-4,
    'gamma': 0.96,
    'gae_lambda': 0.95,
    'min_lr': 6e-6,
    'entropy_coef': 3e-3,
    'target_kl': 0.05,

    'max_episodes': 300,
    'env_load_path': env_load_path,
    
    'sensor_alpha': 0.11,
    'ctrl_alpha': 0.12,
    'admittance_dt': 0.01,
    'rl_dt': 0.01,
    'admittance_action_damping_scale': 3.5,
    'admittance_controller': {
        'md': [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        'dd': [300.0, 300.0, 300.0, 250.0, 250.0, 250.0],
        'kd': [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        'max_translational_error_m': 0.2,
        'max_rotational_error_rad': 0.15,
        'max_translational_speed_mps': 0.05,
        'max_rotational_speed_radps': 0.2,
    },

    'if_vise_open_rdm': False,
    "vise_open_dis": 0.0055,
    'if_vise_base_rdm': False,
    'vise_base_pos_range': np.array([[-0.01, 0.01], [-0.01, 0.01], [-5 /180 * np.pi, 5 /180 * np.pi]]),
    "noise_v_linear": 0.0,
    "noise_v_angular": 0.0, # 初始化时，添加的速度噪音

    'obs_noise_range': 0.0015,  # 注入正负 2 毫米的最大视觉标定误差
    'camera_jitter_pos': 5e-5,  # 每步都施加
    'obs_ori_noise_range': 0.01,
    'camera_jitter_ori': 5e-4,

    'wrench_noise_std': np.array([0.5, 0.5, 0.5, 0.2, 0.2, 0.2]),
    'wrench_drift_range': np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
    'max_delay_steps': 1,
    'rbf_admittance_compensation': {
        'enabled': True,
        'apply_to_control': True,
        'parameter_names': RBF_PLACEHOLDER_CONFIG['parameter_names'],
        'feature_force_weights': [1.0, 1.0, 1.0],
        'feature_velocity_weights': [1.0, 1.0, 1.0],
        'feature_torque_weights': [1.0, 1.0, 1.0],
        'feature_angular_velocity_weights': [1.0, 1.0, 1.0],
        'contact_force_norm_threshold': 3.0,
        'contact_torque_norm_threshold': 0.3,
        'contact_feature_norm_threshold': 0.0,
        'normalize_basis': True,
        'regress_to_nominal_when_inactive': True,
        'centers': RBF_PLACEHOLDER_CONFIG['centers'],
        'widths': RBF_PLACEHOLDER_CONFIG['widths'],
        'weights': RBF_PLACEHOLDER_CONFIG['weights'],
        'gamma': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        'lambda': [0.08, 0.08, 0.08, 0.12, 0.12, 0.12],
        'inactive_lambda': [0.12, 0.12, 0.12, 0.18, 0.18, 0.18],
        'delta_max': [2.0, 2.0, 2.0, 8.0, 8.0, 8.0],
        'theta_min': [50.0, 50.0, 50.0, 60.0, 60.0, 60.0],
        'theta_max': [220.0, 220.0, 220.0, 600.0, 600.0, 600.0],
    },

    'controller_gain_mode': 'fixed',  # 'default' / 'randomize' / 'fixed'
    'controller_gain_rand_enabled': run_mode == "train",  # 兼容旧配置；未显式指定 mode 时才会用到
    'controller_kp_range': [4000.0, 6000.0],
    'controller_damping_ratio_range': [0.32, 0.5],
    'controller_gain_integral_scale': 0.0,
    'controller_kp_fixed': 4000.0,  # 当 mode='fixed' 时生效
    'controller_damping_ratio_fixed': 0.45,  # 当 mode='fixed' 时生效
}
def show_first_episode_wrench_plot_figure(step_ids, xwrench_list, xwrench_clean_list):
    xwrench_array = np.asarray(xwrench_list, dtype=np.float32)
    xwrench_clean_array = np.asarray(xwrench_clean_list, dtype=np.float32)
    labels = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]

    fig1, ax1 = plt.subplots(figsize=(10, 5), dpi=150)
    for dim, label in enumerate(labels):
        ax1.plot(step_ids, xwrench_array[:, dim], label=label, linewidth=1.5)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("xwrench")
    ax1.set_title("First Episode xwrench Trace")
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=3)
    fig1.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(10, 5), dpi=150)
    for dim, label in enumerate(labels):
        ax2.plot(step_ids, xwrench_clean_array[:, dim], label=label, linewidth=1.5)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("xwrench_clean")
    ax2.set_title("First Episode xwrench_clean Trace")
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=3)
    fig2.tight_layout()

    plt.show()


class VectorRangeTracker:
    def __init__(self):
        self._stats = {}

    def update(self, name, values):
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if name not in self._stats:
            self._stats[name] = {
                "min": values.copy(),
                "max": values.copy(),
                "absmax": np.abs(values).copy(),
                "mean_sum": values.astype(np.float64, copy=True),
            }
        else:
            stat = self._stats[name]
            stat["min"] = np.minimum(stat["min"], values)
            stat["max"] = np.maximum(stat["max"], values)
            stat["absmax"] = np.maximum(stat["absmax"], np.abs(values))
            stat["mean_sum"] += values

    def finalize(self, num_samples):
        result = {}
        for name, stat in self._stats.items():
            mean = (
                stat["mean_sum"] / max(int(num_samples), 1)
            ).astype(np.float32, copy=False)
            result[name] = {
                "min": stat["min"].copy(),
                "max": stat["max"].copy(),
                "absmax": stat["absmax"].copy(),
                "mean": mean.copy(),
            }
        return result


class EpisodeRBFRecorder:
    VECTOR_KEYS = (
        "rbf_wrench_local",
        "rbf_velocity_error_local",
        "rbf_feature_z",
        "rbf_k_applied",
        "k_target",
    )

    def __init__(self):
        self.range_tracker = VectorRangeTracker()
        self.num_steps = 0
        self.contact_steps = 0
        self.max_force_norm = 0.0
        self.max_torque_norm = 0.0
        self.max_feature_norm = 0.0
        self.max_velocity_error_norm = 0.0

    def update(self, info):
        self.num_steps += 1
        if bool(info.get("rbf_contact_active", False)):
            self.contact_steps += 1

        for key in self.VECTOR_KEYS:
            if key in info:
                self.range_tracker.update(key, info[key])

        wrench_local = np.asarray(info.get("rbf_wrench_local", np.zeros(6)), dtype=np.float32).reshape(6)
        vel_err_local = np.asarray(info.get("rbf_velocity_error_local", np.zeros(6)), dtype=np.float32).reshape(6)
        feature_z = np.asarray(info.get("rbf_feature_z", np.zeros(6)), dtype=np.float32).reshape(6)

        self.max_force_norm = max(self.max_force_norm, float(np.linalg.norm(wrench_local[:3])))
        self.max_torque_norm = max(self.max_torque_norm, float(np.linalg.norm(wrench_local[3:])))
        self.max_feature_norm = max(self.max_feature_norm, float(np.linalg.norm(feature_z)))
        self.max_velocity_error_norm = max(self.max_velocity_error_norm, float(np.linalg.norm(vel_err_local)))

    def build_summary(self, *, episode_idx, episode_reward, info):
        stats = self.range_tracker.finalize(self.num_steps)
        summary = {
            "episode": int(episode_idx),
            "steps": int(self.num_steps),
            "reward": float(episode_reward),
            "is_success": bool(info.get("is_success", False)),
            "contact_steps": int(self.contact_steps),
            "contact_ratio": float(self.contact_steps / max(self.num_steps, 1)),
            "max_force_norm": float(self.max_force_norm),
            "max_torque_norm": float(self.max_torque_norm),
            "max_feature_norm": float(self.max_feature_norm),
            "max_velocity_error_norm": float(self.max_velocity_error_norm),
        }

        for key, stat in stats.items():
            values_mean = stat["mean"]
            values_min = stat["min"]
            values_max = stat["max"]
            values_absmax = stat["absmax"]
            for idx in range(values_mean.shape[0]):
                summary[f"{key}_mean_{idx}"] = float(values_mean[idx])
                summary[f"{key}_min_{idx}"] = float(values_min[idx])
                summary[f"{key}_max_{idx}"] = float(values_max[idx])
                summary[f"{key}_absmax_{idx}"] = float(values_absmax[idx])

        return summary


def write_episode_rbf_summary_csv(output_path, rows):
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_episode_rbf_summary(summary):
    print(
        "   [RBF汇总] "
        f"contact_ratio={summary['contact_ratio']:.3f} | "
        f"max_force_norm={summary['max_force_norm']:.3f} | "
        f"max_torque_norm={summary['max_torque_norm']:.3f} | "
        f"max_feature_norm={summary['max_feature_norm']:.3f} | "
        f"max_vel_err_norm={summary['max_velocity_error_norm']:.3f}"
    )
    print(
        "   [RBF区间] "
        f"z_absmax={np.array2string(np.array([summary.get(f'rbf_feature_z_absmax_{i}', 0.0) for i in range(6)]), precision=3)} | "
        f"vel_err_absmax={np.array2string(np.array([summary.get(f'rbf_velocity_error_local_absmax_{i}', 0.0) for i in range(6)]), precision=3)} | "
        f"wrench_absmax={np.array2string(np.array([summary.get(f'rbf_wrench_local_absmax_{i}', 0.0) for i in range(6)]), precision=3)}"
    )

def main():
    # ================= 2. 实例化对象 =================
    # 初始化环境 (注意：请确保 Env 实例化符合你现在的封装，这里默认用你传参的方式)
    env = Env(show_mode=show_mode, config=config)

    # 从环境中读取 TCN 观测结构
    config['obs_dim'] = env.obs_dim
    config['kin_obs_dim'] = env.kin_obs_dim
    config['force_obs_dim'] = env.force_obs_dim
    config['single_obs_dim'] = env.single_obs_dim
    config['history_len'] = env.history_len
    config['action_dim'] = env.action_dim
    config['action_range'] = env.action_range

    # ==========================================
    # 从环境中读取 action_range，并转换为 scale 和 bias
    # scale = (max - min) / 2
    # bias  = (max + min) / 2
    # ==========================================
    action_min, action_max = env.action_range
    action_scale = (action_max - action_min) / 2.0
    action_bias = (action_max + action_min) / 2.0

    # 打印出来确认一下是否正确
    print(f"动作放缩 Scale: {action_scale}")
    print(f"动作偏置 Bias: {action_bias}")

    # 实例化网络
    actor = ActorNetwork(
        kin_dim=config['kin_obs_dim'],
        force_dim=config['force_obs_dim'],
        action_dim=config['action_dim'],
        history_len=config['history_len'],
        hidden_dim=config['hidden_dim'],
        action_scale=action_scale,
        action_bias=action_bias
    )
    critic = PPOValueNetwork(
        kin_dim=config['kin_obs_dim'],
        force_dim=config['force_obs_dim'],
        history_len=config['history_len'],
        hidden_dim=config['hidden_dim']
    )

    # 实例化算法与数据池
    policy = PPO(
        actor=actor,
        critic=critic,
        actor_lr=config['actor_lr'],
        critic_lr=config['critic_lr'],
        ppo_epoch=config['ppo_epoch'],
        mini_batch_size=config['mini_batch_size'],
        device=device,
        use_compile=False
    )

    # ================= 3. 执行模式 =================
    print(f"========== 开始测试模式 (设备: {device}) ==========")
    try:
        policy.load_net(load_file_test, name=load_name)
        policy.actor.action_scale.copy_(
            torch.as_tensor(
                action_scale,
                dtype=policy.actor.action_scale.dtype,
                device=policy.actor.action_scale.device,
            )
        )
        policy.actor.action_bias.copy_(
            torch.as_tensor(
                action_bias,
                dtype=policy.actor.action_bias.dtype,
                device=policy.actor.action_bias.device,
            )
        )
        print(f"✅ 成功加载测试模型: {load_file_test}/actor{load_name if load_name else ''}.pth")
        print(f"已按当前脚本的 action_range 覆盖 Actor 动作缩放: scale[0]={policy.actor.action_scale[0].item():.4f}, bias[0]={policy.actor.action_bias[0].item():.4f}")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    if env_load_path:
        env.load_environment_state(env_load_path)

    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    episode_rbf_summaries = []
    episode_rbf_log_path = (
        LOG_ROOT
        / "rbf_episode_logs"
        / f"{Path(__file__).stem}_{rbf_run_tag}_{run_stamp}.csv"
    )
    
    first_episode_step_ids = []
    first_episode_xwrench = []
    first_episode_xwrench_clean = []

    for episode in range(1, test_episodes + 1):
        env.reset(if_reset_data=True, if_vise_open_rdm=config.get('if_vise_open_rdm'), if_vise_base_rdm=config.get('if_vise_base_rdm'))
        obs = env.get_observation()
        episode_reward = 0.0
        max_steps = env.step_max if hasattr(env, 'step_max') else config.get('num_steps', 500)
        episode_rbf_recorder = EpisodeRBFRecorder()

        print(f"env.xpose: {env.xpose}, env.qvel: {env.arm_qvel}")

        print(f"\n--- 开始测试回合 {episode}/{test_episodes} ---")

        for step in range(max_steps):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).view(
                1, config['history_len'], config['single_obs_dim']
            )
            real_action_t, _, _ = policy.get_actions(obs_tensor, deterministic=deterministic_test)
            action_np = real_action_t.cpu().numpy().squeeze()
            policy_k = np.asarray(action_np[6:12], dtype=np.float32)

            # action_np = np.array([0, 0, 0, 0, 0, 0, 200, 200, 200, 200, 200, 200])

            # ==========================================
            # 【修改】：加入简单的 IK 计算异常保护
            # 防止由于极端网络输出导致的 IK 数学解崩溃中断测试
            # ==========================================
            try:
                next_obs, reward, done, info = env.step(action_np)

            except Exception as e:
                print(f"   [警告] 物理引擎步进异常 (可能是 IK 无解): {e}")
                done = True
                next_obs = obs
                info = {'is_success': False, 'ik_fail': True, 'pos_err': 99.0, 'force_norm': 0.0, 'ori_err': 99.0}
                reward = -100.0

            k_target = np.asarray(info.get('k_target', info.get('k', policy_k)), dtype=np.float32)
            k_apply = np.asarray(info.get('rbf_k_applied', info.get('k_applied_final', k_target)), dtype=np.float32)
            rbf_z = np.asarray(info.get('rbf_feature_z', np.zeros(6, dtype=np.float32)), dtype=np.float32)
            rbf_delta = np.asarray(info.get('rbf_delta_theta_selected', np.zeros(0, dtype=np.float32)), dtype=np.float32)
            print(
                f"   步数: {step:03d}/{max_steps} | "
                f"policy_k: {np.array2string(policy_k, precision=3)} | "
                f"k_target: {np.array2string(k_target, precision=3)} | "
                f"k_apply: {np.array2string(k_apply, precision=3)} | "
                f"rbf_contact: {info.get('rbf_contact_active', False)} | "
                f"rbf_z: {np.array2string(rbf_z, precision=3)} | "
                f"rbf_delta: {np.array2string(rbf_delta, precision=3)}"
            )

            if episode == 1:
                current_xwrench = np.asarray(env.xwrench_eef_left, dtype=np.float32).copy()
                current_xwrench_clean = np.asarray(env.xwrench_clean, dtype=np.float32).copy()
                first_episode_step_ids.append(step)
                first_episode_xwrench.append(current_xwrench)
                first_episode_xwrench_clean.append(current_xwrench_clean)

            episode_reward += reward
            if rbf_episode_log_enabled:
                episode_rbf_recorder.update(info)
            obs = next_obs

            if done:
                print("-" * 60)
                is_success = info.get('is_success', False)
                final_pos_err = info.get('pos_err', 0.0)
                final_ori_err = info.get('ori_err', 0.0)
                final_force_norm = info.get('force_norm', 0.0)
                if is_success:
                    print(f"✅ 回合 {episode} 成功！总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                else:
                    print(f"❌ 回合 {episode} 失败。总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                    print(
                        f"   最终状态 -> 位置误差: {final_pos_err:.4f}m, 姿态误差: {final_ori_err:.4f}rad, 接触力: {final_force_norm:.2f}N")

                if info.get('ik_fail', False):
                    print("   失败原因: 触发 IK 无解边界保护")

                if info.get('drop_fail', False):
                    print("   失败原因: 物体掉落 / 抓取力不足")

                if rbf_episode_log_enabled:
                    episode_summary = episode_rbf_recorder.build_summary(
                        episode_idx=episode,
                        episode_reward=episode_reward,
                        info=info,
                    )
                    episode_rbf_summaries.append(episode_summary)
                    print_episode_rbf_summary(episode_summary)

                if done_sleep:
                    time.sleep(1.0)

                if done_stop:
                    input("按 Enter 键继续下一次测试...")

                break

        if episode == 1 and show_first_episode_wrench_plot and first_episode_step_ids:
            show_first_episode_wrench_plot_figure(
                first_episode_step_ids,
                first_episode_xwrench,
                first_episode_xwrench_clean,
            )

    if rbf_episode_log_enabled and episode_rbf_summaries:
        write_episode_rbf_summary_csv(episode_rbf_log_path, episode_rbf_summaries)
        print(f"\nRBF 每回合统计已保存到: {episode_rbf_log_path}")

if __name__ == '__main__':
    main()
