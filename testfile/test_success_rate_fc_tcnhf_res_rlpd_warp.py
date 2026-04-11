import os
import sys
import time
import torch
import numpy as np
from pathlib import Path

# 路径设置 (根据你的实际项目结构调整)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"

torch.set_float32_matmul_precision('high')

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu"
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path

import torch._dynamo
torch._dynamo.disable()

# ==========================================
# 导入 Warp 环境与 RLPD 残差网络模块
# ==========================================
from developsuit.DRL_utils.RLPD.Policy import RLPD
from developsuit.DRL_utils.NN.TCN_nn2_res_rlpd import ResidualSACActor, EnsembleSACCritic
from developsuit.envs.pibot_fc.env_warp_fc_tcnhf1 import Env as WarpEvalEnv

# ==========================================
# 🎯 核心测试参数配置
# ==========================================
# 默认对齐 Train_fc_tcnhf1_res_rlpd.py 的 Warp 评估配置
TOTAL_TEST_EPISODES = 2500
NUM_ENVS = 2500

load_file_test = RESULT_ROOT / "dm_rlpd_res_train" / "101"
load_name = "_best"
env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_FC_1e5.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# EVAL_VISE_BASE_POS_RANGE = np.array(
#     [[-0.01, 0.01], [-0.01, 0.01], [-5 / 180 * np.pi, 5 / 180 * np.pi]],
#     dtype=np.float32,
# )

EVAL_VISE_BASE_POS_RANGE = np.array(
    [[-0.03, 0.03], [-0.03, 0.03], [-10 / 180 * np.pi, 10 / 180 * np.pi]],
    dtype=np.float32,
)

config = {
    "num_envs": NUM_ENVS,

    "history_len": 5,
    "kin_obs_dim": None,
    "force_obs_dim": None,
    "single_obs_dim": None,
    "action_dim": None,
    "hidden_dim": 256,

    "res_action_ratio": 0.2,
    "step_max": 200,
    "num_critics": 5,

    "env_load_path": env_load_path,
    "if_reset_data": env_load_path is not None,

    "sensor_alpha": 0.11,
    "ctrl_alpha": 0.12,
    "admittance_dt": 0.01,
    "rl_dt": 0.05,

    "if_vise_open_rdm": False,
    "vise_open_dis": 0.005,
    "if_vise_base_rdm": True,
    "vise_base_pos_range": np.array(EVAL_VISE_BASE_POS_RANGE, copy=True),
    "noise_v_linear": 0.0,
    "noise_v_angular": 0.0,

    "obs_noise_range": 0.01,
    "camera_jitter_pos": 0.0001,
    "obs_ori_noise_range": 0.03,
    "camera_jitter_ori": 0.001,

    "wrench_noise_std": np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    "wrench_drift_range": np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    "max_delay_steps": 1,
}


def main():
    print(f"========== 🚀 开始 RLPD 残差 Warp 并行测试模式 (设备: {device}) ==========")
    print(f"目标测试总数: {TOTAL_TEST_EPISODES} 局 | 当前并行容量: {NUM_ENVS} 局/批")

    env = WarpEvalEnv(num_envs=NUM_ENVS, show_mode="no_show", config=config)
    if config.get("env_load_path"):
        env.load_environment_state(config["env_load_path"])

    config["kin_obs_dim"] = env.kin_obs_dim
    config["force_obs_dim"] = env.force_obs_dim
    config["single_obs_dim"] = env.single_obs_dim
    config["obs_shape"] = (config["history_len"], config["single_obs_dim"])
    config["action_dim"] = env.action_dim
    config["action_range"] = env.action_range

    action_min, action_max = env.action_range
    base_action_scale = (action_max - action_min) / 2.0
    base_action_bias = (action_max + action_min) / 2.0
    res_action_scale = base_action_scale * config["res_action_ratio"]

    print(f"Base 动作放缩 Scale: {base_action_scale[0]} ...")
    print(f"Base 动作偏置 Bias: {base_action_bias[0]} ...")
    print(f"残差动作 Scale: {res_action_scale[0]} ...")

    actor = ResidualSACActor(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
        base_action_scale=base_action_scale,
        base_action_bias=base_action_bias,
        res_action_scale=res_action_scale,
    )
    critic = EnsembleSACCritic(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
        num_critics=config["num_critics"],
    )

    policy = RLPD(
        actor=actor,
        critic=critic,
        actor_lr=0.0,
        critic_lr=0.0,
        alpha_lr=0.0,
        action_dim=config["action_dim"],
        batch_size=1,
        gamma=0.98,
        tau=0.005,
        device=device,
        l2_reg_coef=0.0,
        use_compile=False,
    )

    try:
        policy.load_net(load_file_test, name=load_name)
        print(f"✅ 成功加载测试模型: {load_file_test}/actor{load_name if load_name else ''}.pth")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    # 设置为评估模式
    policy.prep_rollout()

    # ==========================================
    # 🎮 并行测试主循环
    # ==========================================
    total_successes = 0
    total_fail_reasons = {
        "ik_fail": 0,
        "drop_fail": 0,
        "runaway_fail": 0,
        "timeout_fail": 0,
    }
    step_count = 0

    start_time = time.time()
    total_batches = int(np.ceil(TOTAL_TEST_EPISODES / NUM_ENVS))

    completed_episodes = 0
    for batch_idx in range(total_batches):
        batch_target = min(NUM_ENVS, TOTAL_TEST_EPISODES - completed_episodes)
        eval_mask = torch.zeros(NUM_ENVS, dtype=torch.bool, device=device)
        eval_mask[:batch_target] = True
        retired_mask = torch.zeros(NUM_ENVS, dtype=torch.bool, device=device)
        batch_successes = 0

        env.reset(
            if_reset_data=config["if_reset_data"],
            if_vise_open_rdm=config["if_vise_open_rdm"],
            if_vise_base_rdm=config["if_vise_base_rdm"],
        )
        flat_obs = env.get_observation()
        obs = flat_obs.view(NUM_ENVS, config["history_len"], config["single_obs_dim"])

        while not torch.all(retired_mask[eval_mask]):
            actions = policy.get_actions(obs, deterministic=True)

            flat_next_obs, reward, done, info = env.step(actions, if_change_k=True)
            next_obs = flat_next_obs.view(NUM_ENVS, config["history_len"], config["single_obs_dim"])
            step_count += 1

            done_mask = done.bool()
            new_done_mask = done_mask & eval_mask & (~retired_mask)

            if new_done_mask.any():
                newly_finished = new_done_mask.sum().item()
                newly_success = info["is_success"][new_done_mask].sum().item()
                batch_successes += newly_success

                ik_fail_count = info["ik_fail"][new_done_mask].sum().item()
                drop_fail_count = info["drop_fail"][new_done_mask].sum().item()
                runaway_fail_count = info.get(
                    "runaway_fail",
                    torch.zeros_like(done_mask, dtype=torch.bool, device=device),
                )[new_done_mask].sum().item()
                timeout_fail_count = newly_finished - newly_success - ik_fail_count - drop_fail_count - runaway_fail_count

                total_fail_reasons["ik_fail"] += ik_fail_count
                total_fail_reasons["drop_fail"] += drop_fail_count
                total_fail_reasons["runaway_fail"] += runaway_fail_count
                total_fail_reasons["timeout_fail"] += timeout_fail_count

                retired_mask = retired_mask | new_done_mask

                env.reset(
                    if_reset_data=config["if_reset_data"],
                    if_vise_open_rdm=config["if_vise_open_rdm"],
                    if_vise_base_rdm=config["if_vise_base_rdm"],
                    env_mask=new_done_mask,
                )
                flat_next_obs = env.get_observation()
                next_obs = flat_next_obs.view(NUM_ENVS, config["history_len"], config["single_obs_dim"])

                current_completed = completed_episodes + retired_mask[eval_mask].sum().item()
                current_total_success = total_successes + batch_successes
                current_sr = (current_total_success / current_completed) * 100
                print(
                    f"[Batch {batch_idx + 1}/{total_batches}] "
                    f"[{current_completed:04d}/{TOTAL_TEST_EPISODES}] 局已测完 | "
                    f"本步新完成: {newly_finished} | 本步成功: {newly_success} | "
                    f"当前成功率: {current_sr:.2f}%"
                )

            obs = next_obs

        completed_episodes += batch_target
        total_successes += batch_successes
        batch_sr = (batch_successes / batch_target) * 100
        print(f"批次 {batch_idx + 1}/{total_batches} 完成 | 批次成功率: {batch_sr:.2f}% ({batch_successes}/{batch_target})")

    # ==========================================
    # 📊 输出最终报告
    # ==========================================
    elapsed_time = time.time() - start_time
    final_success_rate = (total_successes / TOTAL_TEST_EPISODES) * 100

    print("\n" + "="*60)
    print("🏆 测试任务圆满结束！")
    print(f"⏱️  总耗时: {elapsed_time:.2f} 秒")
    print(f"🔁 总物理步数: {step_count} 步")
    print(f"🎯 最终成功率: {final_success_rate:.2f}% ({total_successes}/{TOTAL_TEST_EPISODES})")
    print(
        "📉 失败分布: "
        f"IK {total_fail_reasons['ik_fail']} | "
        f"掉落 {total_fail_reasons['drop_fail']} | "
        f"逃逸 {total_fail_reasons['runaway_fail']} | "
        f"超时 {total_fail_reasons['timeout_fail']}"
    )
    print("="*60 + "\n")

if __name__ == '__main__':
    # 强制不分配过多 CPU 线程，Warp 全在 GPU 上跑
    torch.set_num_threads(1) 
    main()
