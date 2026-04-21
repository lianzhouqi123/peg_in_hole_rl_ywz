import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"

from developsuit.envs.pibot_base_env.pibotenv_FC_HF import PiBotEnv


env_load_path = RESULT_ROOT / "demo_grasp_stock_left" / "state_pre_put_5cm.npz"
target_load_path = env_load_path.with_name(env_load_path.stem + "_target.npz")

config = {
    "vise_base_pos_range": np.array(
        [[-0.05, 0.05], [-0.05, 0.05], [-5 / 180 * np.pi, 5 / 180 * np.pi]],
        dtype=np.float32,
    ),
    "stock_pose_init_range": np.array([[-0.005, 0.015]], dtype=np.float32),
    "step_per_ik": 10,
    "step_move_max": 0.0003,
    "joint_step_max": np.deg2rad(0.05),
    "vise_open_dis": 0.0055,
    "wrench_noise_std": np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1], dtype=np.float32),
    "wrench_drift_range": np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1], dtype=np.float32),
}


def run_basic_env_once(show_mode="no_show", timestep_control=0.01, hold_steps=1000):
    env = PiBotEnv(show_mode=show_mode, timestep_control=timestep_control, config=config)

    if env_load_path:
        env.load_environment_state(env_load_path)

    env.reset(if_reset_data=True, if_vise_open_rdm=False, if_vise_base_rdm=False)

    target_q = env.arm_qpos[0:7].copy()
    target_x = env.xpose[0].copy()
    if target_load_path.exists():
        target_data = np.load(target_load_path)
        if "target_q" in target_data:
            target_q = np.asarray(target_data["target_q"], dtype=np.float64).reshape(-1)
        if "target_x" in target_data:
            target_x = np.asarray(target_data["target_x"], dtype=np.float64).reshape(-1)

    print("========== Basic FC dm_control Demo Start ==========")
    print(f"Loaded state: {env_load_path}")
    print(f"Loaded target: {target_load_path if target_load_path.exists() else 'None'}")
    print(f"hold_steps={hold_steps}, timestep_control={timestep_control}")
    print(f"target_q={np.array2string(target_q, precision=4)}")
    print(f"target_x={np.array2string(target_x, precision=4)}")

    episode_start = time.perf_counter()
    steps_executed = 0

    for step in range(hold_steps):
        t_step_start = time.perf_counter()

        env.ctrl_touch(joints=target_q, de=0.06, fd=45)
        env.physics_step()

        steps_executed += 1

        t_step_end = time.perf_counter()
        step_fps = 1.0 / max(t_step_end - t_step_start, 1e-8)

        if step % 50 == 0:
            print(f"[Step {step}] Step Hz: {step_fps:.1f} | Total FPS: {step_fps:.1f}")

    total_duration = time.perf_counter() - episode_start
    avg_step_fps = steps_executed / max(total_duration, 1e-8)

    print("-" * 50)
    print(f"Run Finished in {total_duration:.2f}s")
    print(f"Total Steps: {steps_executed}")
    print(f"Average Step Rate: {avg_step_fps:.2f} Hz")
    print(f"Total Throughput (FPS): {avg_step_fps:.2f} frames/sec")
    print(f"Final arm_q={np.array2string(env.arm_qpos[0:7], precision=4)}")
    print(f"Final xpose={np.array2string(env.xpose[0], precision=4)}")
    print(f"Final xwrench={np.array2string(env.xwrench_eef_left, precision=4)}")
    print("-" * 50)

    return env


if __name__ == "__main__":
    run_basic_env_once(show_mode="no_show", timestep_control=0.01)
