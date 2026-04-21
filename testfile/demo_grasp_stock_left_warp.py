import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from developsuit.envs.pibot_base_env.pibotenv_FC_HF_warp import PiBotEnv


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env_num = 10000

# 随机域：[X偏移, Y偏移, Z悬停高度+Z扰动, [圆锥倾角分段点(rad), 圆锥倾角上限(rad)]]
pos_rdm_range = torch.tensor(
    [[-0.02, 0.02], [-0.02, 0.02], [0.05, 0.07], [3 / 180 * np.pi, 7 / 180 * np.pi]],
    device=device,
)
config = {
    "vise_base_pos_range": np.array(
        [[-0.05, 0.05], [-0.05, 0.05], [-5 / 180 * np.pi, 5 / 180 * np.pi]],
        dtype=np.float32,
    ),
    "stock_pose_init_range": np.array([[-0.005, 0.015]], dtype=np.float32),
    "step_per_ik": 10,
    "step_move_max": 0.0003,
    "vise_open_dis": 0.0055,
    "wrench_noise_std": np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1], dtype=np.float32),
    "wrench_drift_range": np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1], dtype=np.float32),
}


def _format_duration(seconds):
    seconds = max(float(seconds), 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds - hours * 3600 - minutes * 60
    if hours > 0:
        return f"{hours:d}h {minutes:02d}m {secs:05.2f}s"
    if minutes > 0:
        return f"{minutes:d}m {secs:05.2f}s"
    return f"{secs:.2f}s"


def _sample_grasp_pose_with_z_offset(base_pose, pose_range):
    sampled_pose = base_pose.clone()
    sampled_pose[:, 2].uniform_(float(pose_range[0, 0]), float(pose_range[0, 1]))
    sampled_pose[:, 2] += base_pose[:, 2]
    return sampled_pose


def run_multi_env_demo(env_num=env_num, timestep_control=0.01):
    """
    使用 FC 版本基础环境，直接并行跑 env_num 个环境，不保存状态池。
    """
    total_demo_start = time.perf_counter()
    print(f"🚀 准备并行运行 {env_num} 个环境...")

    my_env = PiBotEnv(
        num_envs=env_num,
        show_mode="no_show",
        timestep_control=timestep_control,
        config=config,
    )
    my_env.reset(if_vise_base_rdm=True)

    target_arm_q = my_env.arm_qpos[:, 0:6].clone()
    target_q = torch.cat([target_arm_q, my_env.arm_qpos[:, 6:7].clone()], dim=-1)
    target_x = my_env.xpose_left.clone()

    def sub_step_move(target_x_end, max_steps, gripper_val, use_touch_ctrl=False, f_grp=0, if_ik=True, stage_name=""):
        nonlocal target_x, target_q, target_arm_q

        done_mask = torch.zeros(env_num, dtype=torch.bool, device=device)
        step_per_ik = int(config["step_per_ik"])
        step_move_max = float(config["step_move_max"])

        stage_start = time.perf_counter()
        steps_executed = 0

        for ii in range(max_steps):
            t_step_start = time.perf_counter()

            if (ii % step_per_ik == 0 and if_ik) or ii == 0:
                diff = target_x_end[:, 0:3] - target_x[:, 0:3]
                dist = torch.norm(diff, dim=-1, keepdim=True)
                step_dist = step_per_ik * step_move_max
                can_move = (dist > step_dist).float()
                new_pos = target_x[:, 0:3] + (diff / (dist + 1e-8)) * step_dist
                target_x[:, 0:3] = can_move * new_pos + (1.0 - can_move) * target_x_end[:, 0:3]
                target_x[:, 3:7] = target_x_end[:, 3:7]

                target_arm_q = my_env.ikine_analytical_left_torch(target_x)
                new_target_q = torch.cat(
                    [
                        target_arm_q,
                        torch.full((env_num, 1), float(gripper_val), device=device),
                    ],
                    dim=-1,
                )
                target_q = torch.where(done_mask.unsqueeze(-1), target_q, new_target_q)

            if use_touch_ctrl:
                my_env.touch_ctrl(joints=target_q, de=0.06, fd=f_grp)
            else:
                my_env.ctrl(joints=target_q)

            my_env.physics_step()
            steps_executed += 1

            t_step_end = time.perf_counter()
            step_fps = 1.0 / max(t_step_end - t_step_start, 1e-8)
            total_fps = step_fps * env_num
            if ii > 0 and ii % 100 == 0:
                print(f"[SubStep {ii}] Step Hz: {step_fps:.1f} | Total FPS: {total_fps:.1f}")

        duration = time.perf_counter() - stage_start
        avg_step_fps = steps_executed / max(duration, 1e-8)
        avg_total_fps = avg_step_fps * env_num
        print(
            f"[Stage] {stage_name or 'unnamed'} finished in {duration:.2f}s | "
            f"steps={steps_executed} | avg Hz={avg_step_fps:.2f} | Total FPS={avg_total_fps:.2f}"
        )

    print("1. Starting to move above stock...")
    target_end = my_env.grasp_pose + torch.tensor([0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=device)
    sub_step_move(target_end, 100, gripper_val=0.0, stage_name="approach_stock_front")

    sampled_grasp_pose = _sample_grasp_pose_with_z_offset(
        my_env.grasp_pose.clone(),
        config["stock_pose_init_range"],
    )
    target_end = sampled_grasp_pose + torch.tensor([0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=device)
    sub_step_move(target_end, 2000, gripper_val=0.0, stage_name="approach_sampled_stock")

    print("2. Reached above stock, starting to move to the side...")
    target_end = sampled_grasp_pose.clone()
    sub_step_move(target_end, 800, gripper_val=0.0, stage_name="move_to_stock_side")

    print("3. Reached side of stock, starting to grasp...")
    sub_step_move(target_end, 500, gripper_val=0.065, use_touch_ctrl=True, f_grp=5, if_ik=False, stage_name="soft_grasp")
    sub_step_move(target_end, 500, gripper_val=0.065, use_touch_ctrl=True, f_grp=45, if_ik=False, stage_name="firm_grasp")

    print("4. Grasped stock, starting to lift...")
    target_end = my_env.xpose_left.clone() + torch.tensor([0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0], device=device)
    sub_step_move(target_end, 500, gripper_val=0.065, use_touch_ctrl=True, f_grp=45, stage_name="lift_stock")

    print("5. Lifted stock, moving above insertion point...")
    pos_noise = torch.zeros((env_num, 3), device=device)
    pos_noise[:, 0].uniform_(pos_rdm_range[0, 0], pos_rdm_range[0, 1])
    pos_noise[:, 1].uniform_(pos_rdm_range[1, 0], pos_rdm_range[1, 1])
    pos_noise[:, 2].uniform_(pos_rdm_range[2, 0], pos_rdm_range[2, 1])

    new_pos = my_env.insert_pose[:, 0:3] + pos_noise

    cone_half_angle_split = pos_rdm_range[3, 0]
    cone_half_angle_max = pos_rdm_range[3, 1]
    sample_first_segment = torch.rand(env_num, device=device) < (1.0 / 3.0)
    tilt_angle = torch.empty(env_num, device=device)
    first_count = int(sample_first_segment.sum().item())
    second_count = env_num - first_count
    if first_count > 0:
        tilt_angle[sample_first_segment] = torch.rand(first_count, device=device) * cone_half_angle_split
    if second_count > 0:
        tilt_angle[~sample_first_segment] = cone_half_angle_split + torch.rand(second_count, device=device) * (
            cone_half_angle_max - cone_half_angle_split
        )
    azimuth = torch.empty(env_num, device=device).uniform_(0.0, 2 * math.pi)

    qw = torch.cos(tilt_angle / 2.0)
    qx = torch.sin(tilt_angle / 2.0) * torch.cos(azimuth)
    qy = torch.sin(tilt_angle / 2.0) * torch.sin(azimuth)
    qz = torch.zeros_like(qw)
    q_noise = torch.stack([qw, qx, qy, qz], dim=-1)

    q_base = my_env.insert_pose[:, 3:7]
    nw, nx, ny, nz = q_noise[:, 0], q_noise[:, 1], q_noise[:, 2], q_noise[:, 3]
    bw, bx, by, bz = q_base[:, 0], q_base[:, 1], q_base[:, 2], q_base[:, 3]

    new_w = nw * bw - nx * bx - ny * by - nz * bz
    new_x = nw * bx + nx * bw + ny * bz - nz * by
    new_y = nw * by - nx * bz + ny * bw + nz * bx
    new_z = nw * bz + nx * by - ny * bx + nz * bw

    q_new = torch.stack([new_w, new_x, new_y, new_z], dim=-1)
    q_new = q_new / torch.clamp(torch.norm(q_new, dim=-1, keepdim=True), min=1e-8)

    target_end_noisy = torch.cat([new_pos, q_new], dim=-1)
    pos_no_noise = my_env.insert_pose[:, 0:3] + torch.tensor([0.0, 0.0, 0.1], device=device)
    target_end = torch.cat([pos_no_noise, q_new], dim=-1)

    target_end_up = target_end + torch.tensor([0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0], device=device)
    sub_step_move(target_end_up, 3000, gripper_val=0.065, use_touch_ctrl=True, f_grp=45, stage_name="move_above_insert")
    sub_step_move(target_end, 1000, gripper_val=0.065, use_touch_ctrl=True, f_grp=45, stage_name="move_to_insert_axis")
    sub_step_move(target_end_noisy, 1000, gripper_val=0.065, use_touch_ctrl=True, f_grp=45, stage_name="move_to_noisy_preinsert")

    pose_pos_err = torch.linalg.norm(my_env.xpose_left[:, 0:3] - target_end_noisy[:, 0:3], dim=-1)
    grip_force = my_env.zk_controller.T_touch_filtered
    print(
        f"[Run Summary] pos_err_mean={pose_pos_err.mean().item():.4f} m | "
        f"pos_err_max={pose_pos_err.max().item():.4f} m | "
        f"grip_force_mean={grip_force.mean().item():.2f}"
    )

    total_demo_duration = time.perf_counter() - total_demo_start
    overall_step_budget = 100 + 2000 + 800 + 500 + 500 + 500 + 3000 + 1000 + 1000
    avg_step_fps = overall_step_budget / max(total_demo_duration, 1e-8)
    avg_total_fps = avg_step_fps * env_num
    print(
        f"[Timing] multi-env demo finished in {_format_duration(total_demo_duration)} | "
        f"env_num={env_num} | avg Hz={avg_step_fps:.2f} | Total FPS={avg_total_fps:.2f}"
    )


if __name__ == "__main__":
    run_multi_env_demo()
