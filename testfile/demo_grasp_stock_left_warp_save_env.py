import os, sys, math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"
LOG_ROOT = PROJECT_ROOT / "log"

from developsuit.envs.pibot_base_env.pibotenv_left_warp import PiBotEnv
from developsuit.utils.transform_utils_torch import *
import matplotlib.pyplot as plt
import time
import warp as wp
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if_plot = False
# if_plot = True
if_test_time = False
# if_test_time = True

# ==========================================
# 【新增】存储配置项
# ==========================================
if_save_env = True
# 强烈推荐使用 .pt 作为 Warp/PyTorch 并行架构的存储后缀
env_save_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_1e4_large.pt"

# 随机域 [3, 0] 开口角（deg）, [3, 1]没用
pos_rdm_range = torch.tensor([[-0.015, 0.015], [-0.015, 0.015], [0.05, 0.07], [7.5, 0]], device=device)


def grasp_stock_torch(num_envs=1, show_mode="no_show", timestep_control=0.01):
    # --- 配置参数 ---
    step_per_ik = 10
    step_move_max = 0.0003

    my_env = PiBotEnv(num_envs=num_envs, show_mode=show_mode, timestep_control=timestep_control)
    
    # 开启随机化，这样你生成的池子里就会包含丰富的多样性！
    my_env.reset(if_vise_open_rdm=True, if_vise_base_rdm=True)

    # 预分配存储空间 (用于绘图，仅保存 env_0 的数据以节省内存)
    max_total_steps = 12000
    log_arm_q = torch.zeros((max_total_steps, 7), device=device)
    log_arm_x = torch.zeros((max_total_steps, 7), device=device)
    log_target_q = torch.zeros((max_total_steps, 7), device=device)
    log_target_x = torch.zeros((max_total_steps, 7), device=device)
    log_touch_force = torch.zeros((max_total_steps, 2), device=device)
    log_xwrench = torch.zeros((max_total_steps, 6), device=device)

    # 状态变量
    target_q = my_env.arm_qpos[:, 0:7].clone()
    target_x = my_env.xpose_left.clone()
    global_step = 0
    peak_ncon_max = 0
    peak_nefc_max = 0

    def sub_step_move(target_x_end, max_steps, gripper_val, use_touch_ctrl=False, f_grp=0, if_ik=True):
        nonlocal global_step, target_x, target_q, peak_ncon_max, peak_nefc_max

        # --- 初始化监测变量 ---
        t_start = time.perf_counter()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        steps_executed = 0
        t0, t1, t2, t3 = 0, 0, 0, 0
        peak_ncon_this_stage = 0
        peak_nefc_this_stage = 0

        time_ik_total = 0.0
        time_ctrl_total = 0.0
        time_physics_total = 0.0

        for ii in range(max_steps):
            t_step_start = time.perf_counter()
            if if_test_time:
                torch.cuda.synchronize()
                t0 = time.perf_counter()

            # ================= 模块 1：插值规划与批量 IK =================
            if (ii % step_per_ik == 0 and if_ik) or ii == 0:
                diff = target_x_end[:, 0:3] - target_x[:, 0:3]
                dist = torch.norm(diff, dim=-1, keepdim=True)
                step_dist = step_per_ik * step_move_max
                can_move = (dist > step_dist).float()
                new_pos = target_x[:, 0:3] + (diff / (dist + 1e-8)) * step_dist
                target_x[:, 0:3] = can_move * new_pos + (1 - can_move) * target_x_end[:, 0:3]
                target_x[:, 3:7] = target_x_end[:, 3:7]

                target_arm_q = my_env.ikine_analytical_left_torch(target_x)
                new_target_q = torch.cat([target_arm_q, torch.full((num_envs, 1), gripper_val, device=device)], dim=-1)
                target_q = torch.where(done_mask.unsqueeze(-1), target_q, new_target_q)

            if if_test_time:
                torch.cuda.synchronize()
                t1 = time.perf_counter()

            # ================= 模块 2：执行控制 =================
            if use_touch_ctrl:
                my_env.touch_ctrl(joints=target_q, de=0.06, fd=f_grp)
            else:
                my_env.ctrl(joints=target_q)

            if if_test_time:
                torch.cuda.synchronize()
                t2 = time.perf_counter()

            # ================= 模块 3：物理仿真 =================
            my_env.physics_step()

            if if_test_time:
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                cur_ncon, cur_nefc = my_env.monitor_memory_peaks()
                peak_ncon_this_stage = max(peak_ncon_this_stage, cur_ncon)
                peak_nefc_this_stage = max(peak_nefc_this_stage, cur_nefc)
                peak_ncon_max = max(peak_ncon_max, cur_ncon)
                peak_nefc_max = max(peak_nefc_max, cur_nefc)

                time_ik_total += (t1 - t0)
                time_ctrl_total += (t2 - t1)
                time_physics_total += (t3 - t2)
                steps_executed += 1

                if ii > 0 and ii % 200 == 0:
                    step_fps = 50.0 / (time_ik_total + time_ctrl_total + time_physics_total)
                    print(f"[SubStep {ii}] 真实 Step Hz: {step_fps:.1f} | 接触峰值 ncon: {peak_ncon_this_stage}")
                    time_ik_total, time_ctrl_total, time_physics_total = 0.0, 0.0, 0.0

            # 4. 记录数据
            if if_plot and global_step < max_total_steps:
                log_arm_q[global_step] = my_env.arm_qpos[0, 0:7].detach()
                log_arm_x[global_step] = my_env.xpose_left[0].detach()
                log_target_q[global_step] = target_q[0, 0:7].detach()
                log_target_x[global_step] = target_x[0].detach()
                log_touch_force[global_step] = my_env.left_touch_force[0].detach()
                log_xwrench[global_step] = my_env.xwrench_eef_left[0].detach()
                global_step += 1

            steps_executed += 1
            t_step_end = time.perf_counter()
            step_fps = 1.0 / (t_step_end - t_step_start)

            if ii % 100 == 0:
                print(f"[SubStep {ii}] Step Hz: {step_fps:.1f} | Total FPS: {step_fps * num_envs:.1f}")

        # --- 阶段汇总 ---
        duration = time.perf_counter() - t_start
        avg_step_fps = steps_executed / duration if duration > 0 else 0
        print("-" * 50)
        print(f"Move Task Finished in {duration:.2f}s | Avg Hz: {avg_step_fps:.2f}")
        print("-" * 50)

    # --- 执行任务阶段 ---

    # 1. 移动到毛料上方
    target_end = my_env.grasp_pose + torch.tensor([0., 0., 0.08, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 1500, gripper_val=0.0)

    # 2. 移动到毛料侧方 (接近)
    print("Reached above stock, starting to move to the side...\n")
    target_end = my_env.grasp_pose.clone()
    sub_step_move(target_end, 800, gripper_val=0.0)

    # 3. 夹取 (原地动作)
    print("Reached side of stock, starting to grasp...\n")
    sub_step_move(target_end, 400, gripper_val=-1.5, use_touch_ctrl=True, f_grp=10, if_ik=False)
    sub_step_move(target_end, 200, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45, if_ik=False)

    # 4. 拿起
    print("Grasped stock, starting to lift...\n")
    target_end = my_env.xpose_left.clone() + torch.tensor([0., 0., 0.08, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 800, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

    # 5. 移动到插入点上方 (分为两段，与你原始代码一致)
    print("Lifted stock, starting to move above insertion point...\n")
    target_end = my_env.insert_pose + torch.tensor([0., 0., 0.1, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 1500, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)
    
    # ==========================================
    # 1. 位置扰动 (前三维 XYZ)
    # ==========================================
    # 比如在 XY 平面上随机偏移 ± 5mm，Z 轴偏移固定 0.05m
    pos_noise = torch.zeros((num_envs, 3), device=device)
    pos_noise[:, 0].uniform_(pos_rdm_range[0, 0], pos_rdm_range[0, 1]) # X 扰动
    pos_noise[:, 1].uniform_(pos_rdm_range[1, 0], pos_rdm_range[1, 1]) # Y 扰动
    pos_noise[:, 2].uniform_(pos_rdm_range[2, 0], pos_rdm_range[2, 1]) # Z 轴悬停高度

    new_pos = my_env.insert_pose[:, 0:3] + pos_noise

    # ==========================================
    # 2. 圆锥姿态扰动 (后四维 四元数 w,x,y,z)
    # ==========================================
    # 设定圆锥的最大半角 (比如 5 度)
    cone_half_angle = pos_rdm_range[3, 0] * (math.pi / 180.0) 

    # 在 [0, cone_half_angle] 范围内随机生成倾斜角 (Theta)
    tilt_angle = torch.empty(num_envs, device=device).uniform_(0.0, cone_half_angle)

    # 在 [0, 2π] 范围内随机生成方位角 (Psi)
    azimuth = torch.empty(num_envs, device=device).uniform_(0.0, 2 * math.pi)

    # 构造全局扰动四元数 q_noise = [w, x, y, z]
    # 旋转轴在 XY 平面上：[cos(azimuth), sin(azimuth), 0]
    qw = torch.cos(tilt_angle / 2.0)
    qx = torch.sin(tilt_angle / 2.0) * torch.cos(azimuth)
    qy = torch.sin(tilt_angle / 2.0) * torch.sin(azimuth)
    qz = torch.zeros_like(qw) # Z 轴分量为 0
    q_noise = torch.stack([qw, qx, qy, qz], dim=-1)

    # 获取原本的基准四元数 [w, x, y, z]
    q_base = my_env.insert_pose[:, 3:7]

    # ==========================================
    # 3. 批量四元数乘法 (Global Rotation: q_new = q_noise * q_base)
    # ==========================================
    # 提取分量 (防坑：严格按照 w, x, y, z 展开，不依赖外部库防止维度错乱)
    nw, nx, ny, nz = q_noise[:, 0], q_noise[:, 1], q_noise[:, 2], q_noise[:, 3]
    bw, bx, by, bz = q_base[:, 0], q_base[:, 1], q_base[:, 2], q_base[:, 3]

    new_w = nw * bw - nx * bx - ny * by - nz * bz
    new_x = nw * bx + nx * bw + ny * bz - nz * by
    new_y = nw * by - nx * bz + ny * bw + nz * bx
    new_z = nw * bz + nx * by - ny * bx + nz * bw

    q_new = torch.stack([new_w, new_x, new_y, new_z], dim=-1)

    # 【保险丝】：强制单位化，防止浮点数精度截断导致物理引擎爆炸
    q_new = q_new / torch.norm(q_new, dim=-1, keepdim=True)

    # ==========================================
    # 4. 组合最终的高动态目标位姿
    # ==========================================
    target_end = torch.cat([new_pos, q_new], dim=-1)

    target_end = my_env.insert_pose + torch.tensor([0., 0., 0.05, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 600, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

    # =========================================================
    # 【核心新增】：保存全 GPU 状态池 (Offline State Pool)
    # =========================================================
    if if_save_env:
        env_save_path.parent.mkdir(parents=True, exist_ok=True)

        # 获取底层 warp 控制数据并转为 torch
        if not hasattr(my_env, 'ctrl_torch'): 
            my_env.ctrl_torch = wp.to_torch(my_env.mjw_data.ctrl)
        if not hasattr(my_env, 'qacc_warmstart_torch'): 
            my_env.qacc_warmstart_torch = wp.to_torch(my_env.mjw_data.qacc_warmstart)

        # 构造纯净的全张量字典 (全部 clone，防止内存联动)
        state_pool = {
            # 物理引擎底层
            'qpos': my_env.qpos_torch.clone(),
            'qvel': my_env.qvel_torch.clone(),
            'ctrl': my_env.ctrl_torch.clone(),
            'qacc_warmstart': my_env.qacc_warmstart_torch.clone(),
            
            # 随机化参数 (用于后续强化学习中的坐标对齐)
            'vise_open_dis': my_env.vise_open_dis.clone(),
            'vise_base_pos': my_env.vise_base_pos.clone(),

            # 控制器积分与滤波状态
            'arm_integral': my_env.controller.integral.clone(),
            'wrench_eef_left': my_env.wrench_eef_left.clone(),
            'xwrench_eef_left': my_env.xwrench_eef_left.clone(),
            
            # 夹爪控制器的高动态变量
            'zk_omega': my_env.zk_controller.omega.clone(),
            'zk_T_touch_old': my_env.zk_controller.T_touch_old.clone(),
            'zk_flag_touch_current': my_env.zk_controller.flag_touch_current.clone(),
            'zk_T_touch_filtered': my_env.zk_controller.T_touch_filtered.clone(),
            'zk_ddq_last': my_env.zk_controller.ddq_last.clone(),
            
            # Target 状态（整合进一个文件，无需分 npz 存储）
            'target_x': target_x.clone(),
            'target_q': target_q.clone()
        }

        # 极速保存到 .pt 文件
        torch.save(state_pool, env_save_path)
        print(f"[*] 成功！{num_envs} 个环境的底层全状态池已保存至: {env_save_path}")
        print("-" * 50)

    # # 6. 移动到插入点
    # print("Reached above insertion point, starting to move down to insert...\n")
    # target_end = my_env.insert_pose.clone()
    # sub_step_move(target_end, 600, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

    # # 7. 松手
    # print("Reached insertion point, starting to release...\n")
    # sub_step_move(target_end, 300, gripper_val=0.0, if_ik=False)

    # # 8. 移动到上方 (回撤)
    # print("Released stock, starting to move up for retreat...\n")
    # target_end = my_env.insert_pose + torch.tensor([0., 0., 0.1, 0., 0., 0., 0.], device=device)
    # sub_step_move(target_end, 600, gripper_val=0.0)

    print("Task completed, starting to plot results...\n")

    # --- 绘图部分 ---
    if if_plot:
        plot_results(global_step, log_arm_q, log_arm_x, log_target_q, log_target_x, log_touch_force, log_xwrench)


def plot_results(steps, arm_q, arm_x, tar_q, tar_x, touch, wrench):
    idx = slice(0, steps)
    t_q = tar_q[idx].cpu().numpy()
    a_q = arm_q[idx].cpu().numpy()
    t_x = tar_x[idx].cpu().numpy()
    a_x = arm_x[idx].cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for i in range(3): axes[0, 0].plot(t_x[:, i] - a_x[:, i], label=f'Dim {i}')
    axes[0, 0].set_title("Pose Error (m)")
    axes[0, 0].legend()

    for i in range(7): axes[0, 1].plot(t_q[:, i] - a_q[:, i], label=f'J {i}')
    axes[0, 1].set_title("Joint Error (rad)")
    axes[0, 1].legend()

    for i in range(2): axes[1, 0].plot(touch[idx].cpu().numpy()[:, i], label=f'Touch {i}')
    axes[1, 0].set_title("Touch Force")
    axes[1, 0].legend()

    for i in range(6): axes[1, 1].plot(wrench[idx].cpu().numpy()[:, i], label=f'Wrench {i}')
    axes[1, 1].set_title("World Wrench")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 想要多大容量的池子，就把 num_envs 改成多少 (建议 2048 起步，甚至 10000 也没问题！)
    # grasp_stock_torch(num_envs=2048, show_mode="no_show", timestep_control=0.01)
    grasp_stock_torch(num_envs=10000, show_mode="no_show", timestep_control=0.01)