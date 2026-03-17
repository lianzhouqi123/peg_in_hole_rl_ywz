import os, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"
LOG_ROOT = PROJECT_ROOT / "log"

from developsuit.envs.pibot_base_env.pibotenv_left import PiBotEnv
import matplotlib.pyplot as plt
import numpy as np
import time, os


show_mode="show"
# show_mode="no_show"
if_plot = True
# if_plot = False

# 保存pre put状态
if_save_env = True
if_env_env = False
env_save_path = RESULT_ROOT / "demo_grasp_stock_left" / "state_pre_put_5cm.npz"
if_load_env = False
# if_load_env = True

pos_rdm_range = np.array([[-0.01, 0.01], [-0.01, 0.01], [0.05, 0.06], [5 /180 * np.pi, 0]])
config = {
    'vise_base_pos_range': np.array([[-0.05, 0.05], [-0.05, 0.05], [-5 /180 * np.pi, 5 /180 * np.pi]]),
    # 'vise_base_pos_range': np.array([[-0.0, 0.0], [-0.0, 0.0], [-0 /180 * np.pi, 0 /180 * np.pi]]),
}

def grasp_stock():
    # --- 配置参数 ---
    step_per_ik = 10
    step_move_max = 0.0003

    my_env.reset()

    # 预分配 NumPy 存储空间 (比 List Append 更快更整洁)
    max_total_steps = 12000
    log_arm_q = np.zeros((max_total_steps, 7))
    log_arm_x = np.zeros((max_total_steps, 7))
    log_target_q = np.zeros((max_total_steps, 7))  # 7 维手臂 + 1 维夹爪
    log_target_x = np.zeros((max_total_steps, 7))
    log_touch_force = np.zeros((max_total_steps, 2))
    log_xwrench = np.zeros((max_total_steps, 6))

    # 状态变量
    target_x = my_env.xpose[0].copy().reshape([-1])
    target_arm_q = my_env.arm_qpos[0:7].copy()
    target_q = np.hstack((target_arm_q, np.array([0.])))

    i_step_all = 0

    # ==============================================================
    # 核心内部函数：利用 nonlocal 共享外部变量，取代冗余循环
    # ==============================================================
    def sub_step_move(target_x_end, max_steps, gripper_val, use_ctrl_touch=False, f_grp=0, if_ik=True):
        nonlocal i_step_all, target_x, target_q, target_arm_q

        t_start = time.perf_counter()
        steps_executed = 0

        for ii in range(max_steps):
            t_step_start = time.perf_counter()
            # 2. 插值规划与 IK计算
            if ii % step_per_ik == 0 and if_ik:
                diff = target_x_end[0:3] - target_x[0:3]
                dist = np.linalg.norm(diff)
                step_dist = step_per_ik * step_move_max

                if dist > step_dist:
                    new_pos = target_x[0:3] + (diff / (dist + 1e-8)) * step_dist
                    target_x[0:3] = new_pos
                    target_x[3:7] = target_x_end[3:7]
                else:
                    target_x = target_x_end.copy()

                # 调用 NumPy 版解析 IK
                target_arm_q = my_env.ikine_analytical_left(target_x)

            # 拼接目标关节角 (手臂 + 夹爪)
            target_q = np.hstack((target_arm_q, np.array([gripper_val])))

            # 3. 执行控制与物理步进
            if use_ctrl_touch:
                my_env.ctrl_touch(joints=target_q, de=0.06, fd=f_grp)
            else:
                my_env.ctrl(joints=target_q)

            my_env.physics_step()

            # 4. 记录数据
            if i_step_all < max_total_steps:
                log_arm_q[i_step_all] = my_env.arm_qpos[0:7].reshape([-1])
                log_arm_x[i_step_all] = my_env.xpose[0].reshape([-1])
                log_target_q[i_step_all] = target_q.reshape([-1])
                log_target_x[i_step_all] = target_x.reshape([-1])
                log_touch_force[i_step_all] = my_env.left_touch_force
                log_xwrench[i_step_all] = my_env.xwrench_eef_left

                i_step_all += 1

            # --- 单步帧率监测 ---
            steps_executed += 1
            t_step_end = time.perf_counter()
            step_fps = 1.0 / (t_step_end - t_step_start)

            if ii > 0 and ii % 100 == 0:
                print(f"[SubStep {ii}] Step Hz: {step_fps:.1f}")

        # --- 阶段汇总 ---
        duration = time.perf_counter() - t_start
        avg_step_fps = steps_executed / duration if duration > 0 else 0
        print("-" * 50)
        print(f"Stage Finished in {duration:.2f}s | Steps: {steps_executed} | Avg Hz: {avg_step_fps:.2f}")
        print("-" * 50)

    # --- 执行任务阶段 (极其清爽的编排) ---

    if not if_load_env:
        # 1. 移动到毛料上方
        print("1. Starting to move above stock...")
        target_end = my_env.grasp_pose + np.array([0., 0., 0.08, 0., 0., 0., 0.])
        sub_step_move(target_end, 1500, gripper_val=0.0)

        # 2. 移动到毛料侧方 (接近)
        print("2. Reached above stock, starting to move to the side...")
        target_end = my_env.grasp_pose.copy()
        sub_step_move(target_end, 800, gripper_val=0.0)

        # 3. 夹取 (原地动作)
        print("3. Reached side of stock, starting to grasp...")
        sub_step_move(target_end, 400, gripper_val=-1.5, use_ctrl_touch=True, f_grp=10, if_ik=False)
        sub_step_move(target_end, 200, gripper_val=-1.5, use_ctrl_touch=True, f_grp=45, if_ik=False)

        # 4. 拿起
        print("4. Grasped stock, starting to lift...")
        target_end = my_env.xpose[0].reshape([-1]) + np.array([0., 0., 0.08, 0., 0., 0., 0.])
        sub_step_move(target_end, 800, gripper_val=-1.5, use_ctrl_touch=True, f_grp=45)

        # 5. 移动到插入点上方
        print("5. Lifted stock, moving above insertion point...")
        # ==========================================
        # 3. 施加相对虎钳位姿的随机扰动 (NumPy 单线程版)
        # ==========================================
        # my_env.insert_pose 已经是被随机化过的虎钳位置 (单环境为 1D array)
        pos_noise = np.zeros(3)
        pos_noise[0] = np.random.uniform(pos_rdm_range[0, 0], pos_rdm_range[0, 1]) 
        pos_noise[1] = np.random.uniform(pos_rdm_range[1, 0], pos_rdm_range[1, 1]) 
        pos_noise[2] = np.random.uniform(pos_rdm_range[2, 0], pos_rdm_range[2, 1]) # Z 包含悬停基准高度与扰动

        new_pos = my_env.insert_pose[0:3] + pos_noise

        cone_half_angle = pos_rdm_range[3, 0]
        tilt_angle = np.random.uniform(0.0, cone_half_angle)
        azimuth = np.random.uniform(0.0, 2 * np.pi)

        qw = np.cos(tilt_angle / 2.0)
        qx = np.sin(tilt_angle / 2.0) * np.cos(azimuth)
        qy = np.sin(tilt_angle / 2.0) * np.sin(azimuth)
        qz = 0.0  # Numpy 中标量直接赋 0.0 即可
        
        q_noise = np.array([qw, qx, qy, qz])

        q_base = my_env.insert_pose[3:7]

        # 提取分量
        nw, nx, ny, nz = q_noise[0], q_noise[1], q_noise[2], q_noise[3]
        bw, bx, by, bz = q_base[0], q_base[1], q_base[2], q_base[3]

        # 四元数乘法
        new_w = nw * bw - nx * bx - ny * by - nz * bz
        new_x = nw * bx + nx * bw + ny * bz - nz * by
        new_y = nw * by - nx * bz + ny * bw + nz * bx
        new_z = nw * bz + nx * by - ny * bx + nz * bw

        q_new = np.array([new_w, new_x, new_y, new_z])
        # 强制单位化
        q_new = q_new / np.linalg.norm(q_new)

        # 🌟 合并为目标位姿
        target_end_noisy = np.concatenate([new_pos, q_new])

        pos_no_noise = my_env.insert_pose[0:3] + np.array([0., 0., 0.1])
        target_end = np.concatenate([pos_no_noise, q_new])
        sub_step_move(target_end, 1500, gripper_val=-1.5, use_ctrl_touch=True, f_grp=45)
        sub_step_move(target_end_noisy, 600, gripper_val=-1.5, use_ctrl_touch=True, f_grp=45)

        if if_save_env:
            # 确保保存目录存在
            env_save_path.parent.mkdir(parents=True, exist_ok=True)

            # 1. 保存底层物理与控制器状态
            my_env.save_environment_state(env_save_path)

            # 2. 【新增】：单独保存当前 demo 的期望位姿 (target_x 和 target_q)
            target_save_path = env_save_path.with_name(env_save_path.stem + "_target.npz")
            np.savez(target_save_path, target_x=target_x, target_q=target_q)

            print(f"[*] 环境底层状态已保存至: {env_save_path}")
            print(f"[*] Demo专属目标(Target)已保存至: {target_save_path}\n" + "-" * 50)

    else:
        # 1. 恢复环境的物理状态和 PID/阻抗控制器积分项
        my_env.load_environment_state(env_save_path)

        # 2. 单独加载 target 状态作为 RL 初始的目标点
        target_save_path = env_save_path.with_name(env_save_path.stem + "_target.npz")
        target_data = np.load(target_save_path)

        # 拿回你的 target_x 和 target_q
        target_x = target_data['target_x']
        target_q = target_data['target_q']

    # # 6. 移动到插入点
    # print("6. Reached above insertion point, moving down to insert...")
    # target_end = my_env.insert_pose.copy()
    # sub_step_move(target_end, 600, gripper_val=-1.5, use_ctrl_touch=True, f_grp=45)

    # # 7. 松手
    # print("7. Reached insertion point, starting to release...")
    # sub_step_move(target_end, 300, gripper_val=0.0, if_ik=False)

    # # 8. 移动到上方 (回撤)
    # print("8. Released stock, moving up for retreat...")
    # target_end = my_env.insert_pose + np.array([0., 0., 0.1, 0., 0., 0., 0.])
    # sub_step_move(target_end, 600, gripper_val=0.0)

    print("\nTask completed, plotting results...")

    # 切片取实际有效的数据进行绘图
    if if_plot:
        idx = slice(0, i_step_all)
        plot_results(log_arm_q[idx], log_arm_x[idx], log_target_q[idx], log_target_x[idx],
                     log_touch_force[idx], log_xwrench[idx])


def plot_results(arm_q, arm_x, target_q, target_x, touch_force, xwrench):
    # 因为输入已经是拼接好的 NumPy 数组，直接画图即可
    print("Max Joint Error (deg):", np.max(target_q[-1, 0:7] - arm_q[-1, 0:7]) / np.pi * 180)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 图 1: 位姿误差 (Pose Error)
    for i in range(3):
        axes[0, 0].plot(target_x[:, i] - arm_x[:, i], label=f'Dim {i}')
    axes[0, 0].set_title("Pose Error (m)")
    axes[0, 0].legend(frameon=False)

    # 图 2: 关节角误差 (Joint Error)
    for i in range(7):
        axes[0, 1].plot(target_q[:, i] - arm_q[:, i], label=f'J {i}')
    axes[0, 1].set_title("Joint Error (rad)")
    axes[0, 1].legend(frameon=False)

    # 图 3: 接触力 (Touch Force)
    for i in range(2):
        axes[1, 0].plot(touch_force[:, i], label=f'Touch {i}')
    axes[1, 0].set_title("Touch Force")
    axes[1, 0].legend(frameon=False)

    # 图 4: 世界系力矩/力 (World Wrench)
    for i in range(6):
        axes[1, 1].plot(xwrench[:, i], label=f'Wrench {i}')
    axes[1, 1].set_title("World Wrench")
    axes[1, 1].legend(frameon=False)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 初始化机械臂关节控制程序
    my_env = PiBotEnv(show_mode=show_mode, timestep_control=0.01, config=config)
    grasp_stock()
