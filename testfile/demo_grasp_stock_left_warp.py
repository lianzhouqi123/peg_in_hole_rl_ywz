import os, sys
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if_plot = False
# if_plot = True
if_test_time = False
# if_test_time = True

def grasp_stock_torch(num_envs=1, show_mode="no_show", timestep_control=0.01):
    # --- 配置参数 ---
    step_per_ik = 10
    step_move_max = 0.0003

    my_env = PiBotEnv(num_envs=num_envs, show_mode=show_mode, timestep_control=timestep_control)
    my_env.reset()

    # 预分配存储空间 (用于绘图，仅保存 env_0 的数据以节省内存)
    # 假设总步数约 10000 步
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
        nonlocal global_step, target_x, target_q, peak_ncon_max, peak_nefc_max # “不要在 sub_step_move 里面新建这四个局部变量，我要用的就是外面 grasp_stock_torch 函数里定义的那四个。我对它们做的任何修改（比如步数增加、状态更新），都要真实地反映到外层去。”

        # --- 初始化监测变量 ---
        t_start = time.perf_counter()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        steps_executed = 0
        t0, t1, t2, t3 = 0, 0, 0, 0
        # 🟢 新增：用于记录本阶段的绝对峰值
        peak_ncon_this_stage = 0
        peak_nefc_this_stage = 0

        # --- 在 for 循环外初始化时间累计变量 ---
        time_ik_total = 0.0
        time_ctrl_total = 0.0
        time_physics_total = 0.0

        for ii in range(max_steps):
            t_step_start = time.perf_counter()  # 单步开始计时
            if if_test_time:
                torch.cuda.synchronize()  # 确保上一轮所有任务结清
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

            # ================= 模块 2：执行控制 (计算力矩) =================
            if use_touch_ctrl:
                my_env.touch_ctrl(joints=target_q, de=0.06, fd=f_grp)
            else:
                my_env.ctrl(joints=target_q)

            if if_test_time:
                torch.cuda.synchronize()
                t2 = time.perf_counter()

            # ================= 模块 3：物理仿真 (Warp/MuJoCo) =================
            my_env.physics_step()

            if if_test_time:
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                cur_ncon, cur_nefc = my_env.monitor_memory_peaks()
                peak_ncon_this_stage = max(peak_ncon_this_stage, cur_ncon)
                peak_nefc_this_stage = max(peak_nefc_this_stage, cur_nefc)
                peak_ncon_max = max(peak_ncon_max, cur_ncon)
                peak_nefc_max = max(peak_nefc_max, cur_nefc)

                # --- 累加耗时 ---
                time_ik_total += (t1 - t0)
                time_ctrl_total += (t2 - t1)
                time_physics_total += (t3 - t2)
                steps_executed += 1

                if ii > 0 and ii % 200 == 0:
                    print(f"[SubStep {ii}] 耗时占比检测 (近 50 步):")
                    print(f"  -> IK与轨迹规划 : {time_ik_total:.4f}s")
                    print(f"  -> 控制器计算   : {time_ctrl_total:.4f}s")
                    print(f"  -> 物理引擎Step : {time_physics_total:.4f}s")

                    step_fps = 50.0 / (time_ik_total + time_ctrl_total + time_physics_total)
                    print(f"  => 真实 Step Hz : {step_fps:.1f} | Total FPS: {step_fps * num_envs:.1f}")
                    print(
                        f"[SubStep {ii}] 接触峰值 ncon: {peak_ncon_this_stage} | 约束峰值 njmax(nefc): {peak_nefc_this_stage}")
                    print(
                        f"[总] 接触峰值 ncon: {peak_ncon_max} | 约束峰值 njmax(nefc): {peak_nefc_max}\n")

                    # 清零，重新计算下 50 步
                    time_ik_total = 0.0
                    time_ctrl_total = 0.0
                    time_physics_total = 0.0

            # 4. 记录数据 (仅记录 env 0 的状态以节省显存)
            if if_plot:
                if global_step < max_total_steps:
                    # 提取环境 0 的当前状态
                    # 注意: 使用切片或直接赋值时，PyTorch 会自动处理，但为了安全起见，
                    # 如果你的环境张量带有梯度，最好加上 .detach()

                    # 记录实际状态
                    log_arm_q[global_step] = my_env.arm_qpos[0, 0:7].detach()
                    log_arm_x[global_step] = my_env.xpose_left[0].detach()

                    # 记录目标指令
                    log_target_q[global_step] = target_q[0, 0:7].detach()
                    log_target_x[global_step] = target_x[0].detach()

                    # 记录力觉与力矩反馈
                    log_touch_force[global_step] = my_env.left_touch_force[0].detach()
                    log_xwrench[global_step] = my_env.xwrench_eef_left[0].detach()

                    global_step += 1

            # --- 单步帧率监测 ---
            steps_executed += 1
            t_step_end = time.perf_counter()
            # step_fps: 每秒处理多少个 Step (频率)
            step_fps = 1.0 / (t_step_end - t_step_start)
            # 实际总吞吐量 (所有环境产生的总步数/秒)
            total_throughput = step_fps * num_envs

            if ii % 50 == 0:  # 降低输出频率，避免打印日志本身拖慢仿真
                print(f"[SubStep {ii}] Step Hz: {step_fps:.1f} | Total FPS (all envs): {total_throughput:.1f}")

        # --- 阶段汇总监测 ---
        t_end = time.perf_counter()
        duration = t_end - t_start
        avg_step_fps = steps_executed / duration
        avg_throughput = (steps_executed * num_envs) / duration

        print("-" * 50)
        print(f"Move Task Finished in {duration:.2f}s")
        print(f"Total Steps: {steps_executed} | Envs: {num_envs}")
        print(f"Average Step Rate: {avg_step_fps:.2f} Hz")
        print(f"Total Throughput (FPS): {avg_throughput:.2f} frames/sec")
        print("-" * 50)

    # --- 执行任务阶段 ---

    # 1. 移动到毛料上方
    target_end = my_env.grasp_pose + torch.tensor([0., 0., 0.08, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 1500, gripper_val=0.0)

    print("Reached above stock, starting to move to the side...\n")

    # 2. 移动到毛料侧方 (接近)
    target_end = my_env.grasp_pose.clone()
    sub_step_move(target_end, 800, gripper_val=0.0)

    print("Reached side of stock, starting to grasp...\n")

    # 3. 夹取 (原地动作)
    sub_step_move(target_end, 400, gripper_val=-1.5, use_touch_ctrl=True, f_grp=10, if_ik=False)
    sub_step_move(target_end, 200, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45, if_ik=False)

    print("Grasped stock, starting to lift...\n")

    # 4. 拿起
    target_end = my_env.xpose_left.clone() + torch.tensor([0., 0., 0.08, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 800, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

    print("Lifted stock, starting to move above insertion point...\n")

    # 5. 移动到插入点上方
    target_end = my_env.insert_pose + torch.tensor([0., 0., 0.1, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 1500, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

    print("Reached above insertion point, starting to move down to insert...\n")

    # 6. 移动到插入点
    target_end = my_env.insert_pose.clone()
    sub_step_move(target_end, 600, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

    print("Reached insertion point, starting to release...\n")

    # 7. 松手
    sub_step_move(target_end, 300, gripper_val=0.0, if_ik=False)

    print("Released stock, starting to move up for retreat...\n")

    # 8. 移动到上方 (回撤)
    target_end = my_env.insert_pose + torch.tensor([0., 0., 0.1, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 600, gripper_val=0.0)

    print("Task completed, starting to plot results...\n")

    # --- 绘图部分 (取 env_0) ---
    if if_plot:
        plot_results(global_step, log_arm_q, log_arm_x, log_target_q, log_target_x, log_touch_force, log_xwrench)


def plot_results(steps, arm_q, arm_x, tar_q, tar_x, touch, wrench):
    # 将 Tensor 转回 CPU NumPy 进行绘图
    idx = slice(0, steps)
    t_q = tar_q[idx].cpu().numpy()
    a_q = arm_q[idx].cpu().numpy()
    t_x = tar_x[idx].cpu().numpy()
    a_x = arm_x[idx].cpu().numpy()

    # 绘图逻辑 (按你原始代码的 4 张图)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 图 1: 位姿误差
    for i in range(3): axes[0, 0].plot(t_x[:, i] - a_x[:, i], label=f'Dim {i}')
    axes[0, 0].set_title("Pose Error (m)")
    axes[0, 0].legend()

    # 图 2: 关节角误差
    for i in range(7): axes[0, 1].plot(t_q[:, i] - a_q[:, i], label=f'J {i}')
    axes[0, 1].set_title("Joint Error (rad)")
    axes[0, 1].legend()

    # 图 3: 接触力
    for i in range(2): axes[1, 0].plot(touch[idx].cpu().numpy()[:, i], label=f'Touch {i}')
    axes[1, 0].set_title("Touch Force")
    axes[1, 0].legend()

    # 图 4: 世界系力矩/力
    for i in range(6): axes[1, 1].plot(wrench[idx].cpu().numpy()[:, i], label=f'Wrench {i}')
    axes[1, 1].set_title("World Wrench")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # grasp_stock_torch(num_envs=2, show_mode="show", timestep_control=0.01)
    grasp_stock_torch(num_envs=2048, show_mode="no_show", timestep_control=0.01)
