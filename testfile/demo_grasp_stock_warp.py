from developsuit.envs.pibotenv_warp import PiBotEnv
from developsuit.utils.transform_utils_torch import *
import matplotlib.pyplot as plt
import time


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def grasp_stock_torch(num_envs=1, show_mode="no_show", timestep_control=0.01):
    # --- 配置参数 ---
    f_grp = 45.0
    step_per_ik = 10
    step_move_max = 0.0003
    arrive_threshold = 0.5e-4
    dq_arrive = 1e-3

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
    qvel_history = torch.ones((num_envs, 10), device=device) * 99.0
    global_step = 0

    def sub_step_move(target_x_end, max_steps, gripper_val, use_touch_ctrl=False, use_done=True, if_ik=True):
        nonlocal global_step, target_x, target_q, qvel_history

        # --- 初始化监测变量 ---
        t_start = time.perf_counter()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        steps_executed = 0

        for ii in range(max_steps):
            t_step_start = time.perf_counter()  # 单步开始计时

            # 1. 检查停止条件
            qvel_history = torch.roll(qvel_history, -1, dims=1)
            qvel_history[:, -1] = torch.norm(my_env.arm_qvel, dim=-1)

            velocity_stable = torch.all(qvel_history < dq_arrive, dim=-1)
            dist_to_end = torch.norm(target_x_end[:, 0:3] - my_env.xpose_left[:, 0:3], dim=-1)
            pos_reached = dist_to_end < arrive_threshold

            done_mask = done_mask | (velocity_stable & pos_reached)
            if done_mask.all() and use_done: break

            # 2. 插值规划与批量 IK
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

            # 3. 执行控制与物理步进
            if use_touch_ctrl:
                my_env.touch_ctrl_left(joints=target_q, de=0.06, fd=f_grp)
            else:
                my_env.ctrl_left(joints=target_q)

            my_env.step()

            # 4. 记录数据 (仅记录 env 0 的状态以节省显存)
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
    sub_step_move(target_end, 1000, gripper_val=0.0)

    print("Reached side of stock, starting to grasp...\n")

    # 3. 夹取 (原地动作)
    sub_step_move(target_end, 400, gripper_val=-1.5, use_touch_ctrl=True, use_done=False, if_ik=False)

    print("Grasped stock, starting to lift...\n")

    # 4. 拿起
    target_end = my_env.xpose_left.clone() + torch.tensor([0., 0., 0.08, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 800, gripper_val=-1.5, use_touch_ctrl=True)

    print("Lifted stock, starting to move above insertion point...\n")

    # 5. 移动到插入点上方
    target_end = my_env.insert_pose + torch.tensor([0., 0., 0.1, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 1500, gripper_val=-1.5, use_touch_ctrl=True)

    print("Reached above insertion point, starting to move down to insert...\n")

    # 6. 移动到插入点
    target_end = my_env.insert_pose.clone()
    sub_step_move(target_end, 800, gripper_val=-1.5, use_touch_ctrl=True)

    print("Reached insertion point, starting to release...\n")

    # 7. 松手
    sub_step_move(target_end, 300, gripper_val=0.0, if_ik=False)

    print("Released stock, starting to move up for retreat...\n")

    # 8. 移动到上方 (回撤)
    target_end = my_env.insert_pose + torch.tensor([0., 0., 0.1, 0., 0., 0., 0.], device=device)
    sub_step_move(target_end, 1500, gripper_val=0.0)

    print("Task completed, starting to plot results...\n")

    # --- 绘图部分 (取 env_0) ---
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


if __name__=="__main__":
    # grasp_stock_torch(num_envs=2, show_mode="show", timestep_control=0.01)
    grasp_stock_torch(num_envs=128, show_mode="no_show", timestep_control=0.01)
