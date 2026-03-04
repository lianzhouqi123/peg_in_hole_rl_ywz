from developsuit.envs.pibot_base_env.pibotenv import PiBotEnv
from developsuit.utils.transform_utils import *
import matplotlib.pyplot as plt
from collections import deque
import time


def grasp_stock():
    step_max1 = 1500
    step_max2 = 1500
    step_max3 = 1000
    step_max4 = 1500
    step_max5 = 1500
    step_max6 = 1500
    step_max7 = 1500
    step_max8 = 1500
    step_per_ik = 10
    f_grp = 45

    step_move_max = 0.0003
    arrive_threshold = 0.5e-4
    dq_arrive = 1e-3

    my_env.init_env()

    arm_x_list = []
    target_q_list = []
    target_x_list = []
    arm_q_list = []
    touch_force_list = []
    xwrench_list = []
    target_q = my_env.arm_qpos[0:7]
    i_step_all = 0
    dq_collect = deque(maxlen=10)

    # 移动到毛料上方
    target_x_end = my_env.grasp_pose + np.array([0., 0., 0.08, 0., 0., 0., 0.])
    target_x = my_env.xpose[0].reshape([-1])
    t_start = time.perf_counter()
    steps_executed = 0
    for ii in range(step_max1):
        t_step_start = time.perf_counter()  # 单步开始计时
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        if ii % step_per_ik == 0:
            if np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > step_per_ik * step_move_max:
                target_x_pos = target_x[0:3] + (target_x_end[0:3] - target_x[0:3]) / np.linalg.norm(
                    target_x_end[0:3] - target_x[0:3]) * step_per_ik * step_move_max
                target_x_quat = target_x_end[3:7]
                target_x = np.hstack((target_x_pos, target_x_quat))
            elif np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > arrive_threshold:
                target_x = target_x_end.copy()
            else:
                break

            target_arm_q = my_env.ikine_analytical_left(target_x)
            target_q = np.hstack((target_arm_q, np.array([0.])))

        my_env.ctrl_left(joints=target_q)
        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        pass

        # --- 单步帧率监测 ---
        steps_executed += 1
        t_step_end = time.perf_counter()
        # step_fps: 每秒处理多少个 Step (频率)
        step_fps = 1.0 / (t_step_end - t_step_start)
        # 实际总吞吐量 (所有环境产生的总步数/秒)
        total_throughput = step_fps

        if ii % 50 == 0:  # 降低输出频率，避免打印日志本身拖慢仿真
            print(f"[SubStep {ii}] Step Hz: {step_fps:.1f} | Total FPS (all envs): {total_throughput:.1f}")

    # --- 阶段汇总监测 ---
    t_end = time.perf_counter()
    duration = t_end - t_start
    avg_step_fps = steps_executed / duration
    avg_throughput = steps_executed / duration

    print("-" * 50)
    print(f"Move Task Finished in {duration:.2f}s")
    print(f"Total Steps: {steps_executed} | Envs: {1}")
    print(f"Average Step Rate: {avg_step_fps:.2f} Hz")
    print(f"Total Throughput (FPS): {avg_throughput:.2f} frames/sec")
    print("-" * 50)

    # 移动到毛料侧方
    for ii in range(step_max2):
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        if ii % step_per_ik == 0:
            target_x_end = my_env.grasp_pose.copy()
            arm_end = my_env.xpos[0, :]
            if np.linalg.norm(target_x_end[0:3] - arm_end) > step_per_ik * step_move_max:
                target_x_pos = arm_end + (target_x_end[0:3] - arm_end) / np.linalg.norm(
                    target_x_end[0:3] - arm_end) * step_per_ik * step_move_max
                target_x_quat = target_x_end[3:7]
                target_x = np.hstack((target_x_pos, target_x_quat))
            else:
                target_x = target_x_end.copy()

            target_arm_q = my_env.ikine_analytical_left(target_x)
            target_q = np.hstack((target_arm_q, np.array([0.])))

        my_env.ctrl_left(joints=target_q)
        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        pass

    # 夹取
    for ii in range(step_max3):
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        target_q = np.hstack((target_arm_q, np.array([-1.5])))

        # my_env.ctrl_left(joints=target_q)
        my_env.touch_ctrl_left(joints=target_q, de=0.06, fd=f_grp)

        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        if ii == 900:
            aaa = my_env.wrench_eef_left
            aaaa = 1
        pass

    # 拿起
    target_x_end = my_env.xpose[0].reshape([-1]) + np.array([0., 0., 0.08, 0., 0., 0., 0.])
    target_x = my_env.xpose[0].reshape([-1])
    for ii in range(step_max4):
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        if ii % step_per_ik == 0:
            if np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > step_per_ik * step_move_max:
                target_x_pos = target_x[0:3] + (target_x_end[0:3] - target_x[0:3]) / np.linalg.norm(
                    target_x_end[0:3] - target_x[0:3]) * step_per_ik * step_move_max
                target_x_quat = target_x_end[3:7]
                target_x = np.hstack((target_x_pos, target_x_quat))
            else:
                target_x = target_x_end.copy()

            target_arm_q = my_env.ikine_analytical_left(target_x)

        target_q = np.hstack((target_arm_q, np.array([-1.5])))

        # my_env.ctrl_left(joints=target_q)
        # my_env.ctrl_left_grp_dn(joints=target_q, fd=3)
        my_env.touch_ctrl_left(joints=target_q, de=0.06, fd=f_grp)

        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        if ii == 1000:
            aaaa = 1
        pass

    # 移动到插入点上方
    target_x_end = my_env.insert_pose + np.array([0., 0., 0.1, 0., 0., 0., 0.])
    target_x = my_env.xpose[0].reshape([-1])
    for ii in range(step_max5):
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        if ii % step_per_ik == 0:
            if np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > step_per_ik * step_move_max:
                target_x_pos = target_x[0:3] + (target_x_end[0:3] - target_x[0:3]) / np.linalg.norm(
                    target_x_end[0:3] - target_x[0:3]) * step_per_ik * step_move_max
                target_x_quat = target_x_end[3:7]
                target_x = np.hstack((target_x_pos, target_x_quat))
            elif np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > arrive_threshold:
                target_x = target_x_end.copy()
            else:
                break

            target_arm_q = my_env.ikine_analytical_left(target_x)

        target_q = np.hstack((target_arm_q, np.array([-1.5])))

        # my_env.ctrl_left(joints=target_q)
        my_env.touch_ctrl_left(joints=target_q, de=0.06, fd=f_grp)

        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        if ii == 1000:
            aaaa = 1
        pass

    # # 移动到插入点
    target_x_end = my_env.insert_pose
    target_x = my_env.xpose[0].reshape([-1])
    for ii in range(step_max6):
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        if ii % step_per_ik == 0:
            if np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > step_per_ik * step_move_max:
                target_x_pos = target_x[0:3] + (target_x_end[0:3] - target_x[0:3]) / np.linalg.norm(
                    target_x_end[0:3] - target_x[0:3]) * step_per_ik * step_move_max
                target_x_quat = target_x_end[3:7]
                target_x = np.hstack((target_x_pos, target_x_quat))
            elif np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > arrive_threshold:
                target_x = target_x_end.copy()
            else:
                break

            target_arm_q = my_env.ikine_analytical_left(target_x)

        target_q = np.hstack((target_arm_q, np.array([-1.5])))

        # my_env.ctrl_left(joints=target_q)
        my_env.touch_ctrl_left(joints=target_q, de=0.06, fd=f_grp)

        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        if ii == 1000:
            aaaa = 1
        pass

    # 松手
    for ii in range(step_max7):
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        target_q = np.hstack((target_arm_q, np.array([0.])))

        my_env.ctrl_left(joints=target_q)

        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        if ii == 900:
            aaa = my_env.wrench_eef_left
            aaaa = 1
        pass

    # 移动到插入点上方（不拿物块）
    target_x_end = my_env.insert_pose + np.array([0., 0., 0.1, 0., 0., 0., 0.])
    target_x = my_env.xpose[0].reshape([-1])
    for ii in range(step_max8):
        if all(dq < dq_arrive for dq in dq_collect) and len(dq_collect) > 0:
            dq_collect.clear()
            break

        if ii % step_per_ik == 0:
            if np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > step_per_ik * step_move_max:
                target_x_pos = target_x[0:3] + (target_x_end[0:3] - target_x[0:3]) / np.linalg.norm(
                    target_x_end[0:3] - target_x[0:3]) * step_per_ik * step_move_max
                target_x_quat = target_x_end[3:7]
                target_x = np.hstack((target_x_pos, target_x_quat))
            elif np.linalg.norm(target_x_end[0:3] - target_x[0:3]) > arrive_threshold:
                target_x = target_x_end.copy()
            else:
                break

            target_arm_q = my_env.ikine_analytical_left(target_x)

        target_q = np.hstack((target_arm_q, np.array([0.])))

        my_env.ctrl_left(joints=target_q)

        my_env.physics_step()
        i_step_all += 1

        arm_q_list.append(my_env.arm_qpos[0:7].reshape([-1]))
        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_q_list.append(target_q.reshape([-1]))
        target_x_list.append(target_x.reshape([-1]))
        touch_force_list.append(my_env.left_touch_force)
        xwrench_list.append(my_env.xwrench_eef_left)
        dq_collect.append(np.linalg.norm(my_env.arm_qvel))
        if ii == 1000:
            aaaa = 1
        pass

    arm_q_list = np.vstack(arm_q_list)
    arm_x_list = np.vstack(arm_x_list)
    target_q_list = np.vstack(target_q_list)
    target_x_list = np.vstack(target_x_list)
    touch_force_list = np.vstack(touch_force_list)
    xwrench_list = np.vstack(xwrench_list)

    plot_results(arm_q_list, arm_x_list, target_q_list, target_x_list, touch_force_list, xwrench_list)


def plot_results(arm_q_list, arm_x_list, target_q_list, target_x_list, touch_force_list, xwrench_list):
    # 1. 堆叠数据
    arm_q = np.vstack(arm_q_list)
    arm_x = np.vstack(arm_x_list)
    target_q = np.vstack(target_q_list)
    target_x = np.vstack(target_x_list)
    touch_force = np.vstack(touch_force_list)
    xwrench = np.vstack(xwrench_list)

    # 打印最后一个时间步的最大关节角误差 (转为角度)
    print("Max Joint Error (deg):", np.max(target_q[-1, :] - arm_q[-1, 0:7]) / m.pi * 180)

    # 2. 绘图逻辑 (2x2 子图)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 图 1: 位姿误差 (Pose Error)
    for i in range(3):
        axes[0, 0].plot(target_x[:, i] - arm_x[:, i], label=str(i))
    axes[0, 0].set_title("Pose Error")
    axes[0, 0].legend(frameon=False)

    # 图 2: 关节角误差 (Joint Error)
    for i in range(7):
        axes[0, 1].plot(target_q[:, i] - arm_q[:, i], label=str(i))
    axes[0, 1].set_title("Joint Error")
    axes[0, 1].legend(frameon=False)

    # 图 3: 接触力 (Touch Force)
    for i in range(2):
        axes[1, 0].plot(touch_force[:, i], label=str(i))
    axes[1, 0].set_title("Touch Force")
    axes[1, 0].legend(frameon=False)

    # 图 4: 世界系力矩/力 (World Wrench)
    for i in range(6):
        axes[1, 1].plot(xwrench[:, i], label=str(i))
    axes[1, 1].set_title("World Wrench")
    axes[1, 1].legend(frameon=False)

    # 自动调整布局并显示
    plt.tight_layout()
    plt.show()

if __name__=="__main__":
    # 初始化机械臂关节控制程序
    my_env = PiBotEnv(show_mode="no_show", timestep_control=0.01)

    grasp_stock()
