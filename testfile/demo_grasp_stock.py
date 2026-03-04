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
    print(np.max(target_q_list[-1, :] - arm_q_list[-1, 0:7]) / m.pi * 180)

    fig1, ax1 = plt.subplots()
    lines1 = []
    for ii in range(3):
        line, = ax1.plot(target_x_list[:, ii] - arm_x_list[:, ii], label=str(ii))
        lines1.append(line)

    plt.legend([line for line in lines1], [line.get_label() for line in lines1], frameon=False)
    plt.show()

    fig2, ax2 = plt.subplots()
    lines2 = []
    for ii in range(7):
        line, = ax2.plot(target_q_list[:, ii] - arm_q_list[:, ii], label=str(ii))
        lines2.append(line)

    plt.legend([line for line in lines2], [line.get_label() for line in lines2], frameon=False)
    plt.show()

    fig3, ax3 = plt.subplots()
    lines3 = []
    for ii in range(2):
        line, = ax3.plot(touch_force_list[:, ii], label=str(ii))
        lines3.append(line)

    plt.legend([line for line in lines3], [line.get_label() for line in lines3], frameon=False)
    plt.show()

    fig4, ax4 = plt.subplots()
    lines4 = []
    for ii in range(6):
        line, = ax4.plot(xwrench_list[:, ii], label=str(ii))
        lines4.append(line)

    plt.legend([line for line in lines4], [line.get_label() for line in lines4], frameon=False)
    plt.show()


# 初始化机械臂关节控制程序
my_env = PiBotEnv(show_mode="show", timestep_control=0.01)

grasp_stock()
