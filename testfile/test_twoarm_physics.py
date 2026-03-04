from developsuit.envs.pibot_base_env.pibotenv import PiBotEnv
from developsuit.utils.transform_utils import *
import matplotlib.pyplot as plt


def move_target_q():
    step_max = 1000
    my_env.init_env()
    # target_arm_q = my_env.arm_qpos.reshape([-1])
    # target_arm_q = np.zeros([12])
    # target_arm_q = np.array([0.1, 0.0, 0, -0, 0, 0, -0.9 * 57.3,
    #                          0., 0., 0, 0, 0, 0, 0. ])
    target_arm_q = np.array([90, -70, 70, 0., 80., 0., -0.6 * 57.3,
                             0., 0., 0, 0, 0, 0, 0.]) / 180 * m.pi
    # target_arm_q += np.ones([14]) * 0.01

    target_arm_q_list = []
    arm_q_list = []
    # 动车，让臂保持位置
    for ii in range(step_max):
        arm_step = np.ones([6]) * 0.0003
        target_arm_q[0:6] -= arm_step
        # target_arm_q = np.clip(target_arm_q, -0.8, 0.8)
        # my_env.ctrl_act(joints=target_arm_q)
        my_env.ctrl_left(joints=target_arm_q)
        my_env.physics_step()

        target_arm_q_list.append(target_arm_q.reshape([-1]).copy())
        arm_q_list.append(my_env.arm_qpos.reshape([-1]))

        # J, dJ = my_env.get_jac_djac_left()
        # Jphy = my_env.left_site_jacobian
        # a = np.linalg.norm(Jphy[:, :-1] - J)
        pass

    target_arm_q_list = np.vstack(target_arm_q_list)
    arm_q_list = np.vstack(arm_q_list)
    print(np.max(target_arm_q_list[-1, :] - arm_q_list[-1, :]) / m.pi * 180)

    fig, ax = plt.subplots()
    lines = []
    for ii in range(7):
    # for ii in range(target_arm_q_list.shape[1]):
        # if ii == 9:
        #     continue
        line, = ax.plot(target_arm_q_list[:, ii] - arm_q_list[:, ii], label=str(ii))
        lines.append(line)

    plt.legend([line for line in lines], [line.get_label() for line in lines], frameon=False)
    plt.show()

def move_ikine():
    step_max = 2700
    step_per_ik = 1
    my_env.init_env()
    target_x_list = np.vstack((np.linspace(0.298, 0.338, step_max),
                               np.linspace(-0.6, -0.6, step_max),
                               np.linspace(0.73, 0.93, step_max),
                               np.ones([step_max]) * 0.06128,
                               np.ones([step_max]) * 0.7044,
                               np.ones([step_max]) * 0.7044,
                               np.ones([step_max]) * -0.06126,
                               ))
    target_x = target_x_list[:, 0]
    # target_arm_q = my_env.ikine_left(target_x)
    target_arm_q = my_env.ikine_analytical_left(target_x)
    target_q = np.hstack((target_arm_q, np.array([0.])))
    my_env.physics.bind(my_env.arm.joints).qpos[0:6] = target_arm_q
    print(f"my_env.xpose: {my_env.xpose[0]}, \n err: {my_env.xpose[0] - target_x}")

    arm_x_list = []
    target_arm_q_list = []
    arm_q_list = []
    for ii in range(step_max):
        if (ii + 1) % step_per_ik == 0:
            target_x = target_x_list[:, ii]
            # target_arm_q = my_env.ikine_left(target_x)
            target_arm_q = my_env.ikine_analytical_left(target_x)
            target_q = np.hstack((target_arm_q, np.array([0.])))

        my_env.ctrl_left(joints=target_q)
        my_env.physics_step()

        arm_x_list.append(my_env.xpose[0].reshape([-1]))
        target_arm_q_list.append(target_arm_q.reshape([-1]))
        arm_q_list.append(my_env.arm_qpos.reshape([-1]))
        pass

    arm_x_list = np.vstack(arm_x_list)
    # print(np.max(target_x_list[-1, :] - arm_x_list[-1, :]) / m.pi * 180)

    fig, ax = plt.subplots()
    lines = []
    for ii in range(3):
        line, = ax.plot(target_x_list[ii, :] - arm_x_list[:, ii], label=str(ii))
        lines.append(line)

    plt.legend([line for line in lines], [line.get_label() for line in lines], frameon=False)
    plt.show()

    target_arm_q_list = np.vstack(target_arm_q_list)
    arm_q_list = np.vstack(arm_q_list)
    print(np.max(target_arm_q_list[-1, :] - arm_q_list[-1, 0:6]) / m.pi * 180)

    fig, ax = plt.subplots()
    lines = []
    for ii in range(6):
        # for ii in range(target_arm_q_list.shape[1]):
        # if ii == 9:
        #     continue
        line, = ax.plot(target_arm_q_list[:, ii] - arm_q_list[:, ii], label=str(ii))
        lines.append(line)

    plt.legend([line for line in lines], [line.get_label() for line in lines], frameon=False)
    plt.show()


# 初始化机械臂关节控制程序
my_env = PiBotEnv(show_mode="show", timestep_control=0.01)

# move_target_q()
move_ikine()
