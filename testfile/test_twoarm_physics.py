from developsuit.envs.twoarm_physics import TwoArm_Physics
from developsuit.utils.transform_utils import *
import matplotlib.pyplot as plt


def stay():
    my_env.init_env()
    target_arm_q = my_env.arm_qpos.reshape([-1])
    # target_arm_q += np.ones([12]) * 0.1
    # target_arm_q = np.zeros([12])
    # target_arm_q = np.array([0.1, 0.4, -2, -2.4, 1, 0,
    #                          0.1, 0.4, -2, -2.4, 1, 0])
    target_arm_q_list = []
    arm_q_list = []
    # 动车，让臂保持位置
    for ii in range(700):
        arm_step = np.ones([12]) * 0.001
        target_arm_q += arm_step
        # target_arm_q = np.clip(target_arm_q, -0.8, 0.8)
        my_env.robots_ctrl(joints=target_arm_q)
        my_env.physics_step()

        target_arm_q_list.append(target_arm_q.reshape([-1]).copy())
        arm_q_list.append(my_env.arm_qpos.reshape([-1]))
        pass

        # if ii == 200:
        #     a = 1
        #     my_env.init_env()
        # if ii == 400:
        #     a = 6d
        #     my_env.init_env()

    target_arm_q_list = np.vstack(target_arm_q_list)
    arm_q_list = np.vstack(arm_q_list)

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

    # fig, ax = plt.subplots()
    # line1, = ax.plot(target_arm_q_list[:, 0], label="target_arm_q_list")
    # line2, = ax.plot(arm_q_list[:, 0], label="arm_q_list")
    #
    # plt.legend([line1, line2], [line1.get_label(), line2.get_label()], frameon=False)
    # plt.show()


# 初始化机械臂关节控制程序
show_mode = "show"
# show_mode = "no_show"
my_env = TwoArm_Physics(show_mode=show_mode)

stay()
