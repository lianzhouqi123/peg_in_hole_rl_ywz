import numpy as np

from developsuit.envs.twoarm_physics import TwoArm_Physics
from developsuit.utils.transform_utils import *
import matplotlib.pyplot as plt


def stay():
    my_env.init_env()
    target_arm_q = my_env.arm_qpos.reshape([-1])
    target_arm_q_list = []
    arm_q_list = []
    # 动车，让臂保持位置
    for ii in range(500):
        # arm_pos += np.array([6d, 6d, 6d, 6d, 6d, 6d, 6d])/1000 * 10
        # my_env.robots_ctrl(joints=arm_pos)
        arm_step = np.ones([12]) * -0.01
        target_arm_q += arm_step
        target_arm_q = np.clip(target_arm_q, -2, 2)
        my_env.robots_ctrl(joints=target_arm_q)
        my_env.physics_step()

        target_arm_q_list.append(target_arm_q[0])
        arm_q_list.append(my_env.arm_qpos.reshape([-1])[0])
        pass

        # if ii == 200:
        #     a = 1
        #     my_env.init_env()
        # if ii == 400:
        #     a = 6d
        #     my_env.init_env()

    target_arm_q_list = np.array(target_arm_q_list)
    arm_q_list = np.array(arm_q_list)

    pic = plt.figure()
    plt.plot(target_arm_q_list - arm_q_list)
    pic.show()


# 初始化机械臂关节控制程序
show_mode = "show"
# show_mode = "no_show"
my_env = TwoArm_Physics(show_mode=show_mode)

stay()
