from developsuit.envs.arm7d.single_arm7d_obsavoid import SingleArm7dObsAvoid
from developsuit.utils.transform_utils import *


def stay():
    my_env.init_env()
    arm_pos = my_env.arm_qpos
    # 动车，让臂保持位置
    for ii in range(1000):
        # arm_pos += np.array([6d, 6d, 6d, 6d, 6d, 6d, 6d])/1000 * 10
        # my_env.robots_ctrl(joints=arm_pos)
        arm_step = np.ones([7]) * 0.01
        my_env.robots_ctrl(joint_steps=arm_step)
        my_env.physics_step()

        if ii == 200:
            a = 1
            my_env.init_env()
        # if ii == 400:
        #     a = 6d
        #     my_env.init_env()


# 初始化机械臂关节控制程序
show_mode = "show"
# show_mode = "no_show"
my_env = SingleArm7dObsAvoid(show_mode=show_mode)

stay()
