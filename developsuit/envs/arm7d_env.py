from developsuit.controllers.arm_controller import Arm_Controller
from developsuit.assets.robots import Arm_7dof
from developsuit.utils.kine import *
from developsuit.utils.mujoco_utils import *


# 二维机器人

class Arm7d_Env:
    def __init__(self):
        # 创建机器人
        self.arm = Arm_7dof()
        self.mjcf_model = self.arm.mjcf_model

        # 整合关节
        self.joints = self.arm.joints
        self.geoms = self.arm.geoms
        self.num_joints = len(self.joints)

        self.physics = None
        self._timestep = None
        self.arm_controller = None

        # 控制给入标志
        self.arm_control_flag = False

    def create_controller(self, physics):
        self.physics = physics
        # 车控制器
        self.arm_controller = Arm_Controller(
            physics=self.physics,
            joints=self.joints,
            min_effort=-150.0,
            max_effort=150.0,
            kp=6500,
            damping_ratio=0.32,
            mm=1,
        )
        self._timestep = self.physics.model.opt.timestep

    # 初始化环境
    def init_env(self, arm_pos=None):
        # car_pos = [x, y]
        if arm_pos is None:
            arm_pos = np.zeros([self.num_joints], dtype=np.float32)
        arm_pos = arm_pos.reshape([-1])
        q_init = arm_pos.copy()
        self.init_joint_set(init_joint=q_init, unit="rad")

        # 初始化控制标志
        self.arm_control_flag = False

    def ctrl(self, joint_arm_step=None, joint_arm=None, max_arm_sec=None):
        # 关节角控制，step值为单步控制量，无step为绝对量。
        # 同时给一个物体单步和绝对，则以单步为准。
        if max_arm_sec is None:
            max_arm_sec = np.array([1, 1])
        max_arm_step = (max_arm_sec * self._timestep).reshape([self.num_joints])
        if joint_arm_step is not None:
            self.arm_controller.run(joint_arm_step)
            self.arm_control_flag = True
        else:
            if joint_arm is not None:
                joint_arm_step = joint_arm - self.qpos
                joint_arm_step = np.clip(joint_arm_step, -max_arm_step, max_arm_step)
                self.arm_controller.run(joint_arm_step)
                self.arm_control_flag = True

    # 总控，执行物理模型
    def step(self):
        # 如果没被控过，则全给0
        if not self.arm_control_flag:
            joint_arm_step = np.zeros(self.num_joints)
            self.arm_controller.run(joint_arm_step)

        # 被控标志清零
        self.arm_control_flag = False

    def init_joint_set(self, init_joint, unit="rad"):
        if unit == "deg":
            for i in range(self.num_joints):
                init_joint[i] = init_joint[i] * m.pi / 180
        if unit == "rad":
            for i in range(self.num_joints):
                init_joint[i] = init_joint[i] * 1

        self.physics.bind(self.joints).arm_qpos[:] = init_joint

    @property
    def qpos(self):
        return np.array(self.physics.bind(self.arm.joints).arm_qpos).reshape([-1])

    @property
    def xpos(self):
        return np.array(self.physics.bind(self.arm.eef_site).xpos).reshape([-1])

    @property
    def xmat(self):
        return np.array(self.physics.bind(self.arm.eef_site).xmat).reshape([3, 3])

    @property
    def qvel(self):
        return np.array(self.physics.bind(self.arm.joints).qvel).reshape([-1])

    # geom编号
    @property
    def geom_id(self):
        return np.array([self.physics.bind(self.arm.geoms).element_id]).reshape([-1])
