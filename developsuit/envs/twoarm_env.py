from developsuit.controllers.arm_controller import Arm_Controller
from developsuit.assets.robots import TwoArm
from developsuit.utils.kine import *
from developsuit.utils.mujoco_utils import *


# 二维机器人

class TwoArm_Env:
    def __init__(self):
        # 创建机器人
        self.arm = TwoArm()
        self.mjcf_model = self.arm.mjcf_model

        # 整合关节
        self.joints = self.arm.joints
        self.geoms = self.arm.geoms
        self.actuators = self.arm.actuators
        self.num_joints = len(self.joints)
        self.num_actuators = len(self.actuators)

        self.physics = None
        self._timestep = None
        # self.arm_controller = None
        self._bound_actuators = None  # 新增：绑定后的actuator控制对象

        # 控制给入标志
        self.arm_control_flag = False

    def create_controller(self, physics):
        self.physics = physics
        # 车控制器
        # self.arm_controller = Arm_Controller(
        #     physics=self.physics,
        #     joints=self.joints,
        #     min_effort=-150.0,
        #     max_effort=150.0,
        #     kp=650,
        #     damping_ratio=0.32,
        #     mm=1,
        # )
        self._bound_actuators = self.physics.bind(self.actuators)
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

    # def ctrl(self, joint_arm_step=None, joint_arm=None, max_arm_sec=None):
    #     # 关节角控制，step值为单步控制量，无step为绝对量。
    #     # 同时给一个物体单步和绝对，则以单步为准。
    #     if max_arm_sec is None:
    #         max_arm_sec = np.ones(self.num_joints)
    #     max_arm_step = (max_arm_sec * self._timestep).reshape([self.num_joints])
    #     if joint_arm_step is not None:
    #         self.arm_controller.run(joint_arm_step)
    #         self.arm_control_flag = True
    #     else:
    #         if joint_arm is not None:
    #             joint_arm_step = joint_arm - self.qpos
    #             joint_arm_step = np.clip(joint_arm_step, -max_arm_step, max_arm_step)
    #             self.arm_controller.run(joint_arm_step)
    #             self.arm_control_flag = True

    def ctrl(self, target_joint_angles=None, max_arm_sec=None):
        """
        改用XML actuator控制，target_joint_angles：目标关节角（12维，左1-左6，右1-右6）
        """
        if max_arm_sec is None:
            max_arm_sec = np.ones(self.num_joints)
        max_arm_step = (max_arm_sec * self._timestep).reshape([self.num_joints])

        # 1. 默认目标：保持当前关节角（若未传入目标关节角）
        if target_joint_angles is None:
            target_joint_angles = self.qpos[:]

        # 2. 格式校验与裁剪（确保在ctrlrange范围内，避免报错）
        target_joint_angles = np.array(target_joint_angles).reshape([-1])
        if len(target_joint_angles) != self.num_actuators:
            raise ValueError(f"目标关节角长度{len(target_joint_angles)}与actuator数量{self.num_actuators}不匹配")

        # 3. （可选）速度限制，防止关节角突变（与你原有逻辑一致）
        current_joint_angles = self.qpos
        joint_step = target_joint_angles - current_joint_angles
        joint_step = np.clip(joint_step, -max_arm_step, max_arm_step)
        final_target = current_joint_angles + joint_step

        # 4. 核心：设置actuator的ctrl值（发送控制指令）
        self._bound_actuators.ctrl[:] = final_target[:]
        self.arm_control_flag = True

    # 总控，执行物理模型
    def step(self):
        # 如果没被控过，则全给0
        if not self.arm_control_flag:
            # joint_arm_step = np.zeros(self.num_joints)
            # self.arm_controller.run(joint_arm_step)
            self._bound_actuators.ctrl[:] = self.qpos[:]

        # 被控标志清零
        self.arm_control_flag = False

    def init_joint_set(self, init_joint, unit="rad"):
        if unit == "deg":
            for i in range(self.num_joints):
                init_joint[i] = init_joint[i] * m.pi / 180
        if unit == "rad":
            for i in range(self.num_joints):
                init_joint[i] = init_joint[i] * 1

        self.physics.bind(self.joints).qpos[:] = init_joint

    @property
    def qpos(self):
        return np.array(self.physics.bind(self.arm.joints).qpos).reshape([-1])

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
