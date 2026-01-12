import time
import mujoco.viewer
from dm_control import mjcf
from developsuit.envs.twoarm_env import TwoArm_Env
from developsuit.arenas import *
from developsuit.utils.transform_utils import *
import math as m


# 机械臂末端安装机械抓

class TwoArm_Physics:
    def __init__(self, show_mode="no_show"):
        self.show_mode = show_mode
        g = np.array([0., 0., 0.])
        g = np.array([0., 0., -9.8])
        # 创建地板
        self._arena = Arena(g=g)
        self.mjcf_model = self._arena.mjcf_model

        # 创建机械臂
        self.arm = TwoArm_Env()

        # 放机械臂
        self._arena.attach(self.arm.mjcf_model, quat=mat2quat(rotz(0)))

        # # mocap
        # self.mocap_t = self._arena.mjcf_model.worldbody.add("body", name="mocap_t", mocap=True)
        # self.mocap_t.add( "geom", type="sphere", size=[0.05], rgba=[1, 0, 0, 0.2], conaffinity=0, contype=0,
        #     pos=[0.0, 0.0, 0.0],  # -0.5, -0.7d + 0.4 * np.random.random(), 0.6d
        #     quat=[1, 0, 0, 0],
        # )

        (self.contact, self._viewer, self._timestep, self.physics, self._step_start,
         self.cnt_permit_id) \
            = None, None, None, None, None, None
        self.physics_create()

        self.arm_vel_max_sec = np.ones([self.arm.num_joints]) * 1
        # self.arm_vel_max_sec = np.array([180., 180, 225, 225, 225, 225,
        #                                  180, 180, 225, 225, 225, 225]) / 180 * m.pi

    def physics_create(self):
        # 关闭老的物理模型
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.close()
        if self.physics is not None:
            del self.physics
        # 生成物理模型
        self.physics = mjcf.Physics.from_mjcf_model(self._arena.mjcf_model)
        self.physics.data.time = 0.01
        self._timestep = self.physics.model.opt.timestep
        self.contact = self.physics.data.contact
        if self.show_mode == "show":
            self._viewer = mujoco.viewer.launch_passive(self.physics.model.ptr, self.physics.data.ptr)
            # self._viewer.cam.distance = 2.75
            # self._viewer.cam.elevation = -35
            # self._viewer.cam.lookat = [0.25, 0.5, 0]
            self._viewer.cam.distance = 2.75
            self._viewer.cam.elevation = -25
            self._viewer.cam.azimuth = 70
            self._viewer.cam.lookat = [0., 0.0, 0.8]

        # 控制器
        self.arm.create_controller(self.physics)

    # 初始化环境
    def init_env(self):
        # 初始末端位置，距中心0.7的正三角形
        # arm_init = np.array([0., 0., 0., -10.0, 0., 0., 0.]) / 180 * m.pi
        arm_init = np.array([30.0, -70.0, 50.0, -30.0, 40.0, 20.0,
                             30.0, -70.0, 50.0, -30.0, 40.0, 20.0]) / 180 * m.pi

        # 重置物理系统，带入值
        with self.physics.reset_context():
            self.arm.init_env(arm_init)

        # 显示
        self.render()
        pass

    def robots_ctrl_act(self, joints=None, joint_steps=None):
        joints_ = None
        if joint_steps is not None:
            joints_ = self.arm.qpos + joint_steps.reshape([-1])
        if joints is not None:
            joints_ = joints.reshape([-1])
        self.arm.ctrl_act(target_joint_angles=joints_, max_arm_sec=self.arm_vel_max_sec)

    def robots_ctrl(self, joints=None, joint_steps=None):
        joint, joint_step = None, None
        if joints is not None:
            joint = joints.reshape([-1])
        if joint_steps is not None:
            joint_step = joint_steps.reshape([-1])
        self.arm.ctrl(joint_arm=joint, joint_arm_step=joint_step, max_arm_sec=self.arm_vel_max_sec)

    # 总控，执行物理模型
    def physics_step(self):
        self.arm.step()

        # 物理系统执行
        self.physics.step()
        # 显示
        self.render()

    def render(self):
        if self.show_mode == "show":
            # 可视化
            self._step_start = time.time()
            self._viewer.sync()
            time_until_next_step = self._timestep - (time.time() - self._step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    @property
    def arm_qpos(self):
        return self.arm.qpos.reshape([-1, self.arm.num_joints])

    @property
    def arm_qvel(self):
        return self.arm.qvel.reshape([-1, self.arm.num_joints])

    @property
    def arm_xpos(self):
        return self.arm.xpos.reshape([-1, 3])

    @property
    def arm_xmat(self):
        return self.arm.xmat.reshape([3, 3])

    # 大地geom编号
    @property
    def ground_geom_id(self):
        return np.array([self.physics.bind(self._arena.ground_geom).element_id]).reshape([-1])

    @property
    def cnt_id(self):
        return np.array(self.contact.geom).reshape([-1, 2])
