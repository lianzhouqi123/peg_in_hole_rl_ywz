from developsuit.assets.robots.pibot.pibot_gripper import PiBot
from developsuit.controllers.pibot_controller import PiBot_Controller
from developsuit.utils.kine import *
from developsuit.utils.mujoco_utils import *
from developsuit.utils.rm65_analytical_ik import rm65_analytical_ik_quat
from dm_control import mjcf
import mujoco.viewer
import mujoco
import math as m
import time


class Dn_Controller:
    """实用的简化导纳控制器"""

    def __init__(self, ndof, dt=0.002, max_delta=0.02, max_integral=0.01):
        self.ndof = ndof
        self.integral = np.zeros(self.ndof)  # 积分项
        self.prev_error = np.zeros(self.ndof)  # 上一次误差

        # 调优后的导纳参数
        self.K_adm = np.ones([self.ndof]) * 0.001  # 比例增益
        self.Kd_adm = np.ones([self.ndof]) * 0.0002  # 比例增益
        self.Ki_adm = np.ones([self.ndof]) * 0  # 积分增益

        self.max_delta = max_delta  # 最大位置调整
        self.max_integral = max_integral  # 积分上限
        self.dt = dt

    def update(self, force_error):
        """
        更新导纳控制

        参数:
            force_error: 力误差 [Fx, Fy, Fz] (N)
            dt: 时间步长 (s)

        返回:
            delta_x: 位置调整量 [dx, dy, dz] (m)
        """
        force_error = force_error.reshape([-1])

        # PI控制：Δx = Kp * e + Ki * ∫e dt
        self.integral += force_error * self.dt
        self.integral = np.clip(self.integral, -self.max_integral, self.max_integral)

        force_error_d = (force_error - self.prev_error) / self.dt

        delta_x = self.K_adm * force_error + self.Kd_adm * force_error_d + self.Ki_adm * self.integral

        # 限幅
        delta_norm = np.linalg.norm(delta_x)
        if delta_norm > self.max_delta:
            delta_x = delta_x * (self.max_delta / delta_norm)

        self.prev_error = force_error
        return delta_x

    def reset(self):
        self.integral = np.zeros(self.ndof)  # 积分项
        self.prev_error = np.zeros(self.ndof)  # 上一次误差

class Zk_Controller:
    def __init__(self, timestep):
        # 基础阻抗参数（沿用之前优化的稳定值）
        self.mm = 1
        self.b = 100
        self.k = 200000
        self.timestep = timestep

        # 自适应参数
        self.omega = 0
        self.T_touch_old = 0

        # 稳定性优化参数
        self.flag_touch_current = False
        self.force_filter_alpha = 0.4  # 增强滤波，降低噪声干扰
        self.T_touch_filtered = 0
        # 关键：增大滞回下限，接触后需要力跌到负数才退出（防止短暂力降就脱离）
        self.force_hyst_on = 0.  # 非接触→接触的阈值
        self.force_hyst_off = -0  # 接触→非接触的阈值（负数，制造强粘性）
        self.omega_limit = 50000  # 降低自适应参数上限，减少过冲
        self.V_limit = 50000  # 进一步降低加速度限幅
        self.ddq_limit = 50000

        # 新增：接触后阻尼增强参数
        self.b_contact_extra = 500  # 接触时额外增加的阻尼
        self.force_gain = 1  # 力误差反馈增益（<1，降低响应强度）
        self.ddq_smooth_alpha = 1.  # 关节加速度平滑系数

    def update(self, de, fd, left_touch_force, jac_1d, djac_1d, grp_distance, grp_vel):
        # 1. 力信号滤波（更强滤波，消除接触瞬间的力波动）
        T_touch_raw = np.sum(abs(left_touch_force)) / 2
        self.T_touch_filtered = self.force_filter_alpha * T_touch_raw + \
                                (1 - self.force_filter_alpha) * self.T_touch_filtered

        # 2. 强粘性滞回接触判断（核心：接触后需要力跌到负数才退出）
        if not self.flag_touch_current:
            # 非接触→接触：力超过 force_hyst_on
            flag_touch = self.T_touch_filtered > self.force_hyst_on
        else:
            # 接触→非接触：力低于 force_hyst_off（负数，必须力反向才退出）
            flag_touch = self.T_touch_filtered > self.force_hyst_off
        self.flag_touch_current = flag_touch

        # 3. 间距与间距变化率
        d = grp_distance
        dd = jac_1d * grp_vel

        # 5. 阻抗控制核心（接触后增强阻尼+降低力反馈增益）
        if not flag_touch:
            # 非接触：位置阻抗控制（不变）
            pos_error = d - de
            # pos_error_sat = np.clip(pos_error, -2 * self.force_hyst_on, 2 * self.force_hyst_on)
            V = -(self.b * dd + self.k * pos_error + fd) / self.mm
        else:
            # 接触：增强阻尼 + 低增益力反馈（抑制反弹）
            force_error = fd - self.T_touch_filtered
            # 总阻尼 = 基础阻尼 + 额外阻尼
            b_total = self.b + self.b_contact_extra
            yita = 0.8 * b_total * self.timestep / (b_total * self.timestep + self.mm)
            omega_delta = yita / b_total * (fd - self.T_touch_old)
            self.omega += omega_delta
            # self.omega = np.clip(self.omega, -self.omega_limit, self.omega_limit)
            V = -(b_total * (dd + self.omega) + self.force_gain * force_error) / self.mm

        # 6. 控制量限幅（更严格的限幅）
        # V = np.clip(V, -self.V_limit, self.V_limit)
        V = -V  # 开合方向相反

        # 7. 关节角加速度计算 + 平滑处理（防止突变）
        ddq_new = (V - djac_1d * grp_vel) / jac_1d
        # 一阶平滑：避免加速度突变导致反弹
        ddq = self.ddq_smooth_alpha * ddq_new + (1 - self.ddq_smooth_alpha) * getattr(self, 'ddq_last', 0)
        # ddq = np.clip(ddq, -self.ddq_limit, self.ddq_limit)
        self.ddq_last = ddq  # 保存上一时刻加速度用于平滑

        # 8. 存数据
        self.T_touch_old = self.T_touch_filtered

        return ddq

class PiBotEnv:
    def __init__(self, show_mode="no_show", timestep_control=0.01):
        self.show_mode = show_mode
        # g = np.array([0., 0., 0.])
        g = np.array([0., 0., -9.8])
        self._timestep = 0.002
        self.timestep_control = timestep_control

        # 创建机器人
        self.arm = PiBot()
        self.mjcf_model = self.arm.mjcf_model
        self.mjcf_model.option.timestep = self._timestep
        self.mjcf_model.option.gravity = g

        # 整合关节
        self.joints = self.arm.joints
        self.stock_joint = self.arm.stock_joint
        self.geoms = self.arm.geoms
        self.actuators = self.arm.actuators
        self.num_joints = len(self.joints)
        self.num_actuators = len(self.actuators)

        (self.contact, self._viewer, self.physics, self.controller, self.bound_actuators,
         self._step_start, self.cnt_permit_id) \
            = None, None, None, None, None, None, None
        self.physics_create()
        self.zk_controller = Zk_Controller(timestep=self.timestep_control)
        self.wrench_eef_left = np.zeros([6], dtype=np.float64)
        self.xwrench_eef_left = np.zeros([6], dtype=np.float64)
        self.wrench_filter_coef = 0.01  # 越小越平滑

        # 控制给入标志
        self.arm_control_flag = False

        self.arm_vel_max_sec = np.ones([self.num_joints]) * 1
        self.arm_right_joint_fix = np.array([90, -70, 70, 0., 80., 0., 0. ]) / 180 * m.pi

    def physics_create(self):
        # 关闭老的物理模型
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.close()
        if self.physics is not None:
            del self.physics
        # 生成物理模型
        self.physics = mjcf.Physics.from_mjcf_model(self.mjcf_model)
        self.physics.data.time = 0.0
        self.contact = self.physics.data.contact
        if self.show_mode == "show":
            self._viewer = mujoco.viewer.launch_passive(self.physics.model.ptr, self.physics.data.ptr)
            # self._viewer.cam.distance = 2.75
            # self._viewer.cam.elevation = -35
            # self._viewer.cam.lookat = [0.25, 0.5, 0]
            self._viewer.cam.distance = 2.75
            self._viewer.cam.elevation = -20
            self._viewer.cam.azimuth = 80
            self._viewer.cam.lookat = [0., 0.0, 0.5]

        # 控制器
        self.create_controller()

    def create_controller(self):
        # kp = np.array([6500, 6500, 6500, 6500, 6500, 6500, 200,
        #                6500, 6500, 6500, 6500, 6500, 6500, 200], dtype=np.float32)
        # damping_ratio = np.array([0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 200,
        #                0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 200], dtype=np.float32)
        self.controller = PiBot_Controller(physics=self.physics, joints=self.joints, actuators=self.actuators,
                                           timestep=self.timestep_control, min_effort=-60.0, max_effort=60.0,
                                           kp=6500, damping_ratio=0.32, ki=5000)
        # self.bound_actuators = self.physics.bind(self.actuators)
        self._timestep = self.physics.model.opt.timestep

    def render(self):
        if self.show_mode == "show":
            # 可视化
            self._step_start = time.time()
            self._viewer.sync()
            time_until_next_step = self._timestep - (time.time() - self._step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    # 初始化环境
    def init_env(self):
        # arm_init_left = np.array([0., 0., 0., 0., 0., 0., 0.]) / 180 * m.pi
        arm_init_left = np.array([90, -70, 70, 0., 80., 0., 0. ]) / 180 * m.pi
        arm_init = np.hstack((arm_init_left, self.arm_right_joint_fix))

        stack_pose_init = np.array([0.15, -0.5, 0.72, 0.707107, 0., 0., 0.707107,])

        # 重置物理系统，带入值
        with self.physics.reset_context():
            arm_init = arm_init.reshape([-1]).copy()
            self.physics.bind(self.joints).qpos[:] = arm_init
            self.physics.bind(self.stock_joint).qpos[:] = stack_pose_init

            # 初始化控制标志
            self.arm_control_flag = False

        self.physics.step()
        # 显示
        self.render()

    def ctrl(self, joints):
        # max_arm_step = (self.arm_vel_max_sec * self._timestep).reshape([self.num_joints])
        # joint_step = np.clip(joint_step, -max_arm_step, max_arm_step)
        self.controller.run(joints.reshape([-1]))
        self.arm_control_flag = True

    def ctrl_left(self, joints=None):
        joints_ctrl = np.zeros([14])
        if joints is not None:
            joints_ctrl[0:7] = joints.reshape([-1])[0:7]

        joints_ctrl[7:14] = self.arm_right_joint_fix.reshape([-1])
        self.ctrl(joints=joints_ctrl)

    def touch_ctrl_left(self, joints, de, fd):
        target_grp_ddq = self.zk_controller.update(de, fd, self.left_touch_force, self.left_gripper_jac_physics,
                                                   self.left_gripper_djac_physics, self.grp_distance, self.arm_qvel[6])

        joints_ctrl = np.zeros([14])
        joints_ctrl[0:7] = joints.reshape([-1])[0:7]
        joints_ctrl[7:14] = self.arm_right_joint_fix.reshape([-1])

        # 执行
        # max_arm_step = (self.arm_vel_max_sec * self._timestep).reshape([self.num_joints])
        # joint_step = np.clip(joint_step, -max_arm_step, max_arm_step)

        self.controller.run(joints_ctrl.reshape([-1]), target_ddq_grp=target_grp_ddq, grp_joint_id=6)
        self.arm_control_flag = True

    def physics_step(self):
        time0 = self.physics.data.time + 0

        # 如果没被控过，则全给0
        if not self.arm_control_flag:
            # joint_arm_step = np.zeros(self.num_joints)
            # self.arm_controller.run(joint_arm_step)
            self.bound_actuators.ctrl[:] = self.arm_qpos[:]
        # 被控标志清零
        self.arm_control_flag = False

        # 物理系统执行
        while self.physics.data.time < time0 + self.timestep_control:
            self.physics.step()
            self.wrench_eef_left = (self.wrench_filter_coef * self.wrench_eef_left_raw
                                    + (1 - self.wrench_filter_coef) * self.wrench_eef_left)
            self.xwrench_eef_left = (self.wrench_filter_coef * self.xwrench_eef_left_raw
                                    + (1 - self.wrench_filter_coef) * self.xwrench_eef_left)

        # 显示
        self.render()
        # time.sleep(0.01)

    @property
    def arm_qpos(self):
        return np.array(self.physics.bind(self.arm.joints).qpos).reshape([-1])

    @property
    def arm_qvel(self):
        return np.array(self.physics.bind(self.arm.joints).qvel).reshape([-1])

    @property
    def arm_qpos_left(self):
        return np.array(self.physics.bind(self.arm.joint_lefts).qpos).reshape([-1])

    @property
    def arm_qvel_left(self):
        return np.array(self.physics.bind(self.arm.joint_lefts).qvel).reshape([-1])

    @property
    def stock_pose(self):
        return np.array(self.physics.bind(self.arm.stock_joint).qpos).reshape([-1])

    @property
    def grasp_pose(self):
        pos = np.array(self.physics.bind(self.arm.grasp_site).xpos).reshape([-1])
        mat = np.array(self.physics.bind(self.arm.grasp_site).xmat).reshape([3, 3])
        quat = mat2quat(mat)
        pose = np.concatenate([pos, quat])
        return pose

    @property
    def stock_vel(self):
        return np.array(self.physics.bind(self.arm.stock_joint).qvel).reshape([-1])

    @property
    def xpos(self):
        ee_poses = []
        for ii in range(len(self.arm.eef_site)):
            eef_site = self.arm.eef_site[ii]
            ee_pos = self.physics.bind(eef_site).xpos.reshape([-1])
            ee_poses.append(ee_pos)

        return np.vstack(ee_poses).reshape([-1, 3])

    @property
    def xmat(self):
        ee_mats = []
        for ii in range(len(self.arm.eef_site)):
            eef_site = self.arm.eef_site[ii]
            ee_mat = self.physics.bind(eef_site).xmat.reshape([3, 3])
            ee_mats.append(ee_mat)

        return np.vstack(ee_mats).reshape([-1, 3, 3])

    @property
    def xpose(self):
        ee_poses = []
        for ii in range(len(self.arm.eef_site)):
            eef_site = self.arm.eef_site[ii]
            ee_pos = self.physics.bind(eef_site).xpos.reshape([-1])
            ee_mat = self.physics.bind(eef_site).xmat.reshape([3, 3])
            ee_quat = mat2quat(ee_mat)
            ee_poses.append(np.hstack((ee_pos, ee_quat)))

        return np.vstack(ee_poses).reshape([-1, 7])

    @property
    def base_xpos(self):
        base_poses = []
        for ii in range(len(self.arm.base_site)):
            base_site = self.arm.base_site[ii]
            base_pos = self.physics.bind(base_site).xpos.reshape([-1])
            base_poses.append(base_pos)

        return np.vstack(base_poses).reshape([-1, 3])

    @property
    def base_xmat(self):
        base_mats = []
        for ii in range(len(self.arm.base_site)):
            base_site = self.arm.base_site[ii]
            base_mat = self.physics.bind(base_site).xmat.reshape([3, 3])
            base_mats.append(base_mat)

        return np.stack(base_mats, axis=0).reshape([-1, 3, 3])

    @property
    def base_omega(self):
        omega_bases = []
        for ii in range(len(self.arm.base_gyro_sensors)):
            base_gyro_sensor = self.arm.base_gyro_sensors[ii]
            base_site = self.arm.base_site[ii]
            omega_base = np.array(self.physics.bind(base_gyro_sensor).sensordata).reshape([3, 1])
            base_mat = self.physics.bind(base_site).xmat.reshape([3, 3])
            omega_base = (base_mat @ omega_base).reshape([3])
            omega_bases.append(omega_base)

        omega_bases = np.vstack(omega_bases)
        return omega_bases

    @property
    def left_touch_force(self):
        return np.array(self.physics.bind(self.arm.left_touch_sensors).sensordata).reshape([-1])

    # geom编号
    @property
    def geom_id(self):
        return np.array([self.physics.bind(self.arm.geoms).element_id]).reshape([-1])

    def get_ee_pose_left(self):
        # 由DH_m计算的ee_pos
        ee_pos, ee_quat = fkine_ee_m(self.arm.DH_m, self.arm_qpos[:6], self.arm.DH_m_end,
                                     R_base=self.base_xmat[0], base=self.base_xpos[0])
        ee_pose = np.hstack((ee_pos.reshape([3]), ee_quat.reshape([4])))

        return ee_pose

    def get_jac_djac_left(self):
        J, dJ = jac_m(self.arm.DH_m, self.arm_qpos[:6], self.arm.DH_m_end, dq=self.arm_qvel[:6],
                      R_base=self.base_xmat[0], base=self.base_xpos[0], omega_base=self.base_omega[0])

        return J, dJ

    def ikine_left(self, pose_d):
        pose_d = pose_d.reshape([-1])
        xd = pose_d[0:3]
        quatd = pose_d[3:7]
        qd, err = ikine_m(self.arm.DH_m, self.arm.DH_m_end, self.arm_qpos[:6], xd, quatd,
                          R_base=self.base_xmat[0], base=self.base_xpos[0], omega_base=self.base_omega[0])

        return qd.reshape([-1])

    def ikine_analytical_left(self, pose_d):
        pose_d = pose_d.reshape([-1])
        xd = pose_d[0:3].reshape([3, 1])
        matd = quat2mat(pose_d[3:7])
        xd_base = (self.base_xmat[0].T @ (xd - self.base_xpos[0].reshape([3, 1]))).reshape([-1])
        matd_base = mat2quat(self.base_xmat[0].T @ matd)
        target_arm_q_all = rm65_analytical_ik_quat(target_pos=xd_base, target_quat_wxyz=matd_base, d6_tcp_m=0.161 + 0.2)
        if target_arm_q_all is None:
            raise "逆运动学求解失败"

        diff = target_arm_q_all - self.arm_qpos[0:6]
        # 计算每行的欧氏距离：sqrt(Σ(diff_i²))
        distances = np.linalg.norm(diff, axis=1)

        # 3. 找到最小距离的索引和对应值
        nearest_idx = np.argmin(distances)
        nearest_q = target_arm_q_all[nearest_idx]

        return nearest_q.reshape([-1])

    @property
    def left_site_jac_physics(self):
        """
        获取指定site的6维空间雅可比矩阵（平移+旋转）
        返回:
            jacobian: np.ndarray - 6×nv的雅可比矩阵（nv为关节自由度）
        """
        site_name = self.arm.eef_site_name[0]
        # 1. 获取site ID并验证
        site_id = mujoco.mj_name2id(
            self.physics.model.ptr,
            mujoco.mjtObj.mjOBJ_SITE,
            site_name
        )
        if site_id == -1:
            raise ValueError(f"未找到site: {site_name}，请检查模型中的site名称")

        # 3. 初始化雅可比存储数组
        nv = self.physics.model.ptr.nv  # 关节自由度数量
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))

        # 4. 调用原生API计算site雅可比
        mujoco.mj_jacSite(
            self.physics.model.ptr,
            self.physics.data.ptr,
            jacp,
            jacr,
            site_id
        )

        # 5. 组合为完整的6维雅可比
        jacobian = np.vstack((jacp, jacr))

        left_joint_ids = self.physics.bind(self.arm.joint_lefts).element_id
        left_joint_dof_ins = self.physics.model.jnt_dofadr[left_joint_ids]
        jacobian_left = jacobian[:, left_joint_dof_ins]

        return jacobian_left

    @property
    def grp_distance(self):
        pos = self.physics.bind(self.arm.gripper_left_site).xpos
        return np.linalg.norm(pos[1] - pos[0])

    @property
    def left_gripper_jac_physics(self):
        """
        获取指定site的闭环 1D 空间雅可比（开合方向投影）
        J*dq1 = dx = J1*dq1 + J2*dq2 -> dq1 = -dq2 -> J = J1 - J2
        J_1d = J * R * [0 0 1]
        q1: "Left_1_Joint_gripper_left", q2: "Left_Support_Joint_gripper_left"
        R: site固定系到全局

        由于q1和q2不严格相等（mujoco原因），因此和理论值有差别
        """
        # 1. 【关键修复】必须获取 Site 真正挂载的 Body ID (即 Left_Support_Link)
        site_element = self.physics.bind(self.arm.gripper_left_site[0])
        site_xpos = site_element.xpos
        body_id = self.physics.model.site_bodyid[site_element.element_id]

        nv = self.physics.model.ptr.nv
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))

        # 传入正确的 body_id 计算完整拓扑雅可比
        mujoco.mj_jac(self.physics.model.ptr, self.physics.data.ptr, jacp, jacr, site_xpos, body_id)

        # 2. 【关键修复】获取主动关节和支撑关节的索引
        active_jnt_id = mujoco.mj_name2id(self.physics.model.ptr, mujoco.mjtObj.mjOBJ_JOINT,
                                          "Left_1_Joint_gripper_left")
        support_jnt_id = mujoco.mj_name2id(self.physics.model.ptr, mujoco.mjtObj.mjOBJ_JOINT,
                                           "Left_Support_Joint_gripper_left")

        active_dof = self.physics.model.jnt_dofadr[active_jnt_id]
        support_dof = self.physics.model.jnt_dofadr[support_jnt_id]

        # 3. 【关键修复】闭环运动学合成: J_true = J_active - J_support  J*dq1 = dx = J1*dq1 + J2*dq2 -> dq1 = -dq2 -> J = J1 - J2
        jac_active_3d = jacp[:, active_dof]
        jac_support_3d = jacp[:, support_dof]
        jac_true_3d = jac_active_3d - jac_support_3d

        # 4. 投影到开合方向
        close_dir = (site_element.xmat.reshape([3, 3]) @ np.array([.0, .0, 1.0]).reshape([3, 1])).reshape([-1])

        jac_1d = np.dot(jac_true_3d, close_dir)
        jac_1d *= 2.0  # 两个爪子

        return jac_1d

    @property
    def left_gripper_djac_physics(self):
        """
        获取指定site的闭环 1D 空间雅可比导数

        J*dq1 = dx = J1*dq1 + J2*dq2 -> dq1 = -dq2 -> J = J1 - J2
        J_1d = J * R * [0 0 1]

        dJ_1d = dJ * R * [0 0 1] + J * (omega * R) * [0 0 1]
        q1: "Left_1_Joint_gripper_left", q2: "Left_Support_Joint_gripper_left"
        R: site固定系到全局 omega：site固定系的角速度（在全局系下）

        由于q1和q2不严格相等（mujoco原因），因此和理论值有差别
        """
        site_element = self.physics.bind(self.arm.gripper_left_site[0])
        site_xpos = site_element.xpos
        body_id = self.physics.model.site_bodyid[site_element.element_id]

        nv = self.physics.model.ptr.nv
        jacp_dot = np.zeros((3, nv))
        jacr_dot = np.zeros((3, nv))

        # 1. 计算 \dot{J}
        mujoco.mj_jacDot(self.physics.model.ptr, self.physics.data.ptr, jacp_dot, jacr_dot, site_xpos, body_id)

        # 2. 为了计算补偿项，我们还需要当前的位置雅可比 J 和旋转雅可比
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        mujoco.mj_jac(self.physics.model.ptr, self.physics.data.ptr, jacp, jacr, site_xpos, body_id)

        # 获取索引
        active_jnt_id = mujoco.mj_name2id(self.physics.model.ptr, mujoco.mjtObj.mjOBJ_JOINT,
                                          "Left_1_Joint_gripper_left")
        support_jnt_id = mujoco.mj_name2id(self.physics.model.ptr, mujoco.mjtObj.mjOBJ_JOINT,
                                           "Left_Support_Joint_gripper_left")

        active_dof = self.physics.model.jnt_dofadr[active_jnt_id]
        support_dof = self.physics.model.jnt_dofadr[support_jnt_id]

        # 3. 闭环合成: \dot{J}_true 和 J_true   J*dq1 = dx = J1*dq1 + J2*dq2 -> dq1 = -dq2 -> J = J1 - J2
        djac_true_3d = jacp_dot[:, active_dof] - jacp_dot[:, support_dof]
        jac_true_3d = jacp[:, active_dof] - jacp[:, support_dof]

        # 4. 计算当前的开合方向 close_dir
        close_dir = (site_element.xmat.reshape([3, 3]) @ np.array([.0, .0, 1.0]).reshape([3, 1])).reshape([-1])

        # 【核心物理修复】：计算投影轴由于机械臂挥动产生的旋转导数 dn/dt
        # 1) 利用旋转雅可比和当前关节速度，算出 Site 的绝对角速度 omega
        # omega_site = self.physics.data.cvel[body_id][:3]
        # 2) 向量旋转导数公式：dn/dt = omega x n
        close_dir_dot = np.cross(self.physics.data.cvel[body_id][:3], close_dir)

        # 5. 完整的微积分乘积法则: d(J·n)/dt = \dot{J}·n + J·\dot{n}
        term1 = np.dot(djac_true_3d, close_dir)
        term2 = np.dot(jac_true_3d, close_dir_dot)
        djac_1d = term1 + term2

        djac_1d *= 2.0  # 两个爪子

        return djac_1d

    @property
    def wrench_eef_left_raw(self):
        F_eef = np.array(self.physics.bind(self.arm.F_sensor_left).sensordata, dtype=np.float32).reshape([-1])
        T_eef = np.array(self.physics.bind(self.arm.T_sensor_left).sensordata, dtype=np.float32).reshape([-1])
        return np.hstack((F_eef, T_eef))

    @property
    def xwrench_eef_left_raw(self):
        # 测的力是link6给link5的力 （link5受到的力）
        xmat = self.physics.bind(self.arm.wrench_site_left).xmat.reshape([3, 3])
        F_eef = np.array(self.physics.bind(self.arm.F_sensor_left).sensordata, dtype=np.float32).reshape([3, 1])
        T_eef = np.array(self.physics.bind(self.arm.T_sensor_left).sensordata, dtype=np.float32).reshape([3, 1])
        xF = (xmat @ F_eef).reshape([-1])
        xT = (xmat @ T_eef).reshape([-1])
        xwrench = np.hstack((xF, xT))
        return xwrench

    @property
    def insert_pose(self):
        pos = np.array(self.physics.bind(self.arm.insert_site).xpos).reshape([-1])
        mat = np.array(self.physics.bind(self.arm.insert_site).xmat).reshape([3, 3])
        quat = mat2quat(mat)
        pose = np.concatenate([pos, quat])
        return pose
