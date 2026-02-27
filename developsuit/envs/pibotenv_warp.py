from developsuit.assets.robots.pibot.pibot_gripper_warp import PiBot_warp
from developsuit.utils.rm65_analytical_ik_torch import rm65_analytical_ik_torch
from developsuit.controllers.pibot_warp_controller import PiBot_Warp_Controller
from developsuit.utils.transform_utils_torch import *
import mujoco.viewer
import mujoco
import mujoco_warp as mjw
import warp as wp
import numpy as np
import time
import torch


wp.init()
device="cuda" if torch.cuda.is_available() else "cpu"


class Zk_Warp_Controller:
    def __init__(self, nworld, timestep):
        self.nworld = nworld
        self.device = device
        self.timestep = timestep

        # 将参数转化为 Tensor 以支持广播 [nworld]
        self.mm = torch.full((nworld,), 1.0, device=device)
        self.b = torch.full((nworld,), 100.0, device=device)
        self.k = torch.full((nworld,), 200000.0, device=device)
        self.b_contact_extra = 500.0

        # 滤波与自适应变量 (每个环境都有独立的状态)
        self.omega = torch.zeros(nworld, device=device)
        self.T_touch_old = torch.zeros(nworld, device=device)
        self.T_touch_filtered = torch.zeros(nworld, device=device)
        self.ddq_last = torch.zeros(nworld, device=device)

        # 接触标志位 [nworld]
        self.flag_touch_current = torch.zeros(nworld, dtype=torch.bool, device=device)

        # 常量设置
        self.force_filter_alpha = 0.4
        self.force_hyst_on = 0.0
        self.force_hyst_off = 0.0
        self.force_gain = 1.0
        self.ddq_smooth_alpha = 1.0

    def update(self, de, fd, left_touch_force, jac_1d, djac_1d, grp_distance, grp_vel):
        """
        所有输入均为 [nworld] 形状的 Tensor
        """
        # 1. 力信号滤波 (假设 left_touch_force 是 [nworld, 3] 或 [nworld])
        # 如果是 3 维力向量，取范数或绝对值之和
        T_touch_raw = torch.sum(torch.abs(left_touch_force), dim=-1) / 2.0 if left_touch_force.dim() > 1 else torch.abs(
            left_touch_force)

        self.T_touch_filtered = self.force_filter_alpha * T_touch_raw + \
                                (1 - self.force_filter_alpha) * self.T_touch_filtered

        # 2. 批量滞回判断 (Hysteresis)
        # 用 torch.where 或逻辑运算代替 if-else
        new_touch = torch.where(
            ~self.flag_touch_current,
            self.T_touch_filtered > self.force_hyst_on,  # 原本未接触，判断是否进入
            self.T_touch_filtered > self.force_hyst_off  # 原本已接触，判断是否退出
        )
        self.flag_touch_current = new_touch

        # 3. 计算运动学变量
        d = grp_distance
        dd = jac_1d * grp_vel  # 这里的 jac_1d 和 grp_vel 应为 [nworld]

        # 4. 阻抗计算 (并行分支处理)
        # 准备两种模式下的结果

        # --- 模式 A: 非接触 (位置阻抗) ---
        pos_error = d - de
        V_no_touch = -(self.b * dd + self.k * pos_error + fd) / self.mm

        # --- 模式 B: 接触 (增强阻尼 + 力反馈) ---
        force_error = fd - self.T_touch_filtered
        b_total = self.b + self.b_contact_extra
        yita = 0.8 * b_total * self.timestep / (b_total * self.timestep + self.mm)

        omega_delta = yita / b_total * (fd - self.T_touch_old)
        self.omega += omega_delta

        V_touch = -(b_total * (dd + self.omega) + self.force_gain * force_error) / self.mm

        # 5. 根据标志位选择最终的 V
        V = torch.where(self.flag_touch_current, V_touch, V_no_touch)
        V = -V  # 开合方向修正

        # 6. 计算关节加速度
        # 注意：jac_1d 不能为 0，实际中可能需要加一个 epsilon
        ddq_new = (V - djac_1d * grp_vel) / (jac_1d + 1e-6)

        # 一阶平滑
        ddq = self.ddq_smooth_alpha * ddq_new + (1 - self.ddq_smooth_alpha) * self.ddq_last
        self.ddq_last = ddq

        # 更新历史力
        self.T_touch_old = self.T_touch_filtered.clone()

        return ddq


class PiBotEnv:
    def __init__(self, num_envs=1, show_mode="no_show", timestep_control=0.01):
        self.num_envs = num_envs
        self.show_mode = show_mode
        # g = np.array([0., 0., 0.])
        g = np.array([0., 0., -9.8])
        self._timestep = 0.002
        self.timestep_control = timestep_control

        # 创建机器人
        self.arm = PiBot_warp()
        self.mj_model = self.arm.mj_model
        self.mj_data = self.arm.mj_data
        self.mj_model.opt.timestep = self._timestep
        self.mj_model.opt.gravity = g

        # 整合关节
        self.num_joints = len(self.arm.joint_ids)
        self.num_actuators = len(self.arm.actuator_ids)

        # # 2. 核心：推送到 GPU 并开启 batch
        # # mjw_model 是共享的（节省显存），mjw_data 会创建 num_envs 个独立副本
        self.mjw_model = mjw.put_model(self.mj_model)
        self.mjw_data = mjw.put_data(self.mj_model, self.mj_data, nworld=num_envs, njmax=1000, nconmax=1000)

        self.contact = self.mjw_data.contact

        # todo
        if self.show_mode == "show":
            # 使用原生的 mj_model 和 mj_data (它们在 CPU 上，将作为渲染载体)
            self._viewer = mujoco.viewer.launch_passive(self.mj_model, self.mj_data)
            self._viewer.cam.distance = 2.75
            self._viewer.cam.elevation = -20
            self._viewer.cam.azimuth = 80
            self._viewer.cam.lookat = [0., 0.0, 0.5]

            # 初始化一个渲染计时器
            self._step_start = time.time()

        # 创建控制器
        self.controller = PiBot_Warp_Controller(self.num_envs, self.mjw_model, self.mjw_data, self.arm.joint_ids, self.timestep_control,
                                                kp=6500, damping_ratio=0.32, ki=5000, min_effort=-60.0, max_effort=60.0, device=device)
        self.zk_controller = Zk_Warp_Controller(nworld=self.num_envs, timestep=self.timestep_control)
        self.wrench_eef_left = torch.zeros([6], dtype=torch.float32, device=device)
        self.xwrench_eef_left = torch.zeros([6], dtype=torch.float32, device=device)
        self.wrench_filter_coef = 0.01  # 越小越平滑

        # 信息
        self.qpos_all = wp.to_torch(self.mjw_data.qpos)  # [nworld, nq]  与mjw_data共享内存
        self.qvel_all = wp.to_torch(self.mjw_data.qvel)  # [nworld, nv]

        self.arm_vel_max_sec = torch.ones([self.num_joints]) * 1
        self.arm_right_joint_fix = torch.tensor([90, -70, 70, 0., 80., 0., 0. ], dtype=torch.float32, device=device) / 180 * torch.pi

    def render(self):
        if self.show_mode == "show":
            # 1. 将 Env 0 的状态从 GPU (PyTorch/Warp) 拉回 CPU 的 NumPy 数组
            # 这里利用之前已经映射好的 self.qpos_all 张量
            # 使用 .detach().cpu().numpy() 安全转换为 numpy 数组
            env_0_qpos = self.qpos_all[0].detach().cpu().numpy()
            env_0_qvel = self.qvel_all[0].detach().cpu().numpy()

            # 2. 覆盖 CPU 实例的 data
            with self._viewer.lock():
                self.mj_data.qpos[:] = env_0_qpos
                self.mj_data.qvel[:] = env_0_qvel

                # 注意：如果你在仿真中还修改了 mocap (目标点) 或 body 的其他属性，
                # 也要把对应的值从 GPU 提出来赋值给 self.mj_data.mocap_pos 等。

                # 3. 触发一次 CPU 端的正向运动学计算，更新各个 link 的空间位置用于渲染
                mujoco.mj_forward(self.mj_model, self.mj_data)
                # 或者仅调用 mujoco.mj_kinematics(self.mj_model, self.mj_data) 速度更快，只算几何位姿

            # 4. 刷新渲染器画面
            self._viewer.sync()

            # 5. 帧率控制 (保持可视化的真实感，避免鬼畜)
            time_until_next_step = self._timestep - (time.time() - self._step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

            # 重置计时器为下一次渲染做准备
            self._step_start = time.time()

    # 初始化环境
    def reset(self):
        arm_init_left = torch.tensor([90, -70, 70, 0., 80., 0., 0. ], dtype=torch.float32, device=device) / 180 * torch.pi
        full_arm_init = torch.cat([arm_init_left, self.arm_right_joint_fix])  # 14 维

        stack_pose_init = torch.tensor([0.15, -0.5, 0.72, 0.707107, 0., 0., 0.707107,], dtype=torch.float32, device=device)

        # 关节角与角速度清零
        self.qpos_all.zero_()
        self.qvel_all.zero_()
        self.qpos_all[:, self.arm.joint_qpos_adrs] = full_arm_init  # 14 维
        self.qpos_all[:, self.arm.stock_qpos_adrs] = stack_pose_init

        # 物理系统执行一步（让初始状态生效）
        mjw.step(self.mjw_model, self.mjw_data)
        # 显示
        self.render()

    def ctrl(self, joints):
        # joint [num_envs, num_joints]
        self.controller.run(joints.reshape([self.num_envs, 14]))

    def ctrl_left(self, joints=None):
        joints_ctrl = torch.zeros([self.num_envs, 14], dtype=torch.float32, device=device)
        if joints is not None:
            joints_ctrl[:, 0:7] = joints.reshape([self.num_envs, 7])

        joints_ctrl[:, 7:14] = self.arm_right_joint_fix.reshape([-1])
        self.ctrl(joints=joints_ctrl)

    def touch_ctrl_left(self, joints, de, fd):
        target_grp_ddq = self.zk_controller.update(de, fd, self.left_touch_force, self.left_gripper_jac_mjw,
                                                   self.left_gripper_djac, self.grp_distance, self.arm_qvel[:, 6])
        joints_ctrl = torch.zeros([self.num_envs, 14], dtype=torch.float32, device=device)
        joints_ctrl[:, 0:7] = joints.reshape([self.num_envs, 7])
        joints_ctrl[:, 7:14] = self.arm_right_joint_fix.reshape([-1])

        # 执行
        # max_arm_step = (self.arm_vel_max_sec * self._timestep).reshape([self.num_joints])
        # joint_step = np.clip(joint_step, -max_arm_step, max_arm_step)

        self.controller.run(joints_ctrl, target_ddq_grp=target_grp_ddq, grp_joint_id=6)

    def step(self):
        time0 = wp.to_torch(self.mjw_data.time)[0] + 0

        # 物理系统执行
        while wp.to_torch(self.mjw_data.time)[0] < time0 + self.timestep_control:
            mjw.step(self.mjw_model, self.mjw_data)
            self.wrench_eef_left = (self.wrench_filter_coef * self.wrench_eef_left_raw
                                    + (1 - self.wrench_filter_coef) * self.wrench_eef_left)
            self.xwrench_eef_left = (self.wrench_filter_coef * self.xwrench_eef_left_raw
                                     + (1 - self.wrench_filter_coef) * self.xwrench_eef_left)

        # 显示
        self.render()

    @property
    def arm_qpos(self):
        return wp.to_torch(self.mjw_data.qpos)[:,self.arm.joint_qpos_adrs]

    @property
    def arm_qvel(self):
        return wp.to_torch(self.mjw_data.qvel)[:,self.arm.joint_dof_adrs]

    @property
    def arm_qpos_left(self):
        return wp.to_torch(self.mjw_data.qpos)[:,self.arm.joint_left_qpos_adrs]

    @property
    def arm_qvel_left(self):
        return wp.to_torch(self.mjw_data.qvel)[:,self.arm.joint_left_dof_adrs]

    @property
    def stock_pose(self):
        return wp.to_torch(self.mjw_data.qpos)[:,self.arm.stock_qpos_adrs]

    @property
    def grasp_pose(self):
        """
        基于 MuJoCo-Warp 和 Torch 的抓取位姿提取
        """
        # 1. 获取 Site ID
        site_id = self.arm.grasp_site_ids[0]

        # 2. 提取位置 (xpos)
        # Warp 映射出来的 site_xpos 通常是平铺的 [num_envs * n_sites, 3]
        # 我们将其重塑为 [num_envs, n_sites, 3] 后取对应的 site_id
        all_pos = wp.to_torch(self.mjw_data.site_xpos).view(self.num_envs, -1, 3)
        pos = all_pos[:, site_id, :]  # [num_envs, 3]

        # 3. 提取旋转矩阵 (xmat)
        # site_xmat 通常是 [num_envs * n_sites, 3, 3] 或 [num_envs * n_sites, 9]
        all_mat = wp.to_torch(self.mjw_data.site_xmat).view(self.num_envs, -1, 3, 3)
        mat = all_mat[:, site_id, :, :]  # [num_envs, 3, 3]

        # 4. 矩阵转四元数 (wxyz)
        quat = mat2quat(mat)  # [num_envs, 4]

        # 5. 拼接位姿 [num_envs, 7]
        return torch.cat([pos, quat], dim=-1)

    @property
    def stock_vel(self):
        return wp.to_torch(self.mjw_data.qvel)[:,self.arm.stock_qvel_adrs]

    @property
    def xpos_left(self):
        """返回所有环境、所有末端站点的世界坐标: [nworld, 3]"""
        # site_xpos 的原始形状通常是 [nworld, nsite, 3]
        all_site_xpos = wp.to_torch(self.mjw_data.site_xpos)
        return all_site_xpos[:, self.arm.eef_site_ids[0], :]

    @property
    def xmat_left(self):
        """返回所有环境、所有末端站点的旋转矩阵: [nworld, 3, 3]"""
        # site_xmat 的原始形状是 [nworld, nsite, 9]，需要 reshape
        all_site_xmat = wp.to_torch(self.mjw_data.site_xmat)
        # 提取特定 site 并重塑为 3x3 矩阵
        mats = all_site_xmat[:, self.arm.eef_site_ids[0], :].view(self.num_envs, 3, 3)
        return mats

    @property
    def xpose_left(self):
        """返回所有环境、所有末端站点的位姿 (pos + quat): [nworld, 7]"""
        pos = self.xpos_left  # [nworld, 3]
        mat = self.xmat_left  # [nworld, 3, 3]

        # 将 Batch 矩阵转换为四元数
        # 注意：需要使用支持 Torch Batch 处理的 mat2quat
        quat = mat2quat(mat)  # [nworld, 4]

        return torch.cat([pos, quat], dim=-1)

    @property
    def base_xpos_left(self):
        all_site_xpos = wp.to_torch(self.mjw_data.site_xpos)
        return all_site_xpos[:, self.arm.base_site_ids[0], :]

    @property
    def base_xmat_left(self):
        # site_xmat 的原始形状是 [nworld, nsite, 9]，需要 reshape
        all_site_xmat = wp.to_torch(self.mjw_data.site_xmat)
        # 提取特定 site 并重塑为 3x3 矩阵
        mats = all_site_xmat[:, self.arm.base_site_ids[0], :].view(self.num_envs, 3, 3)
        return mats

    @property
    def base_omega(self):
        """
        将所有环境、所有基座传感器的角速度转换到世界坐标系
        返回形状: [nworld, num_sensors, 3]
        """
        # 1. 提取传感器数据 (假设你已经有了 gyro_sensor_adr 列表)
        # sensordata 是一维展开的，我们需要根据 adr 提取
        all_sensordata = wp.to_torch(self.mjw_data.sensordata)  # [nworld, nsensor_data]

        # 假设每个陀螺仪占据连续 3 位 (x, y, z)
        # gyro_data 形状: [nworld, num_sensors, 3]
        gyro_data = torch.stack([
            all_sensordata[:, adr: adr + 3] for adr in self.arm.base_gyro_sensor_adrs
        ], dim=1)

        # 2. 提取对应的 Site 旋转矩阵 [nworld, num_sensors, 3, 3]
        # 使用之前提到的 .view(-1, 3, 3) 技巧
        all_site_xmat = wp.to_torch(self.mjw_data.site_xmat)
        base_mats = all_site_xmat[:, self.arm.base_site_ids, :].view(self.num_envs, -1, 3, 3)

        # 3. 批量矩阵乘法 (BMM)
        # 公式: omega_world = R_base * omega_local
        # gyro_data 需要增加一个维度变成 [Batch, num_sensors, 3, 1] 才能做矩阵乘法
        omega_world = torch.matmul(base_mats, gyro_data.unsqueeze(-1))

        # 移除最后一个多余维度，返回 [nworld, num_sensors, 3]
        return omega_world.squeeze(-1)

    @property
    def left_touch_force(self):
        """
        返回所有环境的左手触觉传感器数据
        返回形状: [nworld, num_left_sensors]
        """
        # 1. 将原生的 sensordata 映射为 Torch Tensor
        all_sensordata = wp.to_torch(self.mjw_data.sensordata)  # [nworld, total_sensor_dim]

        # 2. 使用预先获取的 sensor_adrs 进行批量切片
        # 假设 left_touch_sensors 是一个包含多个传感器 ID 的列表
        # 提取结果形状为 [nworld, num_left_sensors]
        return all_sensordata[:, self.arm.left_touch_sensor_adrs]

    def ikine_analytical_left_torch(self, pose_d):
        """
        基于 Torch 的并行解析逆运动学
        pose_d: [num_envs, 7] (pos_xyz, quat_wxyz)
        """
        num_envs = pose_d.shape[0]

        # 1. 准备数据
        xd = pose_d[:, 0:3]  # [num_envs, 3]
        qd = pose_d[:, 3:7]  # [num_envs, 4] (wxyz)

        # 2. 坐标变换：将目标转换到机械臂基座坐标系
        # xd_base = R^T @ (xd - p)
        relative_pos = xd - self.base_xpos_left
        xd_base = torch.bmm(relative_pos.unsqueeze(1), self.base_xmat_left).squeeze(1)  # 相当于 relative_pos @ base_R

        # 旋转变换：matd_base = R_base^T @ R_target
        matd = quat2mat(qd)  # [num_envs, 3, 3]
        matd_base_R = torch.matmul(self.base_xmat_left.transpose(-1, -2), matd)

        # 3. 批量求解 IK
        target_arm_q_all = rm65_analytical_ik_torch(
            target_pos=xd_base,
            target_R=matd_base_R,
            d6_tcp_m=0.161 + 0.2
        )

        # 4. 多解择优 (Nearest Solution)
        # target_arm_q_all 形状为 [num_envs, 8, 6]
        # current_q 形状为 [num_envs, 1, 6]
        current_q = self.arm_qpos[:, 0:6].unsqueeze(1)

        # 计算差值和距离
        diff = target_arm_q_all - current_q
        dist = torch.norm(diff, dim=-1)  # [num_envs, 8] (无效解对应的距离会是 NaN)

        # 【核心修改 1】：将 NaN 替换为正无穷
        # 这样 argmin 就会自动忽略它们，只在有效解中寻找最小值
        dist = torch.nan_to_num(dist, nan=float('inf'))

        # 找到每个环境中最接近的解的索引
        best_sol_idx = torch.argmin(dist, dim=-1)  # [num_envs]

        # 索引提取初步的最终解
        num_envs = target_arm_q_all.shape[0]
        batch_idx = torch.arange(num_envs, device=device)
        nearest_q = target_arm_q_all[batch_idx, best_sol_idx]  # [num_envs, 6]

        # 【核心修改 2】：处理“全军覆没”的极端情况
        # 如果 8 个距离全都是 inf，说明这个目标位姿在工作空间外或超出了关节极限
        # 在强化学习或控制中，最安全的做法是让它保持当前姿态不动
        all_invalid_mask = torch.isinf(dist).all(dim=-1).unsqueeze(-1)  # [num_envs, 1]
        nearest_q = torch.where(all_invalid_mask, self.arm_qpos[:, 0:6], nearest_q)

        return nearest_q

    @property
    def left_site_jac(self):
        """
        利用 mujoco-warp 底层 mjw.jac 内核计算左臂末端的 6D 空间雅可比矩阵。
        返回形状: [nworld, 6, 7] (前3维平移，后3维旋转)
        """

        nworld = self.num_envs
        nv = self.mj_model.nv

        # ==========================================
        # 1. 初始化 Warp 内存 (确保使用 wp.float32 防止类型报错)
        # ==========================================
        jacp_wp = wp.zeros((nworld, 3, nv), dtype=wp.float32, device=device)
        jacr_wp = wp.zeros((nworld, 3, nv), dtype=wp.float32, device=device)

        # ==========================================
        # 2. 获取 Site 的全局坐标并转换为 wp.vec3
        # ==========================================
        site_id = self.arm.eef_site_ids[0]
        # 提取末端 Site 的全局坐标 [nworld, 3] 并确保内存连续
        site_xpos_torch = wp.to_torch(self.mjw_data.site_xpos)[:, site_id, :].contiguous()
        point_wp = wp.from_torch(site_xpos_torch, dtype=wp.vec3)

        # ==========================================
        # 3. 严格获取 Site 绑定的真实宿主 Body ID
        # ==========================================
        body_id = self.mj_model.site_bodyid[site_id]
        body_torch = torch.full((nworld,), body_id, dtype=torch.int32, device=device)
        body_wp = wp.from_torch(body_torch, dtype=wp.int32)

        # ==========================================
        # 4. 调用 GPU 并行内核计算完整雅可比
        # ==========================================
        mjw.jac(self.mjw_model, self.mjw_data, jacp_wp, jacr_wp, point_wp, body_wp)

        # 零拷贝转回 PyTorch 张量，形状均为 [nworld, 3, nv]
        jacp_torch = wp.to_torch(jacp_wp)
        jacr_torch = wp.to_torch(jacr_wp)

        # ==========================================
        # 5. 提取左臂的 7 个自由度并拼接
        # ==========================================
        # self.arm.joint_left_dof_adrs 应为包含 7 个索引的列表或 1D 张量
        dof_adrs = self.arm.joint_left_dof_adrs

        # 提取对应列，形状变为 [nworld, 3, 7]
        jacp_arm = jacp_torch[:, :, dof_adrs]
        jacr_arm = jacr_torch[:, :, dof_adrs]

        # 按照阻抗控制标准格式 [平移; 旋转] 沿着行(dim=1)进行堆叠
        # 最终形状: [nworld, 6, 7]
        jacobian = torch.cat([jacp_arm, jacr_arm], dim=1)

        return jacobian

    @property
    def grp_distance(self):
        """
        计算所有环境下左右夹爪指尖 site 之间的距离
        返回形状: [n_envs]
        """
        # 1. 获取所有 site 的世界坐标 [n_envs, n_site, 3]
        # 注意：确保在 __init__ 中已经获取了 gripper_left_site_ids (包含两个 site 的 ID)
        all_site_xpos = wp.to_torch(self.mjw_data.site_xpos)

        # 2. 提取那两个特定的 site
        # 假设 self.left_grp_site_indices = [id_finger_1, id_finger_2]
        pos_0 = all_site_xpos[:, self.arm.gripper_left_site_ids[0], :]
        pos_1 = all_site_xpos[:, self.arm.gripper_left_site_ids[1], :]

        # 3. 计算欧氏距离
        # dim=-1 表示在 XYZ 坐标维度上计算范数
        distance = torch.linalg.norm(pos_1 - pos_0, dim=-1)

        return distance

    @property
    def left_gripper_jac(self):
        """
        基于平行连杆机构解析推导的开合方向 1D 雅可比 [nworld] 解析方法，根据夹爪构型自己写
        """
        # 获取所有环境的主动关节角度 [nworld]
        q = wp.to_torch(self.mjw_data.qpos)[:, self.arm.joint_left_gripper_qpos_adrs[0]]

        # 2. 填入 XML 中的几何参数
        theta_offset = 42.79 / 180 * torch.tensor(torch.pi, dtype=torch.float32, device=device)

        # sqrt(0.037365 ** 2 + 0.040359 ** 2)
        L = 0.055

        # 3. 闭合为正
        jac_1d = - 2.0 * L * torch.sin(theta_offset - q)

        return jac_1d

    @property
    def left_gripper_jac_mjw(self):
        """
        直接调用 mujoco-warp 底层的 mjw.jac 并行内核计算雅可比，
        用于校对纯解析推导的正确性。
        """
        nworld = self.num_envs
        nv = self.mj_model.nv

        # ==========================================
        # 1. 初始化 Warp 内存以接收内核输出
        # ==========================================
        jacp_wp = wp.zeros((nworld, 3, nv), dtype=wp.float32, device=device)
        jacr_wp = wp.zeros((nworld, 3, nv), dtype=wp.float32, device=device)

        # ==========================================
        # 2. 准备 point 参数 (必须转为 wp.vec3 数组)
        # ==========================================
        site_id = self.arm.gripper_left_site_ids[0]
        # 提取指尖 Site 的全局坐标 [nworld, 3] 并确保内存连续
        site_xpos_torch = wp.to_torch(self.mjw_data.site_xpos)[:, site_id, :].contiguous()
        # Warp 的黑魔法：将 (N,3) 的张量直接映射为结构体数组 array(dtype=vec3)
        point_wp = wp.from_torch(site_xpos_torch, dtype=wp.vec3)

        # ==========================================
        # 3. 准备 body 参数 (必须是 int 数组)
        # ==========================================
        body_id = self.arm.gripper_left_body_ids[0]
        body_torch = torch.full((nworld,), body_id, dtype=torch.int32, device=device)
        body_wp = wp.from_torch(body_torch, dtype=wp.int32)

        # ==========================================
        # 4. 触发 GPU 并行计算完整雅可比矩阵
        # ==========================================
        # 注意：这里传入的是 mjw 的 Model 和 Data
        mjw.jac(self.mjw_model, self.mjw_data, jacp_wp, jacr_wp, point_wp, body_wp)

        # 将结果零拷贝转回 PyTorch 张量 [nworld, 3, nv]
        jacp_torch = wp.to_torch(jacp_wp)

        # ==========================================
        # 5. 提取并合成并联机构的“真实闭环雅可比”
        # ==========================================
        # 找到主动关节和支撑(从动)关节在 nv 维度中的索引
        dof_active = self.mj_model.jnt_dofadr[
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "Left_1_Joint_gripper_left")]
        dof_support = self.mj_model.jnt_dofadr[
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "Left_Support_Joint_gripper_left")]

        # 原生雅可比 J_active 是“假设支撑关节锁死”时，主动关节转动产生的指尖平移
        jac_active_3d = jacp_torch[:, :, dof_active]
        # 原生雅可比 J_support 是支撑关节独立转动时产生的指尖平移
        jac_support_3d = jacp_torch[:, :, dof_support]

        # 核心校对逻辑：
        # 根据 pibot.xml 中的约束：polycoef="0 -1 0 0 0"
        # 支撑关节转角永远等于主动关节的相反数： q_support = -q_active
        # 根据多元微积分链式法则： d(Site) / d(q_active) = J_active * 1 + J_support * (-1)
        jac_true_3d = jac_active_3d - jac_support_3d

        # ==========================================
        # 6. 投影到开合方向并输出
        # ==========================================
        all_site_xmat = wp.to_torch(self.mjw_data.site_xmat).view(nworld, -1, 3, 3)
        site_mat = all_site_xmat[:, site_id, :, :]
        z_axis = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=site_mat.dtype).view(3, 1)
        close_dir = (site_mat @ z_axis).squeeze(-1)

        # 点乘投影，并乘 2 (计算双指合力/总位移)
        jac_1d_mjw = torch.sum(jac_true_3d * close_dir, dim=-1) * 2.0

        return jac_1d_mjw

    # mjw的djac还没有支持，先用解析法
    @property
    def left_gripper_djac(self):
        """
        基于平行连杆机构解析推导的开合方向 1D 雅可比 [nworld] 解析方法，根据夹爪构型自己写
        """
        # 获取所有环境的主动关节角度 [nworld]
        q = wp.to_torch(self.mjw_data.qpos)[:, self.arm.joint_left_gripper_qpos_adrs[0]]
        dq = wp.to_torch(self.mjw_data.qvel)[:, self.arm.joint_left_gripper_dof_adrs[0]]

        # 2. 填入 XML 中的几何参数
        theta_offset = 42.79 / 180 * torch.tensor(torch.pi, dtype=torch.float32, device=device)

        # sqrt(0.037365 ** 2 + 0.040359 ** 2)
        L = 0.055

        # 3. 解析雅可比公式: J = Lx * sin(q) - Ly * cos(q)
        # 乘以 2.0 是因为左右两指对称运动，总开合速度是单指的 2 倍
        djac_1d = 2.0 * L * torch.cos(theta_offset - q) * dq

        return djac_1d

    # @property
    # def left_gripper_jac(self):
    #     """
    #     计算所有环境左夹爪开合方向的 1D 雅可比 [nworld] 存在问题，该部分代码需要site和joint位于同一body上
    #     """
    #     cdof = wp.to_torch(self.mjw_data.cdof)
    #     jac_spatial_raw = cdof[:, self.arm.joint_left_gripper_dof_adrs, :]
    #
    #     j_rot = jac_spatial_raw[:, :, :3].transpose(1, 2)
    #     j_lin_com = jac_spatial_raw[:, :, 3:].transpose(1, 2)
    #
    #     p_site = wp.to_torch(self.mjw_data.site_xpos)[:, self.arm.gripper_left_site_ids[0], :]
    #     p_body = wp.to_torch(self.mjw_data.xpos)[:, self.arm.gripper_left_body_ids[0], :]
    #     # 直接利用广播机制，不用 hardcode expand
    #     r = (p_site - p_body).unsqueeze(-1)
    #
    #     j_site_lin = j_lin_com + torch.cross(j_rot, r, dim=1)
    #
    #     all_site_xmat = wp.to_torch(self.mjw_data.site_xmat).view(self.num_envs, -1, 3, 3)
    #     site_mat = all_site_xmat[:, self.arm.gripper_left_site_ids[0], :, :]
    #     # 修复硬编码的 cuda，使用全局变量 device
    #     close_dir = site_mat @ torch.tensor([0.0, 0.0, 1.0], device=device).view(3, 1)
    #
    #     # 使用基于最后维度的 squeeze 以提升泛化鲁棒性
    #     jac_1d = torch.matmul(close_dir.transpose(1, 2), j_site_lin).squeeze(-1).squeeze(-1)
    #
    #     return jac_1d * 2.0

    @property
    def wrench_eef_left_raw(self):
        """
        获取左手末端执行器的力/力矩传感器数据 (Batch 版)
        返回形状: [num_envs, 6] (Fx, Fy, Fz, Tx, Ty, Tz)
        """
        # 1. 映射传感器原始数据 [num_envs, nsensor_data]
        # 注意：mjw_data.sensordata 通常是按照 env 展开的
        all_sensordata = wp.to_torch(self.mjw_data.sensordata)

        # 2. 获取传感器在 sensordata 数组中的起始地址
        # 建议在 __init__ 中预先存储：
        f_adr = self.arm.F_sensor_left_adrs[0]
        t_adr = self.arm.T_sensor_left_adrs[0]

        # 3. 提取数据
        # 每个力/力矩传感器占据连续 3 个 float 空间
        F_eef = all_sensordata[:, f_adr: f_adr + 3]  # [num_envs, 3]
        T_eef = all_sensordata[:, t_adr: t_adr + 3]  # [num_envs, 3]

        # 4. 水平拼接 [num_envs, 6]
        return torch.cat([F_eef, T_eef], dim=-1)

    @property
    def xwrench_eef_left_raw(self):
        """
        将左手末端力/力矩从本地坐标系转换到世界坐标系 (Batch 版)
        返回形状: [num_envs, 6]
        """
        # 1. 提取 Site 旋转矩阵 [num_envs, 3, 3]
        # site_id 建议预先在 __init__ 中获取
        site_id = self.arm.wrench_site_left_ids[0]
        all_site_xmat = wp.to_torch(self.mjw_data.site_xmat)
        # 重塑并提取特定 site 的旋转矩阵
        xmat = all_site_xmat.view(self.num_envs, -1, 3, 3)[:, site_id, :, :]

        # 2. 提取原始力/力矩数据 [num_envs, 3]
        all_sensordata = wp.to_torch(self.mjw_data.sensordata)
        f_adr = self.arm.F_sensor_left_adrs[0]
        t_adr = self.arm.T_sensor_left_adrs[0]
        F_local = all_sensordata[:, f_adr: f_adr + 3]
        T_local = all_sensordata[:, t_adr: t_adr + 3]

        # 3. 执行空间坐标变换 (World = R * Local)
        # torch.matmul 支持 [N, 3, 3] @ [N, 3, 1] -> [N, 3, 1]
        # 或者利用 unsqueeze/squeeze 简化：
        xF = torch.matmul(xmat, F_local.unsqueeze(-1)).squeeze(-1)
        xT = torch.matmul(xmat, T_local.unsqueeze(-1)).squeeze(-1)

        # 4. 拼接结果 [num_envs, 6]
        xwrench = torch.cat([xF, xT], dim=-1)

        return xwrench

    @property
    def insert_pose(self):
        """
                基于 MuJoCo-Warp 和 Torch 的抓取位姿提取
                """
        # 1. 获取 Site ID
        site_id = self.arm.insert_site_ids[0]

        # 2. 提取位置 (xpos)
        # Warp 映射出来的 site_xpos 通常是平铺的 [num_envs * n_sites, 3]
        # 我们将其重塑为 [num_envs, n_sites, 3] 后取对应的 site_id
        all_pos = wp.to_torch(self.mjw_data.site_xpos).view(self.num_envs, -1, 3)
        pos = all_pos[:, site_id, :]  # [num_envs, 3]

        # 3. 提取旋转矩阵 (xmat)
        # site_xmat 通常是 [num_envs * n_sites, 3, 3] 或 [num_envs * n_sites, 9]
        all_mat = wp.to_torch(self.mjw_data.site_xmat).view(self.num_envs, -1, 3, 3)
        mat = all_mat[:, site_id, :, :]  # [num_envs, 3, 3]

        # 4. 矩阵转四元数 (wxyz)
        quat = mat2quat(mat)  # [num_envs, 4]

        # 5. 拼接位姿 [num_envs, 7]
        return torch.cat([pos, quat], dim=-1)
