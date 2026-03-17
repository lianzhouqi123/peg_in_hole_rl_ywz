from developsuit.envs.pibot_base_env.pibotenv_left import PiBotEnv
from developsuit.utils.transform_utils import quat2axisangle, axisangle2quat, quat2mat, mat2eul
from collections import deque
import numpy as np
import torch

class CartesianAdmittanceController:
    """笛卡尔空间导纳控制器（严格对齐论文逻辑）"""

    def __init__(self,
                 md=np.diag([10.0, 10.0, 10.0, 2.0, 2.0, 2.0]),
                 dd=np.diag([300.0, 300.0, 300.0, 250.0, 250.0, 250.0]),
                 kd=np.diag([200.0, 200.0, 200.0, 200.0, 200.0, 200.0]),
                 dt=0.01):
        self.Md = md
        self.Md_inv = np.linalg.inv(self.Md)
        self.Dd = dd
        self.Kd = kd
        self.dt = dt
        self.x_c = np.zeros(6)
        self.x_c_dot = np.zeros(6)

    def forward(self, x_d, F_ext, x_d_dot=None, x_d_ddot=None):
        x_d = np.array(x_d).flatten()
        F_ext = np.array(F_ext).flatten()
        x_d_dot = np.zeros(6) if x_d_dot is None else np.array(x_d_dot).flatten()
        x_d_ddot = np.zeros(6) if x_d_ddot is None else np.array(x_d_ddot).flatten()

        e = self.x_c - x_d
        de = self.x_c_dot - x_d_dot
        dde = self.Md_inv @ (F_ext - self.Dd @ de - self.Kd @ e)
        ddxc = x_d_ddot + dde

        self.x_c_dot += ddxc * self.dt
        self.x_c_dot[0:3] = np.clip(self.x_c_dot[0:3], -0.5, 0.5)
        self.x_c_dot[3:6] = np.clip(self.x_c_dot[3:6], -1.0, 1.0)
        self.x_c += self.x_c_dot * self.dt
        return self.x_c.copy()

    def reset(self):
        self.x_c = np.zeros(6)
        self.x_c_dot = np.zeros(6)


class Env4(PiBotEnv):
    def __init__(self, show_mode="no_show", timestep_control=0.01, step_max=500, config={}):
        self.config = config
        super(Env4, self).__init__(show_mode=show_mode, timestep_control=timestep_control, config=config)
        self.eef_dn_controller = CartesianAdmittanceController(dt=timestep_control)

        self.alpha = 0.1
        self.step_max = step_max
        self.dxd_filtered, self.dxd_prev = None, None
        self.wrench_bias = np.zeros(6)
        self.xd = np.zeros(6)
        self.dxd = np.zeros(6)
        self.prev_ori_err = np.zeros([3])
        self.prev_pos_err = np.zeros([3])
        self.i_step = 0

        self.if_touch = True
        self.de = 0.06
        self.fd_grp = 45
        self.touch_threshold = 5.0

        self.history_len = 5
        self.single_obs_dim = 18
        self.obs_dim = self.single_obs_dim * self.history_len
        self.action_dim = 12
        self.obs_history = deque(maxlen=self.history_len)

        action_min = np.array([-0.05] * 6 + [100.0] * 6, dtype=np.float32)
        action_max = np.array([0.05] * 6 + [500.0] * 6, dtype=np.float32)
        self.action_range = (action_min, action_max)

        # ==========================================
        # 🌟 初始化 Numpy 版本的随机化参数
        # ==========================================
        self.noise_v_linear = self.config.get("noise_v_linear", 0.01)
        self.noise_v_angular = self.config.get("noise_v_angular", 0.05)
        
        self.obs_noise_range = self.config.get('obs_noise_range', 0.005)
        self.obs_pos_noise = np.zeros(3)

        self.wrench_noise_std = np.array(self.config.get('wrench_noise_std', [0.5, 0.5, 0.5, 0.02, 0.02, 0.02]), dtype=np.float32)
        self.wrench_drift_range = np.array(self.config.get('wrench_drift_range', [1.0, 1.0, 1.0, 0.05, 0.05, 0.05]), dtype=np.float32)
        self.wrench_drift = np.zeros(6)
        self.noisy_xwrench = np.zeros(6)

        self.max_delay_steps = self.config.get('max_delay_steps', 3)
        self.action_history = np.zeros((self.max_delay_steps + 1, self.action_dim), dtype=np.float32)
        self.delay_steps = 0

    def _safe_quat2axisangle(self, quat):
        """严格对齐 PyTorch 版的高精度角轴转换，彻底消除四元数双覆盖跳变隐患"""
        quat = np.array(quat, dtype=np.float64)
        if quat[0] < 0:
            quat = -quat
        norm = np.linalg.norm(quat)
        quat = quat / (norm + 1e-8)
        w = np.clip(quat[0], -1.0, 1.0)
        vec = quat[1:4]
        angle = 2.0 * np.arccos(w)
        sin_half = np.sqrt(np.clip(1.0 - w * w, 1e-8, 1.0))
        if sin_half < 1e-6:
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis = vec / sin_half
        return axis * angle

    def reset(self, if_reset_data=False, if_vise_open_rdm=False, if_vise_base_rdm=False):
        # 1. 先调用基类的 reset，完成底层物理恢复
        super().reset(if_reset_data=if_reset_data, if_vise_open_rdm=if_vise_open_rdm, if_vise_base_rdm=if_vise_base_rdm)

        current_pose = self.xpose[0]
        pos = current_pose[0:3]
        quat = current_pose[3:7]
        rotvec = self._safe_quat2axisangle(quat)

        self.xd = np.hstack((pos, rotvec))
        self.dxd = np.zeros(6)
        self.dxd_filtered = np.zeros(6)
        self.dxd_prev = np.zeros(6)
        self.eef_dn_controller.reset()

        self.wrench_bias = np.zeros(6)
        for _ in range(10):
            curr_joints = self.arm_qpos[:6].copy()
            self.ctrl_touch(curr_joints, de=self.de, fd=self.fd_grp)
            self.physics_step()
            self.wrench_bias += self.xwrench_eef_left_raw.copy()
        self.wrench_bias /= 10.0

        # ==========================================
        # 🌟 每次 Reset 时生成本局固定的随机误差
        # ==========================================
        # 视觉坐标标定误差
        self.obs_pos_noise = np.random.uniform(-self.obs_noise_range, self.obs_noise_range, size=3)
        # F/T 传感器静态零漂
        self.wrench_drift = np.random.uniform(-1.0, 1.0, size=6) * self.wrench_drift_range
        # 真机通信延迟模拟 (0 到 max_delay)
        self.delay_steps = np.random.randint(0, self.max_delay_steps + 1)
        self.action_history.fill(0.0)

        # 初始笛卡尔速度加噪 (欺骗小脑)
        noise_linear = np.random.uniform(-self.noise_v_linear, self.noise_v_linear, size=3)
        noise_angular = np.random.uniform(-self.noise_v_angular, self.noise_v_angular, size=3)
        noise_dxd = np.concatenate([noise_linear, noise_angular])

        self.dxd = noise_dxd.copy()
        self.dxd_filtered = noise_dxd.copy()
        self.eef_dn_controller.x_c_dot = noise_dxd.copy()

        # 生成初始的第一帧白噪声传感器读数
        white_noise = np.random.randn(6) * self.wrench_noise_std
        self.noisy_xwrench = self.xwrench_clean + self.wrench_drift + white_noise

        self.eef_dn_controller.x_c = self.xd.copy()

        # 记录初始位姿误差
        self.prev_pos_err = np.linalg.norm(self.grasp_pose[0:3] - self.insert_pose[0:3])

        q_g = self.grasp_pose[3:7]
        q_i = self.insert_pose[3:7]
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        self.prev_ori_err = 2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0))

        initial_frame = self._get_single_frame()
        self.obs_history.clear()
        for _ in range(self.history_len):
            self.obs_history.append(initial_frame.copy())

        self.i_step = 0

    def step(self, action, if_change_k=True):
        action = action.reshape([-1])

        # ==========================================
        # 🌟 Numpy 版：动作延迟队列操作
        # ==========================================
        # 将历史记录向右平移 (挤出最老的)
        self.action_history[1:] = self.action_history[:-1].copy()
        # 将新动作放入索引 0
        self.action_history[0] = action
        # 提取经过网络延迟后的动作
        delayed_action = self.action_history[self.delay_steps]

        dxd = delayed_action[0:6]
        k = delayed_action[6:12]

        ddxd = self._compute_smoothed_acceleration(dxd)

        prev_xd = self.xd.copy()
        prev_dxd = self.dxd.copy()
        prev_dxd_filtered = self.dxd_filtered.copy() if self.dxd_filtered is not None else np.zeros(6)
        prev_dxd_prev = self.dxd_prev.copy() if self.dxd_prev is not None else np.zeros(6)
        prev_xc = self.eef_dn_controller.x_c.copy()
        prev_xc_dot = self.eef_dn_controller.x_c_dot.copy()
        prev_kd = self.eef_dn_controller.Kd.copy()
        prev_dd = self.eef_dn_controller.Dd.copy()

        self.xd = self.xd + self.dxd * self.timestep_control
        self.dxd = dxd

        # ==========================================
        # 🌟 F/T 传感器白噪声实时注入
        # ==========================================
        white_noise = np.random.randn(6) * self.wrench_noise_std
        self.noisy_xwrench = self.xwrench_clean + self.wrench_drift + white_noise

        m_diag = np.diag(self.eef_dn_controller.Md)
        k_safe = np.maximum(k, 1e-3)
        d_diag = 3.5 * np.sqrt(m_diag * k_safe)

        if if_change_k:
            self.eef_dn_controller.Kd = np.diag(k_safe)
            self.eef_dn_controller.Dd = np.diag(d_diag)

        xc = self.eef_dn_controller.forward(
            x_d=self.xd,
            F_ext=self.noisy_xwrench,  # 传入有噪声的力
            x_d_dot=dxd,
            x_d_ddot=ddxd
        )

        pos_c = xc[0:3]
        rotvec_c = xc[3:6]
        quat_c = axisangle2quat(rotvec_c)
        pose_d = np.hstack((pos_c, quat_c))

        if_available = self.ctrl_eef(pose_d, if_touch=self.if_touch, de=self.de, fd_grp=self.fd_grp)

        if if_available:
            self.physics_step()
            reward, is_success, info = self.get_reward()
            info['ik_fail'] = False
            info['drop_fail'] = False

            if np.mean(self.left_touch_force) < self.touch_threshold and self.i_step > 150:
                reward = -100.0
                is_success = False
                info['drop_fail'] = True
                info['r_components'] = (-100.0, 0.0, 0.0, 0.0)

        else:
            self.xd = prev_xd
            self.dxd = prev_dxd
            self.dxd_filtered = prev_dxd_filtered
            self.dxd_prev = prev_dxd_prev
            self.eef_dn_controller.x_c = prev_xc
            self.eef_dn_controller.x_c_dot = prev_xc_dot
            self.eef_dn_controller.Kd = prev_kd
            self.eef_dn_controller.Dd = prev_dd

            reward = -100.0
            is_success = False

            pos_err = np.linalg.norm(self.grasp_pose[0:3] - self.insert_pose[0:3])

            q_g = np.array([self.grasp_pose[3], self.grasp_pose[4], self.grasp_pose[5], self.grasp_pose[6]])
            q_i = np.array([self.insert_pose[3], self.insert_pose[4], self.insert_pose[5], self.insert_pose[6]])
            cos_half_theta = np.abs(np.dot(q_g, q_i))
            ori_err = 2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0))

            force_norm = float(np.linalg.norm(self.xwrench_clean[0:3]))

            info = {
                'is_success': False,
                'pos_err': pos_err,
                'ori_err': ori_err,
                'force_norm': force_norm,
                'r_components': (-100.0, 0.0, 0.0, 0.0),
                'ik_fail': True,
                'drop_fail': False,
            }
        
        info['xwrench'] = self.xwrench_eef_left
        info['k'] = k

        self.obs_history.append(self._get_single_frame())

        next_obs = self.get_observation()
        self.i_step += 1
        done = is_success or (self.i_step >= self.step_max - 1) or (not if_available) or info.get('drop_fail', False)

        return next_obs, reward, done, info

    def _compute_smoothed_acceleration(self, dxd_raw):
        if self.dxd_filtered is None:
            self.dxd_filtered = dxd_raw.copy()
        else:
            self.dxd_filtered = self.alpha * dxd_raw + (1 - self.alpha) * self.dxd_filtered

        if self.dxd_prev is None:
            self.dxd_prev = dxd_raw.copy()
            return np.zeros(6)

        ddxd = (self.dxd_filtered - self.dxd_prev) / self.timestep_control
        self.dxd_prev = self.dxd_filtered.copy()

        return ddxd

    def _get_single_frame(self):
        grasp_pose = self.grasp_pose
        insert_pose = self.insert_pose

        # 🌟 加上视觉蒙眼误差
        true_pos_err = grasp_pose[0:3] - insert_pose[0:3]
        obs_pos_err = true_pos_err + self.obs_pos_noise

        rot_g = quat2mat(grasp_pose[3:7])
        rot_i = quat2mat(insert_pose[3:7])
        rot_err = rot_i.T @ rot_g
        euler_err, _ = mat2eul(rot_err)

        current_vel = self.eef_dn_controller.x_c_dot
        
        # 🌟 喂给神经网络的数据替换成带噪声的力觉
        f_ext_noisy = self.noisy_xwrench

        single_obs = np.concatenate([
            obs_pos_err,
            euler_err,
            current_vel,
            f_ext_noisy
        ]).astype(np.float32, copy=False)
        
        # CPU 版的 NaN 防御
        return np.nan_to_num(single_obs, nan=0.0)

    def get_observation(self):
        if len(self.obs_history) == 0:
            current_frame = self._get_single_frame()
            for _ in range(self.history_len):
                self.obs_history.append(current_frame.copy())

        return np.concatenate(list(self.obs_history), axis=0)

    def get_reward(self):
        grasp_pose = self.grasp_pose
        insert_pose = self.insert_pose

        pos_err = np.linalg.norm(grasp_pose[0:3] - insert_pose[0:3])
        xy_err = np.linalg.norm(grasp_pose[0:2] - insert_pose[0:2])
        z_err = np.linalg.norm(grasp_pose[2:3] - insert_pose[2:3])

        q_g = np.array([grasp_pose[3], grasp_pose[4], grasp_pose[5], grasp_pose[6]])
        q_i = np.array([insert_pose[3], insert_pose[4], insert_pose[5], insert_pose[6]])
        cos_half_theta = np.abs(np.dot(q_g, q_i))
        ori_err = 2.0 * np.arccos(np.clip(cos_half_theta, -1.0, 1.0))

        wrist_force = float(np.linalg.norm(self.xwrench_clean[0:3]))
        surface_force = float(np.abs(self.vise_touch))

        r_pos_progress = 300.0 * (self.prev_pos_err - pos_err)
        r_ori_progress = 30.0 * (self.prev_ori_err - ori_err)
        r_step = -0.0

        safe_force_threshold = 25.0
        r_force_penalty = 0.0
        if wrist_force > safe_force_threshold:
            r_force_penalty = -0.05 * (wrist_force - safe_force_threshold)

        r_search_bonus = 0.0
        if surface_force > 1.0 and pos_err > 0.01 and wrist_force < 15.0:
            r_search_bonus = 0.

        is_success = False
        r_success = 0.0
        if xy_err < 0.01 and z_err < 0.002 and ori_err < 0.15:
            if 1.0 <= wrist_force:
                is_success = True
                r_success = 300.0

        self.prev_pos_err = pos_err
        self.prev_ori_err = ori_err

        reward = r_step + r_pos_progress + r_ori_progress + r_force_penalty + r_search_bonus + r_success

        info = {
            'is_success': is_success,
            'pos_err': pos_err,
            'ori_err': ori_err,
            'force_norm': surface_force,
            'r_components': (r_step, r_pos_progress, r_force_penalty, r_search_bonus)
        }

        return reward, is_success, info

    @property
    def xwrench_clean(self):
        return - (self.xwrench_eef_left - self.wrench_bias)