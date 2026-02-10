import torch
import warp as wp


class PiBot_Warp_Controller:
    def __init__(self, nworld, mjw_model, mjw_data, jnt_dof_ids, timestep, kp, damping_ratio, ki, min_effort=-60.0,
                 max_effort=60.0, device="cuda"):
        self.nworld = nworld
        self.device = device
        self.mjw_model = mjw_model
        self.mjw_data = mjw_data
        jnt_dof_ids = torch.tensor(jnt_dof_ids, device=device).long()
        self.jnt_qpos_adrs = wp.to_torch(mjw_model.jnt_qposadr)[jnt_dof_ids]
        self.jnt_dof_adrs = wp.to_torch(mjw_model.jnt_dofadr)[jnt_dof_ids]
        self._timestep = timestep

        # 增益转为 Tensor 并移动到 GPU (Shape: [1, num_joints])
        self._kp = torch.tensor(kp, device=device).float()
        self._kd = 2 * torch.sqrt(self._kp) * damping_ratio
        self._ki = torch.tensor(ki, device=device).float()

        self._min_effort = min_effort
        self._max_effort = max_effort

        # 积分项初始化 (Shape: [nworld, num_joints])
        num_joints = len(jnt_dof_ids)
        self.integral = torch.zeros((nworld, num_joints), device=device)

    def run(self, target_qpos, target_ddq_grp=None, grp_joint_id=None):
        """
        target_qpos: [nworld, num_joints]
        target_ddq_grp: [nworld, 1] (可选)
        """
        # 1. 获取当前状态 (从 mjw_data 映射的 torch 视图中切片)
        # qpos 形状为 [nworld, nq]，根据 dof_ids 提取对应的关节
        qpos = wp.to_torch(self.mjw_data.qpos)[:, self.jnt_qpos_adrs]
        qvel = wp.to_torch(self.mjw_data.qvel)[:, self.jnt_dof_adrs]

        # 2. 计算 PID 误差
        q_error = target_qpos - qpos
        self.integral += q_error * self._timestep

        # 计算目标加速度 target_ddq: [nworld, num_joints]
        target_ddq = self._kp * q_error - self._kd * qvel + self._ki * self.integral

        # 处理特殊的夹爪控制 (如有)
        if target_ddq_grp is not None and grp_joint_id is not None:
            target_ddq[:, grp_joint_id] = target_ddq_grp.squeeze()
            self.integral[:, grp_joint_id] = 0

        # 3. 动力学补偿：Torque = M * ddq + bias
        # 获取批量质量矩阵 M: [nworld, nv, nv]
        # 获取批量偏置力 bias: [nworld, nv]
        M_full = wp.to_torch(self.mjw_data.qM)  # nM 是 MuJoCo 的质量矩阵
        bias_full = wp.to_torch(self.mjw_data.qfrc_bias)

        # 提取相关关节的子矩阵
        # M 形状应为 [nworld, num_joints, num_joints]
        M = M_full[:, self.jnt_dof_adrs, :][:, :, self.jnt_dof_adrs]
        bias = bias_full[:, self.jnt_dof_adrs]

        # 4. 执行批量矩阵乘法 (BMM)
        # torch.bmm 要求输入为 [B, N, M] 和 [B, M, P]
        # target_ddq.unsqueeze(-1) -> [nworld, num_joints, 1]
        torque = torch.bmm(M, target_ddq.unsqueeze(-1)).squeeze(-1)
        torque += bias

        # 5. 限幅并写入控制
        torque = torch.clamp(torque, self._min_effort, self._max_effort)

        # 将结果写入 mjw_data.ctrl
        # 注意：这里假设执行器顺序与关节顺序一致，如果不一致需通过 id 映射
        ctrl_view = wp.to_torch(self.mjw_data.ctrl)
        ctrl_view[:, :] = torque
