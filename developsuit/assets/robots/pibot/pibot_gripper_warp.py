import os
import mujoco
import warp as wp
from developsuit.utils.transform_utils_torch import *

# 初始化 Warp（mujoco_warp 必须先初始化）
wp.init()
device="cuda" if torch.cuda.is_available() else "cpu"

class PiBot_warp:
    def __init__(self, num_envs=1):
        self.num_envs = num_envs

        # 加载 XML
        xml_path = os.path.join(os.path.dirname(__file__), "pibot.xml")
        self.mj_model = mujoco.MjModel.from_xml_path(xml_path)
        self.mj_data = mujoco.MjData(self.mj_model)

        # # 2. 核心：推送到 GPU 并开启 batch
        # # mjw_model 是共享的（节省显存），mjw_data 会创建 num_envs 个独立副本
        # self.mjw_model = mjw.put_model(self.mj_model)
        # self.mjw_data = mjw.put_data(self.mj_model, self.mj_data, nworld=num_envs)

        # 2. 查找所有元素的 ID（替代 dm_control 的 find 方法）
        # ===== 关节 ID 查找 =====
        joint_names = [
            "joint1_left", "joint2_left", "joint3_left", "joint4_left", "joint5_left", "joint6_left",
            "Left_1_Joint_gripper_left",
            "joint1_right", "joint2_right", "joint3_right", "joint4_right", "joint5_right", "joint6_right",
            "Left_1_Joint_gripper_right"
        ]
        self.joint_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, joint_names)
        self.joint_qpos_adrs = self.mj_model.jnt_qposadr[self.joint_ids]
        self.joint_dof_adrs = self.mj_model.jnt_dofadr[self.joint_ids]

        joint_names_left = ["joint1_left", "joint2_left", "joint3_left", "joint4_left", "joint5_left", "joint6_left"]
        self.joint_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, joint_names_left)
        self.joint_left_qpos_adrs = self.mj_model.jnt_qposadr[self.joint_left_ids]
        self.joint_left_dof_adrs = self.mj_model.jnt_dofadr[self.joint_left_ids]

        joint_name_left_gripper = ["Left_1_Joint_gripper_left"]
        self.joint_left_gripper_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, joint_name_left_gripper)
        self.joint_left_gripper_qpos_adrs = self.mj_model.jnt_qposadr[self.joint_left_gripper_ids]
        self.joint_left_gripper_dof_adrs = self.mj_model.jnt_dofadr[self.joint_left_gripper_ids]

        # 获取起始 ID
        start_id = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, ["stock"])[0]
        start_adr = self.mj_model.jnt_qposadr[start_id]
        # 针对 qpos (7维: 3位置 + 4四元数)
        self.stock_qpos_adrs = torch.arange(start_adr, start_adr + 7, device="cuda")
        # 针对 qvel (6维: 3线速度 + 3角速度)
        # 注意：自由关节在 nv 中只占 6 维，对应的起始地址通常也是 start_id（如果之前没有跳变）
        # 但更安全的方法是查 mj_model.jnt_dofadr[start_id]
        start_nv_adr = self.mj_model.jnt_dofadr[start_id]
        self.stock_qvel_adrs = torch.arange(start_nv_adr, start_nv_adr + 6, device="cuda")

        # ===== 几何（geom）ID 查找 =====
        geom_names = [
            "rack_cnt", "desk_cnt", "stock_cnt",
            "arm_base_link_left_cnt", "Link1_left_cnt", "Link2_left_cnt", "Link3_left_cnt",
            "Link4_left_cnt", "Link5_left_cnt", "Link6_left_cnt",
            "arm_base_link_right_cnt", "Link1_right_cnt", "Link2_right_cnt", "Link3_right_cnt",
            "Link4_right_cnt", "Link5_right_cnt", "Link6_right_cnt",
            "base_gripper_left_cnt", "Left_1_Link_gripper_left_cnt", "Left_Support_Link_gripper_left_cnt",
            "Left_2_Link_gripper_left_cnt", "Right_2_Link_gripper_left_cnt",
            "Right_1_Link_gripper_left_cnt", "Right_Support_Link_gripper_left_cnt",
            "base_gripper_right_cnt", "Left_1_Link_gripper_right_cnt", "Left_Support_Link_gripper_right_cnt",
            "Left_2_Link_gripper_right_cnt", "Right_2_Link_gripper_right_cnt",
            "Right_1_Link_gripper_right_cnt", "Right_Support_Link_gripper_right_cnt",
        ]
        self.geom_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_GEOM, geom_names)

        # ===== 位点（site）ID 查找 =====
        self.eef_site_names = ["end_effector_left", "end_effector_right"]
        self.eef_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, self.eef_site_names)

        self.eef_body_names = ["Link6_left", "Link6_right"]
        self.eef_body_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_BODY, self.eef_body_names)

        base_site_names = ["base_site_left", "base_site_right"]
        self.base_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, base_site_names)

        grasp_site_names = ["grasp_stock_site"]
        self.grasp_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, grasp_site_names)

        insert_site_names = ["insert_site"]
        self.insert_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, insert_site_names)

        self.gripper_left_site_names = ["gripper_left_1_site", "gripper_left_2_site"]
        self.gripper_left_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, self.gripper_left_site_names)

        self.gripper_left_body_names = ["Left_Support_Link_gripper_left", "Right_Support_Link_gripper_left"]
        self.gripper_left_body_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_BODY, self.gripper_left_body_names)

        self.wrench_site_left_names = ["eef_left_wrench"]
        self.wrench_site_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, self.wrench_site_left_names)

        # ===== 传感器（sensor）ID 查找 =====
        base_gyro_names = ["base_gyro_left", "base_gyro_right"]
        self.base_gyro_sensor_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, base_gyro_names)
        self.base_gyro_sensor_adrs = [self._find_sensor_adr(sid) for sid in self.base_gyro_sensor_ids]

        left_touch_names = ["gripper_left_1", "gripper_left_2"]
        self.left_touch_sensor_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, left_touch_names)
        self.left_touch_sensor_adrs = [self._find_sensor_adr(sid) for sid in self.left_touch_sensor_ids]

        self.F_sensor_left_names = ["F_eef_left"]
        self.F_sensor_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, self.F_sensor_left_names)
        self.F_sensor_left_adrs = [self._find_sensor_adr(sid) for sid in self.F_sensor_left_ids]

        self.T_sensor_left_names = ["T_eef_left"]
        self.T_sensor_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, self.T_sensor_left_names)
        self.T_sensor_left_adrs = [self._find_sensor_adr(sid) for sid in self.T_sensor_left_ids]

        # ===== 刚体（body）ID 查找 =====
        body_names = ["Link6_left"]
        self.body_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_BODY, body_names)

        # ===== 执行器（actuator）ID 查找 =====
        # 查找所有执行器（无需指定名称，直接获取全部ID）
        self.actuator_ids = list(range(self.mj_model.nu))  # nu 是执行器总数

        # 3. 保留原 DH 参数（无修改）
        self.DH_m = torch.tensor([[0., 0.2405, 0., 0.],
                              [torch.pi / 2, 0., 0., torch.pi / 2],
                              [torch.pi / 2, 0., 0.256, 0.],
                              [0., 0.210, 0., torch.pi / 2],
                              [0., 0., 0., -torch.pi / 2],
                              [0., 0.144, 0., torch.pi / 2]], device=device
                             )
        self.DH_m_end = torch.tensor([[0., 0.2, 0., 0.], ], device=device)

    def _find_element_ids(self, element_type, names):
        """
        通用元素查找方法：根据类型和名称列表返回ID列表
        :param element_type: mujoco.mjtObj 枚举（如 mjOBJ_JOINT）
        :param names: 元素名称列表
        :return: 对应ID列表（顺序与names一致）
        """
        ids = []
        for name in names:
            elem_id = mujoco.mj_name2id(self.mj_model, element_type, name)
            if elem_id == -1:
                raise ValueError(f"未找到元素：{name}（类型：{element_type}），请检查XML中的名称是否匹配")
            ids.append(elem_id)
        return ids

    def _find_sensor_adr(self, sensor_id):
        return self.mj_model.sensor_adr[sensor_id]
