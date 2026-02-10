import os
import mujoco
import mujoco_warp as mjw
import warp as wp
import torch
import time

# 1. 初始化 Warp
wp.init()
device = "cuda" if torch.cuda.is_available() else "cpu"


class PiBotParallel:
    def __init__(self, num_envs=2048):
        self.num_envs = num_envs

        # 加载 XML
        xml_path = os.path.join(os.path.dirname(__file__), "pibot.xml")
        self.mj_model = mujoco.MjModel.from_xml_path(xml_path)
        self.mj_data = mujoco.MjData(self.mj_model)

        # 2. 核心：推送到 GPU 并开启 batch
        # mjw_model 是共享的（节省显存），mjw_data 会创建 num_envs 个独立副本
        self.mjw_model = mjw.put_model(self.mj_model)
        self.mjw_data = mjw.put_data(self.mj_model, self.mj_data, nworld=num_envs)

        # 2. 查找所有元素的 ID（替代 dm_control 的 find 方法）
        # ===== 关节 ID 查找 =====
        joint_names = [
            "joint1_left", "joint2_left", "joint3_left", "joint4_left", "joint5_left", "joint6_left",
            "Left_1_Joint_gripper_left",
            "joint1_right", "joint2_right", "joint3_right", "joint4_right", "joint5_right", "joint6_right",
            "Left_1_Joint_gripper_right"
        ]
        self.joint_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, joint_names)

        joint_names_left = ["joint1_left", "joint2_left", "joint3_left", "joint4_left", "joint5_left",
                            "joint6_left"]
        self.joint_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, joint_names_left)

        joint_name_left_gripper = ["Left_1_Joint_gripper_left"]
        self.joint_left_gripper_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, joint_name_left_gripper)

        self.stock_joint_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_JOINT, ["stock"])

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

        base_site_names = ["base_site_left", "base_site_right"]
        self.base_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, base_site_names)

        grasp_site_names = ["grasp_stock_site"]
        self.grasp_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, grasp_site_names)

        insert_site_names = ["insert_site"]
        self.insert_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, insert_site_names)

        self.gripper_left_site_names = ["gripper_left_1_site", "gripper_left_2_site"]
        self.gripper_left_site_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, self.gripper_left_site_names)

        self.wrench_site_left_names = ["eef_left_wrench"]
        self.wrench_site_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SITE, self.wrench_site_left_names)

        # ===== 传感器（sensor）ID 查找 =====
        base_gyro_names = ["base_gyro_left", "base_gyro_right"]
        self.base_gyro_sensor_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, base_gyro_names)

        left_touch_names = ["gripper_left_1", "gripper_left_2"]
        self.left_touch_sensor_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, left_touch_names)

        self.F_sensor_left_names = ["F_eef_left"]
        self.F_sensor_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, self.F_sensor_left_names)

        self.T_sensor_left_names = ["T_eef_left"]
        self.T_sensor_left_ids = self._find_element_ids(mujoco.mjtObj.mjOBJ_SENSOR, self.T_sensor_left_names)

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

        # 3. 映射控制量：建立一个形状为 [2048, 执行器数量] 的 Torch Tensor
        # 对这个 Tensor 的任何修改会直接反映在 GPU 显存中，无需 CPU 拷贝
        self.ctrl_torch = wp.to_torch(self.mjw_data.ctrl)

        self.nu = self.mj_model.nu
        print(f"✅ 已初始化 {num_envs} 个并行环境。")
        print(f"控制矩阵形状: {self.ctrl_torch.shape}")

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

    def step(self, actions):
        """
        actions: 必须是 (num_envs, nu) 的 torch.Tensor (GPU)
        """
        # 直接覆盖整个控制缓冲区
        self.ctrl_torch.copy_(actions)

        # GPU 一次性计算所有环境的物理步进
        mjw.step(self.mjw_model, self.mjw_data)


def text_env():
    num_envs = 2048
    bot_fleet = PiBotParallel(num_envs=num_envs)

    # 4. 准备随机指令：给 2048 个机器人的每个关节生成不同的随机力
    # 形状为 [2048, 14] (假设你有 14 个 actuator)
    random_actions = (torch.rand((num_envs, bot_fleet.nu), device=device) - 0.5) * 2.0

    print(f"\n🚀 开始执行 10 步批量仿真...")

    # 首次运行会触发编译（刚才讨论过的 JIT）
    bot_fleet.step(random_actions)

    start_time = time.time()

    for i in range(10):
        t0 = time.time()

        # 批量执行
        bot_fleet.step(random_actions)

        # 验证：获取所有机器人第 0 个 site 的全局位置 (形状: [2048, 3])
        # site_xpos 原形状为 [batch, num_sites, 3]
        all_pos = wp.to_torch(bot_fleet.mjw_data.site_xpos)

        t1 = time.time()
        print(f"Step {i + 1:02d} | 耗时: {(t1 - t0) * 1000:7.2f} ms")

    total_time = time.time() - start_time
    total_frames = num_envs * 10
    fps = total_frames / total_time

    print("-" * 40)
    print(f"🏁 测试完成！")
    print(f"总计处理帧数: {total_frames}")
    print(f"平均吞吐率 (FPS): {fps:.2f} frames/sec")
    print(f"单步物理计算耗时: {(total_time / 10) * 1000:.2f} ms (含 2048 个环境)")


def text_speed():
    # 测试不同的并行规模：从 1 到 16384 (根据 4090D 性能建议的范围)
    nworld_list = [1, 64, 256, 1024, 2048, 4096, 8192, 16384]
    results = []

    bot_fleet = PiBotParallel(num_envs=1)
    actions = torch.randn((1, bot_fleet.nu), device=device)
    # 2. 预热 (Warm-up)：确保 JIT 编译完成，不计入时间
    bot_fleet.step(actions)
    torch.cuda.synchronize()  # 等待 GPU 完成操作
    print(f"{'nworld':>8} | {'Step Time (ms)':>15} | {'FPS':>15} | {'Speedup':>10}")
    print("-" * 55)

    base_fps = 0

    for n in nworld_list:
        try:
            # 1. 实例化当前规模的环境
            bot_fleet = PiBotParallel(num_envs=n)
            actions = torch.randn((n, bot_fleet.nu), device=device)

            # 2. 预热 (Warm-up)：确保 JIT 编译完成，不计入时间
            bot_fleet.step(actions)
            torch.cuda.synchronize()  # 等待 GPU 完成操作

            # 3. 正式测试 (运行 50 步取平均值)
            num_steps = 50
            start_time = time.time()

            for _ in range(num_steps):
                bot_fleet.step(actions)

            torch.cuda.synchronize()  # 关键：确保所有计算完成再结束计时
            end_time = time.time()

            # 4. 计算指标
            total_time = end_time - start_time
            avg_step_time_ms = (total_time / num_steps) * 1000
            fps = (n * num_steps) / total_time

            if n == 1:
                base_fps = fps
            speedup = fps / base_fps

            print(f"{n:8d} | {avg_step_time_ms:15.2f} | {fps:15.2f} | {speedup:9.1f}x")
            results.append((n, avg_step_time_ms, fps))

            # 释放对象（虽然 Warp 底层内存释放取决于 GC，但置空有助于减少占用）
            del bot_fleet
            del actions

        except Exception as e:
            print(f"{n:8d} | 出错: {e} (可能是显存溢出)")
            break

    print("-" * 55)
    print("测试结论：当 Speedup 增长开始明显变慢时，即达到了你显卡的算力饱和点。")


if __name__ == "__main__":
    text_env()
    # text_speed()
