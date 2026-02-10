import time
import torch
import mujoco
import mujoco_warp as mjw
import warp as wp
import os

wp.init()
torch.cuda.set_device(0)
DEVICE = wp.get_device("cuda:0")

# ===================== 1. 初始化 mujoco_warp 数据（GPU） =====================
xml_path = f"../developsuit/assets/robots/pibot/pibot.xml"
mj_model = mujoco.MjModel.from_xml_path(xml_path)
mj_data = mujoco.MjData(mj_model)
mjw_model = mjw.put_model(mj_model)
mjw_data = mjw.put_data(mj_model, mj_data)

# 提取小数组（末端执行器的 xmat 和 xpos，总元素 < 20）
eef_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "end_effector_left")
xpos_wp = mjw_data.site_xpos[eef_site_id]  # (3,) 小数组
xmat_wp = mjw_data.site_xmat[eef_site_id]  # (9,) 小数组

# 零拷贝转换为 PyTorch GPU tensor
xpos_torch = wp.to_torch(xpos_wp)  # (3,) cuda:0
xmat_torch = wp.to_torch(xmat_wp)  # (9,) cuda:0

# ===================== 2. Warp 核函数实现（小数组计算） =====================
@wp.kernel
def warp_mat2quat(xmat: wp.array(dtype=wp.float32), quat: wp.array(dtype=wp.float32)):
    tid = wp.tid()
    m00 = xmat[0]; m01 = xmat[1]; m02 = xmat[2]
    m10 = xmat[3]; m11 = xmat[4]; m12 = xmat[5]
    m20 = xmat[6]; m21 = xmat[7]; m22 = xmat[8]
    tr = m00 + m11 + m22
    if tr > 0:
        S = wp.sqrt(tr + 1.0) * 2.0
        quat[3] = 0.25 * S
        quat[0] = (m21 - m12) / S
        quat[1] = (m02 - m20) / S
        quat[2] = (m10 - m01) / S

def warp_compute_eef_pose():
    """Warp GPU 计算末端位姿（小数组）"""
    quat_wp = wp.zeros(4, dtype=wp.float32, device=DEVICE)
    # 启动核函数（核心开销点）
    wp.launch(
        kernel=warp_mat2quat,
        dim=1,
        inputs=[xmat_wp, quat_wp],
        device=DEVICE
    )
    # 拼接位置和四元数（需额外核函数/循环）
    pose_wp = wp.concat([xpos_wp, quat_wp])
    return pose_wp

# ===================== 3. PyTorch 实现（小数组计算） =====================
def torch_mat2quat(xmat):
    """PyTorch GPU 计算四元数（无核函数，直接 API）"""
    xmat = xmat.reshape(3, 3)
    tr = torch.trace(xmat)
    S = torch.sqrt(tr + 1.0) * 2.0
    qw = 0.25 * S
    qx = (xmat[2,1] - xmat[1,2]) / S
    qy = (xmat[0,2] - xmat[2,0]) / S
    qz = (xmat[1,0] - xmat[0,1]) / S
    return torch.stack([qx, qy, qz, qw])

def torch_compute_eef_pose():
    """PyTorch GPU 计算末端位姿（小数组）"""
    quat_torch = torch_mat2quat(xmat_torch)
    pose_torch = torch.cat([xpos_torch, quat_torch])
    return pose_torch

# ===================== 4. 性能测试 =====================
def benchmark(func, name, iterations=10000):
    """性能测试函数"""
    # 预热
    for _ in range(100):
        func()
    # 计时
    start = time.time()
    for _ in range(iterations):
        func()
    torch.cuda.synchronize()  # 等待 GPU 完成
    end = time.time()
    avg_time = (end - start) / iterations * 1e6  # 微秒/次
    print(f"{name} 平均耗时: {avg_time:.2f} μs/次")
    return avg_time

# 运行测试
print("===== 小数组 GPU 计算性能对比 =====")
warp_time = benchmark(warp_compute_eef_pose, "Warp (GPU)")
torch_time = benchmark(torch_compute_eef_pose, "PyTorch (GPU)")
print(f"\nPyTorch 比 Warp 快 {warp_time/torch_time:.2f} 倍")