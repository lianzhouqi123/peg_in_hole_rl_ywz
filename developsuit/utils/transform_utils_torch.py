"""
Utility functions of matrix and vector transformations (PyTorch version).

NOTE: convention for quaternions is (x, y, z, w)
"""

import torch

# 定义常量（适配PyTorch）
PI = torch.pi
EPS = torch.finfo(torch.float32).eps * 4.0  # 对应原numpy的float32精度
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

import torch


def mat2quat(rmat):
    """
    将旋转矩阵转换为四元数 (支持任意 Batch 维度)。
    输入形状: [..., 3, 3]
    输出形状: [..., 4] (顺序为 w, x, y, z)  <-- 修改了这里的注释
    """
    M = torch.as_tensor(rmat, dtype=torch.float32, device=device)
    batch_shape = M.shape[:-2]  # 获取前面的所有维度 (例如 [5] 或 [8, 6])

    # 1. 提取矩阵元素 [batch_shape]
    m00, m01, m02 = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    m10, m11, m12 = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    m20, m21, m22 = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]

    # 2. 批量构建对称矩阵 K
    # 我们先创建一个形状为 [*batch_shape, 4, 4] 的零矩阵
    K = torch.zeros((*batch_shape, 4, 4), dtype=torch.float32, device=device)

    K[..., 0, 0] = m00 - m11 - m22
    K[..., 1, 0] = m01 + m10
    K[..., 1, 1] = m11 - m00 - m22
    K[..., 2, 0] = m02 + m20
    K[..., 2, 1] = m12 + m21
    K[..., 2, 2] = m22 - m00 - m11
    K[..., 3, 0] = m21 - m12
    K[..., 3, 1] = m02 - m20
    K[..., 3, 2] = m10 - m01
    K[..., 3, 3] = m00 + m11 + m22

    # 填充对称部分 (K 是对称矩阵)
    # 虽然 eigh 只看下三角，但为了严谨我们可以除以 3 并利用对称性
    K /= 3.0

    # 3. 批量特征值分解
    # w_eig: [..., 4], V: [..., 4, 4]
    w_eig, V = torch.linalg.eigh(K)

    # 4. 提取最大特征值对应的特征向量
    # torch.argmax(w_eig, dim=-1) 得到最大特征值的索引 [...]
    # 我们需要从 V 的最后一列提取（eigh 默认从小到大排序，所以最大通常在最后一列）
    q_raw = V[..., :, -1]  # [..., 4]

    # 5. 调整顺序从 (x, y, z, w) 变为 (w, x, y, z)
    # 原算法中的 K 矩阵构造出来的特征向量顺序通常是 (x, y, z, w)
    x, y, z, w_q = q_raw[..., 0], q_raw[..., 1], q_raw[..., 2], q_raw[..., 3]

    # 【修改点 1】：将 w_q 放在列表的第一个
    q = torch.stack([w_q, x, y, z], dim=-1)

    # 6. 确保 w (现在是第一个元素) 为正 (Quaternion 双倍覆盖性质)
    # 【修改点 2】：w 现在对应的索引是 0
    neg_mask = (q[..., 0] < 0).unsqueeze(-1)
    q = torch.where(neg_mask, -q, q)

    return q


def quat2mat(quaternions):
    """
    输入: [..., 4] (顺序为 w, x, y, z)  <-- 【修改点 1】：更新注释
    输出: [..., 3, 3]
    """
    q = torch.as_tensor(quaternions, dtype=torch.float32, device=device)
    shape = q.shape[:-1]

    # 归一化并计算 2/n
    n = torch.sum(q ** 2, dim=-1, keepdim=True)
    # 处理 n < EPS 的情况，防止除零
    scale = torch.where(n > 1e-8, 2.0 / n, 0.0)

    # 批量计算 q * q.T 的外积部分 (此处手动展开以提高 Batch 效率)
    # 【修改点 2】：解包顺序改为 w, x, y, z 对应 0, 1, 2, 3
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, xy, xz, xw = x * x * scale[..., 0], x * y * scale[..., 0], x * z * scale[..., 0], x * w * scale[..., 0]
    yy, yz, yw = y * y * scale[..., 0], y * z * scale[..., 0], y * w * scale[..., 0]
    zz, zw = z * z * scale[..., 0], z * w * scale[..., 0]

    # 构建矩阵 (此处的组合公式无需修改，因为 x,y,z,w 已经正确赋值)
    res = torch.stack([
        1.0 - yy - zz, xy - zw, xz + yw,
        xy + zw, 1.0 - xx - zz, yz - xw,
        xz - yw, yz + xw, 1.0 - xx - yy
    ], dim=-1).reshape(*shape, 3, 3)

    return res


def quat2eul(quat, mode="ZYX"):  # 加上 device 参数
    """
    输入: [..., 4] (顺序为 w, x, y, z)  <-- 【修改点 1】：更新注释
    输出: [..., 3], mode
    """
    q = torch.as_tensor(quat, dtype=torch.float32, device=device)

    # 【修改点 2】：根据 (w, x, y, z) 的新顺序解包
    # 为了不破坏下方复杂的数学计算，我们保持变量名 q0(x), q1(y), q2(z), q3(w) 的含义不变
    q3 = q[..., 0]  # w 现在是第 0 位 (原代码中的 q3)
    q0 = q[..., 1]  # x 现在是第 1 位 (原代码中的 q0)
    q1 = q[..., 2]  # y 现在是第 2 位 (原代码中的 q1)
    q2 = q[..., 3]  # z 现在是第 3 位 (原代码中的 q2)

    if mode == "ZYX":
        sing_val = q0 * q2 - q1 * q3
        threshold = 0.5 - 1e-8

        # 默认计算 (公式无需任何修改)
        rx = torch.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
        ry = torch.asin(torch.clamp(2 * sing_val, -1.0, 1.0))
        rz = torch.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2))

        # 处理正向死锁
        pos_mask = sing_val > threshold
        rx = torch.where(pos_mask, 0.0, rx)
        ry = torch.where(pos_mask, torch.pi / 2, ry)
        rz = torch.where(pos_mask, -2 * torch.atan2(q1, q0), rz)

        # 处理负向死锁
        neg_mask = sing_val < -threshold
        rx = torch.where(neg_mask, 0.0, rx)
        ry = torch.where(neg_mask, -torch.pi / 2, ry)
        rz = torch.where(neg_mask, 2 * torch.atan2(q1, q0), rz)

    elif mode == "XZY":
        # (公式无需任何修改)
        rx = torch.atan2(2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q3 ** 2))
        ry = torch.atan2(2 * (q1 * q3 + q0 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2))
        rz = torch.asin(torch.clamp(2 * (q0 * q3 - q1 * q2), -1.0, 1.0))
    else:
        raise ValueError("Unsupported mode")

    return torch.stack([rx, ry, rz], dim=-1), mode


def mat2eul(mat, mode="ZYX"):
    mat = torch.as_tensor(mat, dtype=torch.float32, device=device)

    if mode == "ZYX":
        # mat[..., 0, 2] 是 sin(ry) 的负值
        sy = -mat[..., 0, 2]
        ry = torch.asin(torch.clamp(sy, -1.0, 1.0))

        # 万向节死锁检测
        cos_y = torch.cos(ry)
        singular_mask = torch.abs(cos_y) < 1e-8

        # 非奇异情况
        rz = torch.atan2(mat[..., 0, 1], mat[..., 0, 0])
        rx = torch.atan2(mat[..., 1, 2], mat[..., 2, 2])

        # 奇异情况 (简化处理)
        rz_sing = torch.acos(torch.clamp(mat[..., 2, 0], -1.0, 1.0))

        rz = torch.where(singular_mask, rz_sing, rz)
        rx = torch.where(singular_mask, 0.0, rx)

        return torch.stack([rx, ry, rz], dim=-1), mode
    else:
        raise ValueError("Unsupported mode")


def _rot_base(angle, axis):
    angle = torch.as_tensor(angle, dtype=torch.float32, device=device)
    c, s = torch.cos(angle), torch.sin(angle)
    o = torch.ones_like(angle)
    z = torch.zeros_like(angle)

    if axis == 'x':
        flat = [o, z, z, z, c, s, z, -s, c]
    elif axis == 'y':
        flat = [c, z, -s, z, o, z, s, z, c]
    elif axis == 'z':
        flat = [c, s, z, -s, c, z, z, z, o]

    return torch.stack(flat, dim=-1).reshape(*angle.shape, 3, 3)


def rotx(angle): return _rot_base(angle, 'x')


def roty(angle): return _rot_base(angle, 'y')


def rotz(angle): return _rot_base(angle, 'z')


def clip_q(q):
    q = torch.as_tensor(q, dtype=torch.float32, device=device)
    return (q + torch.pi) % (2 * torch.pi) - torch.pi