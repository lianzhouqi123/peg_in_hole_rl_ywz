"""
Utility functions of matrix and vector transformations (PyTorch version).

NOTE: convention for quaternions is (x, y, z, w)
"""

import torch

# 定义常量（适配PyTorch）
PI = torch.pi
EPS = torch.finfo(torch.float32).eps * 4.0  # 对应原numpy的float32精度
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def mat2quat(rmat):
    """
    将旋转矩阵转换为四元数 (支持任意 Batch 维度)。
    输入形状: [..., 3, 3]
    输出形状: [..., 4] (顺序为 x, y, z, w)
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
    # w: [..., 4], V: [..., 4, 4]
    w, V = torch.linalg.eigh(K)

    # 4. 提取最大特征值对应的特征向量
    # torch.argmax(w, dim=-1) 得到最大特征值的索引 [...]
    # 我们需要从 V 的最后一列提取（eigh 默认从小到大排序，所以最大通常在最后一列）
    q_raw = V[..., :, -1]  # [..., 4]

    # 5. 调整顺序从 (w, x, y, z) 变为 (x, y, z, w)
    # 原算法中的 K 矩阵构造出来的特征向量顺序通常是 (x, y, z, w)
    # 这里的 inds 处理需要对应你之前的逻辑
    x, y, z, w_q = q_raw[..., 0], q_raw[..., 1], q_raw[..., 2], q_raw[..., 3]
    q = torch.stack([x, y, z, w_q], dim=-1)

    # 6. 确保 w (最后一个元素) 为正 (Quaternion 双倍覆盖性质)
    # 找到 w < 0 的掩码
    neg_mask = (q[..., 3] < 0).unsqueeze(-1)
    q = torch.where(neg_mask, -q, q)

    return q


def quat2mat(quaternions):
    """
    输入: [..., 4] (x, y, z, w)
    输出: [..., 3, 3]
    """
    q = torch.as_tensor(quaternions, dtype=torch.float32, device=device)
    shape = q.shape[:-1]

    # 归一化并计算 2/n
    n = torch.sum(q ** 2, dim=-1, keepdim=True)
    # 处理 n < EPS 的情况，防止除零
    scale = torch.where(n > 1e-8, 2.0 / n, 0.0)

    # 批量计算 q * q.T 的外积部分 (此处手动展开以提高 Batch 效率)
    # 我们需要构建 q2[i, j] = q[i] * q[j] * scale
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, xy, xz, xw = x * x * scale[..., 0], x * y * scale[..., 0], x * z * scale[..., 0], x * w * scale[..., 0]
    yy, yz, yw = y * y * scale[..., 0], y * z * scale[..., 0], y * w * scale[..., 0]
    zz, zw = z * z * scale[..., 0], z * w * scale[..., 0]

    # 构建矩阵
    res = torch.stack([
        1.0 - yy - zz, xy - zw, xz + yw,
        xy + zw, 1.0 - xx - zz, yz - xw,
        xz - yw, yz + xw, 1.0 - xx - yy
    ], dim=-1).reshape(*shape, 3, 3)

    return res


def quat2eul(quat, mode="ZYX"):
    """
    输入: [..., 4] (x, y, z, w)
    输出: [..., 3], mode
    """
    q = torch.as_tensor(quat, dtype=torch.float32, device=device)
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    if mode == "ZYX":
        sing_val = q0 * q2 - q1 * q3
        threshold = 0.5 - 1e-8

        # 默认计算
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