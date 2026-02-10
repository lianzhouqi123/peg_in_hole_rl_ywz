import torch
import time


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    """将角度限制在 (-pi, pi] 之间，支持张量。"""
    return (x + torch.pi) % (2 * torch.pi) - torch.pi

def rot_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    """
    四元数 (N, 4) -> 旋转矩阵 (N, 3, 3)
    q 格式为 (w, x, y, z)
    """
    # 归一化
    q = q / torch.norm(q, dim=-1, keepdim=True).clamp(min=1e-9)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # 构建旋转矩阵分量
    r00 = 1 - 2*(y**2 + z**2)
    r01 = 2*(x*y - z*w)
    r02 = 2*(x*z + y*w)

    r10 = 2*(x*y + z*w)
    r11 = 1 - 2*(x**2 + z**2)
    r12 = 2*(y*z - x*w)

    r20 = 2*(x*z - y*w)
    r21 = 2*(y*z + x*w)
    r22 = 1 - 2*(x**2 + y**2)

    # 堆叠成 (N, 3, 3)
    R = torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1)
    ], dim=-2)
    return R

# =========================
# MDH Forward Kinematics
# =========================
def mdh_A_batch(a, alpha, d, theta):
    """
    Modified DH 变换矩阵 (N, 4, 4)
    """
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    ct, st = torch.cos(theta), torch.sin(theta)

    N = theta.shape[0]
    device = theta.device

    # 构建 4x4 矩阵
    # 也可以使用 torch.stack 组合
    T = torch.zeros((N, 4, 4), device=device)
    T[:, 0, 0], T[:, 0, 1], T[:, 0, 2], T[:, 0, 3] = ct, -st, 0.0, a
    T[:, 1, 0], T[:, 1, 1], T[:, 1, 2], T[:, 1, 3] = st * ca, ct * ca, -sa, -sa * d
    T[:, 2, 0], T[:, 2, 1], T[:, 2, 2], T[:, 2, 3] = st * sa, ct * sa, ca, ca * d
    T[:, 3, 3] = 1.0
    return T


def fk_mdh_batch(q, params, n=6):
    """前向动力学 (N, 4, 4)"""
    N = q.shape[0]
    T = torch.eye(4, device=q.device).unsqueeze(0).expand(N, -1, -1)
    for i in range(n):
        theta = q[:, i] + params['offset'][i]
        T = torch.bmm(T, mdh_A_batch(params['a'][i], params['alpha'][i], params['d'][i], theta))
    return T

# =========================
# RM65 MDH Parameters (from your table)
# Units: meters, radians
# =========================
# def rm65_analytical_ik_torch(
#         target_pos,  # (N, 3)
#         target_R,  # (N, 3, 3)
#         d6_tcp_m=0.1612,
#         device="cuda"
# ):
#     N = target_pos.shape[0]
#
#     # 参数准备 (将常数变为 tensor)
#     mm = 1e-3
#     a = torch.tensor([0, 0, 256, 0, 0, 0], device=device) * mm
#     alpha = torch.deg2rad(torch.tensor([0, 90, 0, 90, -90, 90], device=device))
#     d = torch.tensor([240.5, 0, 0, 210, 0, d6_tcp_m * 1000], device=device) * mm
#     offset = torch.deg2rad(torch.tensor([0, 90, 90, 0, 0, 0], device=device))
#     params = dict(a=a, alpha=alpha, d=d, offset=offset)
#
#     # 1. Wrist Center (p_wc)
#     z6 = target_R[:, :, 2]
#     p_wc = target_pos - d[5] * z6
#     xw, yw, zw = p_wc[:, 0], p_wc[:, 1], p_wc[:, 2]
#
#     # 2. Solve q1 (这里只演示一种主要的 Branch，实际完整版需处理 q1_candidates)
#     q1 = wrap_to_pi(torch.atan2(yw, xw) + torch.pi)
#     r = torch.hypot(xw, yw)
#
#     # 3. Solve q3 (Law of cosines)
#     d1, a2, d4 = d[0], a[2], d[3]
#     zp = zw - d1
#     L2 = r * r + zp * zp
#     cos_q3 = (L2 - a2 ** 2 - d4 ** 2) / (2.0 * a2 * d4)
#     cos_q3 = torch.clamp(cos_q3, -1.0, 1.0)
#     q3 = torch.acos(cos_q3)  # Elbow up
#
#     # 4. Solve q2
#     gamma = torch.atan2(r, zp)
#     beta = torch.atan2(d4 * torch.sin(q3), a2 + d4 * torch.cos(q3))
#     q2 = gamma - beta
#
#     # 5. Solve q4, q5, q6 (Wrist Orientation)
#     # 构造当前前 3 轴的位姿
#     q_first3 = torch.stack([q1, q2, q3,
#                             torch.zeros_like(q1), torch.zeros_like(q1), torch.zeros_like(q1)], dim=-1)
#     T03 = fk_mdh_batch(q_first3, params, n=3)
#     R03 = T03[:, :3, :3]
#     R36 = torch.bmm(R03.transpose(1, 2), target_R)
#
#     # 从 R36 提取欧拉角 (基于 MDH 布局)
#     r13 = R36[:, 0, 2]
#     r21, r22, r23 = R36[:, 1, 0], R36[:, 1, 1], R36[:, 1, 2]
#     r33 = R36[:, 2, 2]
#
#     q5 = torch.atan2(torch.hypot(r21, r22), -r23)
#     q4 = torch.atan2(r33, r13)
#     q6 = torch.atan2(-r22, r21)
#
#     solutions = torch.stack([q1, q2, q3, q4, q5, q6], dim=-1)
#     return wrap_to_pi(solutions)


def rm65_analytical_ik_torch(
        target_pos,  # (N, 3)
        target_R,  # (N, 3, 3)
        d6_tcp_m=0.1612,
        device="cuda"
):
    N = target_pos.shape[0]

    # 参数准备 (将常数变为 tensor)
    mm = 1e-3
    a = torch.tensor([0, 0, 256, 0, 0, 0], device=device) * mm
    alpha = torch.deg2rad(torch.tensor([0, 90, 0, 90, -90, 90], device=device))
    d = torch.tensor([240.5, 0, 0, 210, 0, d6_tcp_m * 1000], device=device) * mm
    offset = torch.deg2rad(torch.tensor([0, 90, 90, 0, 0, 0], device=device))
    params = dict(a=a, alpha=alpha, d=d, offset=offset)

    # 1. Wrist Center (p_wc)
    z6 = target_R[:, :, 2]
    p_wc = target_pos - d[5] * z6
    xw, yw, zw = p_wc[:, 0], p_wc[:, 1], p_wc[:, 2]

    # 2. q1 的两个分支: Shoulder Left / Right
    q1_sol1 = torch.atan2(yw, xw)
    q1_sol2 = wrap_to_pi(q1_sol1 + torch.pi)

    # 3. q3 的两个分支: Elbow Up / Down
    d1, a2, d4 = d[0], a[2], d[3]
    r = torch.hypot(xw, yw)
    zp = zw - d1
    L2 = r * r + zp * zp
    cos_q3 = (L2 - a2 ** 2 - d4 ** 2) / (2.0 * a2 * d4)
    cos_q3 = torch.clamp(cos_q3, -1.0, 1.0)
    q3_val = torch.acos(cos_q3)

    # 构造 4 种大臂组合 (q1, r, q3)
    # 组合: (q1_s1, r, q3_v), (q1_s1, r, -q3_v), (q1_s2, -r, q3_v), (q1_s2, -r, -q3_v)
    configs = [
        (q1_sol1, r, q3_val),
        (q1_sol1, r, -q3_val),
        (q1_sol2, -r, q3_val),
        (q1_sol2, -r, -q3_val)
    ]

    all_8_solutions = []

    for q1_i, r_i, q3_i in configs:
        # 4. 计算 q2
        gamma = torch.atan2(r_i, zp)
        beta = torch.atan2(d4 * torch.sin(q3_i), a2 + d4 * torch.cos(q3_i))
        q2_i = gamma - beta

        # 5. 计算手腕 (Wrist Orientation)
        # 构造前三轴旋转 R03
        q_pre = torch.stack([q1_i, q2_i, q3_i,
                             torch.zeros_like(q1_i), torch.zeros_like(q1_i), torch.zeros_like(q1_i)], dim=-1)
        # 注意：此处需使用你之前的 MDH 批量正运动学函数，取前三轴结果
        T03 = fk_mdh_batch(q_pre, params, n=3)
        R03 = T03[:, :3, :3]
        R36 = torch.bmm(R03.transpose(1, 2), target_R)

        # 提取手腕角度 (基于 ZYZ 或类似布局，取决于你的 MDH 结构)
        # 分支 1: q5 > 0
        r23 = R36[:, 1, 2]
        r21, r22 = R36[:, 1, 0], R36[:, 1, 1]
        r13, r33 = R36[:, 0, 2], R36[:, 2, 2]

        q5_a = torch.atan2(torch.hypot(r21, r22), -r23)
        q4_a = torch.atan2(r33, r13)
        q6_a = torch.atan2(-r22, r21)
        all_8_solutions.append(torch.stack([q1_i, q2_i, q3_i, q4_a, q5_a, q6_a], dim=-1))

        # 分支 2: q5 < 0 (Wrist Flip)
        q5_b = -q5_a
        q4_b = wrap_to_pi(q4_a + torch.pi)
        q6_b = wrap_to_pi(q6_a + torch.pi)
        all_8_solutions.append(torch.stack([q1_i, q2_i, q3_i, q4_b, q5_b, q6_b], dim=-1))

    # 6. 堆叠结果
    # 最终形状: [N, 8, 6]
    solutions = torch.stack(all_8_solutions, dim=1)
    return wrap_to_pi(solutions)


def rm65_analytical_ik_quat_torch(
    target_pos: torch.Tensor,       # 形状: (N, 3)
    target_quat_wxyz: torch.Tensor, # 形状: (N, 4)
    d6_tcp_m: float = 0.1612,
    device: str = "cuda"
) -> torch.Tensor:
    """
    RM65 逆运动学包装函数 (Torch Batch 版)
    支持从四元数 (wxyz) 直接求解。
    """
    # 1. 确保输入是 Tensor 并移动到指定设备
    target_pos = target_pos.to(device).float()
    target_quat_wxyz = target_quat_wxyz.to(device).float()

    # 2. 批量将四元数转换为旋转矩阵 (N, 3, 3)
    # 使用之前定义的 rot_from_quat_wxyz 函数
    R = rot_from_quat_wxyz(target_quat_wxyz)

    # 3. 调用批量 IK 核心函数
    # 返回形状: (N, 6)
    return rm65_analytical_ik_torch(
        target_pos,
        R,
        d6_tcp_m=d6_tcp_m,
        device=device
    )


def run_torch_batch_test(N=2048, device="cuda"):
    # 1. 准备参数 (确保与之前定义的 rm65_params 一致)
    mm = 1e-3
    a = torch.tensor([0, 0, 256, 0, 0, 0], device=device).float() * mm
    alpha = torch.deg2rad(torch.tensor([0, 90, 0, 90, -90, 90], device=device).float())
    d = torch.tensor([240.5, 0, 0, 210, 0, 161.2], device=device).float() * mm
    offset = torch.deg2rad(torch.tensor([0, 90, 90, 0, 0, 0], device=device).float())

    jlim = torch.deg2rad(torch.tensor([
        [-178, 178], [-130, 130], [-135, 135],
        [-178, 178], [-128, 128], [-360, 360]
    ], device=device).float())

    params = dict(a=a, alpha=alpha, d=d, offset=offset)

    print(f"=== 开始 Torch Batch 测试 (N={N}, Device={device}) ===")

    # 2. 随机生成 N 组关节角作为真值 (Ground Truth)
    q_true = torch.rand((N, 6), device=device) * (jlim[:, 1] - jlim[:, 0]) + jlim[:, 0]
    # q_true = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], device=device).unsqueeze(0).expand(N, -1)  # 测试用固定值


    # 3. 并行前向动力学 (FK) 获取目标位姿
    # 注意：这里调用之前定义的 fk_mdh_batch
    t_fk_start = time.perf_counter()
    T_target = fk_mdh_batch(q_true, params, n=6)
    p_target = T_target[:, :3, 3]
    R_target = T_target[:, :3, :3]
    torch.cuda.synchronize()  # 确保 GPU 计算完成
    print(f"Batch FK 耗时: {(time.perf_counter() - t_fk_start) * 1000:.3f} ms")

    # 4. 并行逆运动学 (IK) 求解
    t_ik_start = time.perf_counter()
    # 调用重构后的 Torch 版 IK
    q_sols = rm65_analytical_ik_torch(p_target, R_target, device=device)
    torch.cuda.synchronize()
    t_ik_end = time.perf_counter()

    total_ik_ms = (t_ik_end - t_ik_start) * 1000.0
    print(f"Batch IK 总耗时: {total_ik_ms:.3f} ms")
    print(f"平均每个 IK 耗时: {total_ik_ms / N:.6f} ms")

    # 5. 验证结果 (将解代回 FK 检查误差)
    T_sol = fk_mdh_batch(q_sols, params, n=6)
    p_sol = T_sol[:, :3, 3]
    R_sol = T_sol[:, :3, :3]

    # 计算位置误差 (Euclidean) 和 姿态误差 (Frobenius)
    pos_err = torch.norm(p_sol - p_target, dim=-1)
    # Frobenius norm: sqrt(sum(diag((R1-R2).T @ (R1-R2))))
    rot_err = torch.norm(R_sol - R_target, p='fro', dim=(1, 2))

    # 统计成功率 (阈值：1mm 和 0.01 姿态误差)
    success_mask = (pos_err < 1e-3) & (rot_err < 1e-2)
    n_success = torch.sum(success_mask).item()

    # 6. 报告
    print("-" * 30)
    print(f"成功率: {n_success}/{N} ({n_success / N * 100:.2f}%)")
    if n_success > 0:
        print(f"平均位置误差: {torch.mean(pos_err[success_mask]) * 1000:.6f} mm")
        print(f"最大位置误差: {torch.max(pos_err[success_mask]) * 1000:.6f} mm")
        print(f"平均姿态误差: {torch.mean(rot_err[success_mask]):.6e}")

    # 打印其中一个例子的详细对比
    idx = 0
    print("-" * 30)
    print(f"示例对比 (Index {idx}):")
    print(f"  True q: {q_true[idx].cpu().numpy()}")
    print(f"  Sol  q: {q_sols[idx].cpu().numpy()}")
    print(f"  Pos Err: {pos_err[idx].item() * 1000:.6f} mm")


if __name__ == "__main__":
    # 第一次运行会包含 CUDA 初始化开销，建议 N 设大一点看平均性能
    run_torch_batch_test(N=2048, device="cuda" if torch.cuda.is_available() else "cpu")
