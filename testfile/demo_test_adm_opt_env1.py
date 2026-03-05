# 请根据你的实际路径调整 import
from developsuit.envs.pibot_rl.env1 import Env1, AdmittanceOptimizer
import numpy as np
import matplotlib.pyplot as plt

env_load_path = f"../result/demo_grasp_stock_left/state_pre_put.npz"

show_mode = "show"
show_mode="no_show"
if_plot = True


def text_env1_admittance_online_learning():
    max_total_steps = 10000

    # 1. 初始化环境并加载状态
    my_env = Env1(show_mode=show_mode, timestep_control=0.01)
    my_env.load_environment_state(env_load_path)
    my_env.reset(if_reset_data=True)

    # ==========================================
    # 【工程 Hack】: 静态重力与零偏补偿 (Gravity Bias)
    # 因为我们在半空中加载状态，先在不给速度的情况下空跑 10 步，
    # 求出夹爪和物块的重力偏置，后面减掉它就能得到纯接触力！
    # ==========================================
    wrench_bias = np.zeros(6)
    dxd_hold = np.zeros(6)  # 期望速度为 0，保持静止
    f_ext_zero = np.zeros(6)  # 预热时不引入导纳反馈，纯位置保持

    for _ in range(10):
        # 必须调用 step 走完整的控制流，确保持续下发位置指令和夹爪夹紧力
        my_env.step(dxd_hold, f_ext_zero)
        wrench_bias += my_env.xwrench_eef_left.copy()

    wrench_bias /= 10.0
    print(f"[*] 静态力偏置已提取: {np.round(wrench_bias[:3], 2)} N")

    # 2. 初始化在线优化器
    buffer_size = 10

    # 提取初始（基础）的导纳参数，作为优化的 Base
    M_inv = my_env.eef_dn_controller.Md_inv.copy()
    K_base = my_env.eef_dn_controller.Kd.copy()
    D_base = my_env.eef_dn_controller.Dd.copy()

    opt_dim_switch = 6  # 自由切换 6, 12, 18

    # 初始化在线优化器
    optimizer = AdmittanceOptimizer(dt=my_env.timestep_control,
                                    buffer_size=buffer_size,
                                    weight_w=0.4,
                                    opt_dim=opt_dim_switch,  # <--- 传给优化器
                                    bounds_kd=(0.1, 5.0),
                                    bounds_m=(0.8, 1.2))


    # 日志记录矩阵
    log_raw_xwrench = np.zeros((max_total_steps, 6))   # 新增：记录原始 6D 力/力矩
    log_clean_xwrench = np.zeros((max_total_steps, 6)) # 记录补偿并反转后的纯净 6D 力/力矩
    log_K_scale = np.zeros((max_total_steps, 3))       # 仅记录平移 XYZ 的刚度缩放
    log_D_scale = np.zeros((max_total_steps, 3))       # 仅记录平移 XYZ 的阻尼缩放
    i_global_log = 0

    def admittance_touch(t_max=500, opt_dim=6):
        """
        :param t_max: 最大运行步数
        :param opt_dim: 控制优化维度的开关 (6, 12, 或 18)
        """
        nonlocal i_global_log, my_env
        # 注意：不再使用单个 current_scale，而是分开三个完整的 6D 数组

        # 初始化当前参数的缩放比例（初始全为 1.0）
        current_scale_M = np.ones(6)
        current_scale_K = np.ones(6)
        current_scale_D = np.ones(6)

        for ii in range(t_max):
            # A. 获取纯净的外部接触力并反转符号 (重要：让桌面顶机器人的力为正)
            f_ext_clean = - (my_env.xwrench_eef_left - wrench_bias)

            contact_force_norm = np.linalg.norm(f_ext_clean[0:3])

            # 动态调整主策略 (外环比例力控)
            target_force = 10.0  # 期望维持的恒定接触力

            if contact_force_norm < 0.2:
                # 自由空间：还没碰到，正常速度下探
                dxd_cmd = np.array([0.0, 0.0, -0.02, 0.0, 0.0, 0.0])
            else:
                # 接触空间：利用力误差闭环调节参考点速度
                force_error = target_force - contact_force_norm

                # Kp_force (0.002) 是力控比例。
                # 力不够(error为正)->继续下压(vz为负)；力太大(error为负)->微微抬起(vz为正)
                v_z = -0.002 * force_error

                # 限制参考点的最大调整速度，防止剧烈震荡
                v_z = np.clip(v_z, -0.01, 0.01)

                dxd_cmd = np.array([0.0, 0.0, v_z, 0.0, 0.0, 0.0])

            # B. 执行环境 Step
            my_env.step(dxd_cmd, f_ext_clean)

            # C. 计算当前控制误差 e 和 e_dot
            e = my_env.eef_dn_controller.x_c - my_env.xd
            e_dot = my_env.eef_dn_controller.x_c_dot - my_env.dxd

            # D. 只在受力阶段更新 Buffer
            if contact_force_norm > 1.0:
                optimizer.update_force_buffer(f_ext_clean, e, e_dot)
            else:
                optimizer.current_idx = 0
                optimizer.is_buffer_full = False

            # ==========================================
            # E. 触发在线残差优化 (已修复缩进错误，移出了 else 块)
            # ==========================================
            if (contact_force_norm > 1.0) and optimizer.is_buffer_full and (ii % buffer_size == 0):

                # 无论内部是几维优化，优化器都会统一返回三个完整的 6D 缩放向量
                new_scale_M, new_scale_K, new_scale_D = optimizer.optimize_parameters(
                    M_inv, K_base, D_base, epochs=5, lr=0.1
                )

                # 使用 EMA 滤波平滑过渡
                current_scale_M = 0.8 * current_scale_M + 0.2 * new_scale_M
                current_scale_K = 0.8 * current_scale_K + 0.2 * new_scale_K
                current_scale_D = 0.8 * current_scale_D + 0.2 * new_scale_D

                # 【核心】：根据 opt_dim 开关，决定应用哪些参数
                # 无论是 6, 12 还是 18，K 和 D 都要被覆盖回去 (优化器底层已处理好没被优化的维度保持为 1.0)
                my_env.eef_dn_controller.Kd = np.diag(np.diag(K_base) * current_scale_K)
                my_env.eef_dn_controller.Dd = np.diag(np.diag(D_base) * current_scale_D)

                # 如果开启了 18 维全空间优化，则同时把质量矩阵的缩放也覆盖回去
                if opt_dim == 18:
                    my_env.eef_dn_controller.Md_inv = np.diag(np.diag(M_inv) * current_scale_M)

                if ii % (buffer_size * 5) == 0:
                    print(
                        f"[Step {ii:03d}] Force Z: {np.round(f_ext_clean[2], 2)}N | K_z: {np.round(current_scale_K[2], 2)}")

            # F. 数据记录 (已修复变量名，记录平移 XYZ 方向的缩放)
            log_raw_xwrench[i_global_log, :] = my_env.xwrench_eef_left.copy()
            log_clean_xwrench[i_global_log, :] = f_ext_clean.copy()
            log_K_scale[i_global_log, :] = current_scale_K[0:3]
            log_D_scale[i_global_log, :] = current_scale_D[0:3]
            i_global_log += 1

    print("[*] 开始执行导纳自适应下压测试...")
    admittance_touch(t_max=10000)  # 运行 2000 步 (约 20 秒)

    if if_plot:
        idx = slice(0, i_global_log)
        plot_results(log_raw_xwrench[idx], log_clean_xwrench[idx], log_K_scale[idx], log_D_scale[idx])


def plot_results(raw_xwrench, clean_xwrench, k_scale, d_scale):
    """采用 3x2 网格，详细对比原始读数与纯净力，以及阻抗参数变化"""
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))

    # ---------------- 第一行：力 (Forces) ----------------
    # 1. 原始世界系力 (Raw Force)
    axes[0, 0].plot(raw_xwrench[:, 0], label='Raw Force X', color='r', alpha=0.8)
    axes[0, 0].plot(raw_xwrench[:, 1], label='Raw Force Y', color='g', alpha=0.8)
    axes[0, 0].plot(raw_xwrench[:, 2], label='Raw Force Z', color='b', alpha=0.8)
    axes[0, 0].set_title("Raw Contact Force (N) - With Gravity Bias")
    axes[0, 0].set_ylabel("Force (N)")
    axes[0, 0].grid(True, linestyle='--', alpha=0.6)
    axes[0, 0].legend(loc='upper right')

    # 2. 纯净世界系力 (Clean Force)
    axes[0, 1].plot(clean_xwrench[:, 0], label='Clean Force X', color='r', alpha=0.8)
    axes[0, 1].plot(clean_xwrench[:, 1], label='Clean Force Y', color='g', alpha=0.8)
    axes[0, 1].plot(clean_xwrench[:, 2], label='Clean Force Z', color='b', alpha=0.8)
    axes[0, 1].set_title("Clean Contact Force (N) - Gravity Compensated")
    axes[0, 1].set_ylabel("Force (N)")
    axes[0, 1].grid(True, linestyle='--', alpha=0.6)
    axes[0, 1].legend(loc='upper right')

    # ---------------- 第二行：力矩 (Torques) ----------------
    # 3. 原始世界系力矩 (Raw Torque)
    axes[1, 0].plot(raw_xwrench[:, 3], label='Raw Torque X', color='r', linestyle='--', alpha=0.8)
    axes[1, 0].plot(raw_xwrench[:, 4], label='Raw Torque Y', color='g', linestyle='--', alpha=0.8)
    axes[1, 0].plot(raw_xwrench[:, 5], label='Raw Torque Z', color='b', linestyle='--', alpha=0.8)
    axes[1, 0].set_title("Raw Contact Torque (Nm)")
    axes[1, 0].set_ylabel("Torque (Nm)")
    axes[1, 0].grid(True, linestyle='--', alpha=0.6)
    axes[1, 0].legend(loc='upper right')

    # 4. 纯净世界系力矩 (Clean Torque)
    axes[1, 1].plot(clean_xwrench[:, 3], label='Clean Torque X', color='r', linestyle='--', alpha=0.8)
    axes[1, 1].plot(clean_xwrench[:, 4], label='Clean Torque Y', color='g', linestyle='--', alpha=0.8)
    axes[1, 1].plot(clean_xwrench[:, 5], label='Clean Torque Z', color='b', linestyle='--', alpha=0.8)
    axes[1, 1].set_title("Clean Contact Torque (Nm)")
    axes[1, 1].set_ylabel("Torque (Nm)")
    axes[1, 1].grid(True, linestyle='--', alpha=0.6)
    axes[1, 1].legend(loc='upper right')

    # ---------------- 第三行：导纳参数变化 (Scales) ----------------
    # 5. 刚度缩放系数 (Stiffness Scale)
    axes[2, 0].plot(k_scale[:, 0], label='Scale K_x', color='r', linewidth=2)
    axes[2, 0].plot(k_scale[:, 1], label='Scale K_y', color='g', linewidth=2)
    axes[2, 0].plot(k_scale[:, 2], label='Scale K_z', color='b', linewidth=2)
    axes[2, 0].set_title("Online Optimization: Stiffness (K) Scale Multiplier")
    axes[2, 0].set_xlabel("Time Steps")
    axes[2, 0].set_ylabel("Scale Ratio")
    axes[2, 0].grid(True, linestyle='--', alpha=0.6)
    axes[2, 0].legend(loc='upper right')

    # 6. 阻尼缩放系数 (Damping Scale)
    axes[2, 1].plot(d_scale[:, 0], label='Scale D_x', color='r', linewidth=2)
    axes[2, 1].plot(d_scale[:, 1], label='Scale D_y', color='g', linewidth=2)
    axes[2, 1].plot(d_scale[:, 2], label='Scale D_z', color='b', linewidth=2)
    axes[2, 1].set_title("Online Optimization: Damping (D) Scale Multiplier")
    axes[2, 1].set_xlabel("Time Steps")
    axes[2, 1].set_ylabel("Scale Ratio")
    axes[2, 1].grid(True, linestyle='--', alpha=0.6)
    axes[2, 1].legend(loc='upper right')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    text_env1_admittance_online_learning()