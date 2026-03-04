# 请根据你的实际路径调整 import
from developsuit.envs.pibot_rl.env1 import Env1, AdmittanceOptimizer
import numpy as np
import matplotlib.pyplot as plt

env_load_path = f"../result/demo_grasp_stock_left/state_pre_put.npz"

show_mode = "show"
# show_mode="no_show"
if_plot = True


def test_env1_admittance_online_learning():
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
    optimizer = AdmittanceOptimizer(dt=my_env.timestep_control,
                                    buffer_size=buffer_size,
                                    weight_w=0.4,
                                    bounds=(0.1, 5.0))

    # 提取初始（基础）的导纳参数，作为优化的 Base
    M_inv = my_env.eef_dn_controller.Md_inv.copy()
    K_base = my_env.eef_dn_controller.Kd.copy()
    D_base = my_env.eef_dn_controller.Dd.copy()

    # 记录当前的参数缩放比例（初始全为 1.0）
    current_scale = np.ones(6)

    # 日志记录矩阵
    log_raw_xwrench = np.zeros((max_total_steps, 6))   # 新增：记录原始 6D 力/力矩
    log_clean_xwrench = np.zeros((max_total_steps, 6)) # 记录补偿并反转后的纯净 6D 力/力矩
    log_K_scale = np.zeros((max_total_steps, 3))       # 仅记录平移 XYZ 的刚度缩放
    log_D_scale = np.zeros((max_total_steps, 3))       # 仅记录平移 XYZ 的阻尼缩放
    i_global_log = 0

    def admittance_touch(t_max=500):
        nonlocal i_global_log, my_env, current_scale

        for ii in range(t_max):
            # A. 获取纯净的外部接触力并反转符号 (重要：让桌面顶机器人的力为正)
            f_ext_clean = - (my_env.xwrench_eef_left - wrench_bias)

            contact_force_norm = np.linalg.norm(f_ext_clean[0:3])

            # 动态调整主策略 (模拟 RL 策略的行为)
            if contact_force_norm < 2.0:
                # 自由空间：正常速度下探
                dxd_cmd = np.array([0.0, 0.0, -0.02, 0.0, 0.0, 0.0])
            elif contact_force_norm < 15.0:
                # 发生接触，但处于安全范围内：极慢速压入，给优化器发力空间
                dxd_cmd = np.array([0.0, 0.0, -0.001, 0.0, 0.0, 0.0])
            else:
                # 受力过大：停止施压，纯靠导纳柔顺吸能
                dxd_cmd = np.zeros(6)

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

            # E. 触发在线残差优化
            if (contact_force_norm > 1.0) and optimizer.is_buffer_full and (ii % buffer_size == 0):
                # 因为基础 K 变大了，学习率也适当微调
                new_scale = optimizer.optimize_parameters(M_inv, K_base, D_base, epochs=5, lr=0.005)

                current_scale = 0.8 * current_scale + 0.2 * new_scale

                scale_K = current_scale[0:3]
                scale_D = current_scale[3:6]

                new_Kd = K_base.copy()
                new_Dd = D_base.copy()
                np.fill_diagonal(new_Kd[:3, :3], np.diag(K_base)[:3] * scale_K)
                np.fill_diagonal(new_Dd[:3, :3], np.diag(D_base)[:3] * scale_D)

                my_env.eef_dn_controller.Kd = new_Kd
                my_env.eef_dn_controller.Dd = new_Dd

                if ii % (buffer_size * 5) == 0:
                    print(
                        f"[Step {ii:03d}] Force Z: {np.round(f_ext_clean[2], 2)}N | K_scale: {np.round(scale_K, 2)} | D_scale: {np.round(scale_D, 2)}")

            # F. 数据记录 (分别记录原始读数和纯净外力)
            log_raw_xwrench[i_global_log, :] = my_env.xwrench_eef_left.copy()
            log_clean_xwrench[i_global_log, :] = f_ext_clean.copy()
            log_K_scale[i_global_log, :] = current_scale[0:3]
            log_D_scale[i_global_log, :] = current_scale[3:6]
            i_global_log += 1

    print("[*] 开始执行导纳自适应下压测试...")
    admittance_touch(t_max=2000)  # 运行 2000 步 (约 20 秒)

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
    test_env1_admittance_online_learning()