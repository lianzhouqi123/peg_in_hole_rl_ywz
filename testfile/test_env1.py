from developsuit.envs.pibot_rl.env1 import Env1
import numpy as np
import matplotlib.pyplot as plt

env_load_path = f"../result/demo_grasp_stock_left/state_pre_put.npz"

show_mode = "show"
# show_mode="no_show"
if_plot = True
# if_plot = False


def text_env1():
    max_total_steps = 10000

    my_env = Env1(show_mode=show_mode, timestep_control=0.01)
    my_env.load_environment_state(env_load_path)

    log_xwrench = np.zeros((max_total_steps, 6))
    log_wrench = np.zeros((max_total_steps, 6))
    i_global_log = 0

    my_env.reset(if_reset_data=True)

    def stay_touch(t_max=10):
        nonlocal i_global_log, my_env
        q = my_env.arm_qpos.copy()
        for ii in range(t_max):
            my_env.ctrl_touch(joints=q, de=0.06, fd=45)
            log_xwrench[i_global_log, :] = my_env.xwrench_eef_left
            log_wrench[i_global_log, :] = my_env.xwrench_eef_left
            i_global_log += 1
            aaa = my_env.xwrench_eef_left_raw

    stay_touch(t_max=100)

    if if_plot:
        idx = slice(0, i_global_log)
        plot_results(log_xwrench[idx], log_wrench[idx])
    pass


def plot_results(xwrench, wrench):
    # 因为输入已经是拼接好的 NumPy 数组，直接画图即可

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 图 1: 世界系力矩/力 (World Wrench)
    for i in range(6):
        axes[0, 0].plot(xwrench[:, i], label=f'Wrench {i}')
    axes[0, 0].set_title("World Wrench")
    axes[0, 0].legend(frameon=False)

    # 图 2: 传感器系力矩/力 (Sensor Wrench)
    for i in range(6):
        axes[0, 1].plot(wrench[:, i], label=f'Wrench {i}')
    axes[0, 1].set_title("Sensor Wrench")
    axes[0, 1].legend(frameon=False)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    text_env1()
