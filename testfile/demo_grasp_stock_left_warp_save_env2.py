import os, sys, math
from pathlib import Path
import time
import warp as wp
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"
LOG_ROOT = PROJECT_ROOT / "log"

from developsuit.envs.pibot_base_env.pibotenv_left_warp import PiBotEnv
from developsuit.utils.transform_utils_torch import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if_plot = False
if_test_time = False

# ==========================================
# 【配置项】
# ==========================================
if_save_env = True
env_save_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_4e4.pt"

# 随机域：[X偏移, Y偏移, Z悬停高度+Z扰动, 最大圆锥倾角(deg)]
pos_rdm_range = torch.tensor([[-0.01, 0.01], [-0.01, 0.01], [0.05, 0.06], [5, 0]], device=device)
config = {
    'vise_base_pos_range': np.array([[-0.02, 0.02], [-0.02, 0.02], [-5 /180 * np.pi, 5 /180 * np.pi]])
}

def generate_state_pool(total_envs=10000, batch_size=2000, timestep_control=0.01):
    """
    分批次生成高动态离线状态池，防止显存溢出
    """
    # 计算需要跑几个批次 (向上取整)
    num_batches = math.ceil(total_envs / batch_size)
    print(f"🚀 准备生成 {total_envs} 个状态库，将分为 {num_batches} 个批次执行，每批 {batch_size} 个环境...")

    # 用于暂存所有批次数据的全局字典
    global_state_pool = {}
    
    # 记录总计保存的环境数量
    envs_collected = 0

    for batch_idx in range(num_batches):
        # 最后一批可能不足一个完整的 batch_size
        current_batch_envs = min(batch_size, total_envs - envs_collected)
        
        print(f"\n{'='*50}")
        print(f"🌟 正在处理第 {batch_idx + 1}/{num_batches} 批次 (环境数: {current_batch_envs})")
        print(f"{'='*50}")

        # ==========================================
        # 1. 初始化环境与重置 (自带虎钳位置随机化)
        # ==========================================
        my_env = PiBotEnv(num_envs=current_batch_envs, show_mode="no_show", timestep_control=timestep_control, config=config)
        
        # 开启虎钳基座随机化 (if_vise_base_rdm=True)
        # 这保证了在这个批次里，current_batch_envs 个虎钳的位置都不一样！
        my_env.reset(if_vise_base_rdm=True)

        target_q = my_env.arm_qpos[:, 0:7].clone()
        target_x = my_env.xpose_left.clone()

        def sub_step_move(target_x_end, max_steps, gripper_val, use_touch_ctrl=False, f_grp=0, if_ik=True):
            nonlocal target_x, target_q
            done_mask = torch.zeros(current_batch_envs, dtype=torch.bool, device=device)
            step_per_ik = 10
            step_move_max = 0.0003

            for ii in range(max_steps):
                if (ii % step_per_ik == 0 and if_ik) or ii == 0:
                    diff = target_x_end[:, 0:3] - target_x[:, 0:3]
                    dist = torch.norm(diff, dim=-1, keepdim=True)
                    step_dist = step_per_ik * step_move_max
                    can_move = (dist > step_dist).float()
                    new_pos = target_x[:, 0:3] + (diff / (dist + 1e-8)) * step_dist
                    target_x[:, 0:3] = can_move * new_pos + (1 - can_move) * target_x_end[:, 0:3]
                    target_x[:, 3:7] = target_x_end[:, 3:7]

                    target_arm_q = my_env.ikine_analytical_left_torch(target_x)
                    new_target_q = torch.cat([target_arm_q, torch.full((current_batch_envs, 1), gripper_val, device=device)], dim=-1)
                    target_q = torch.where(done_mask.unsqueeze(-1), target_q, new_target_q)

                if use_touch_ctrl:
                    my_env.touch_ctrl(joints=target_q, de=0.06, fd=f_grp)
                else:
                    my_env.ctrl(joints=target_q)

                my_env.physics_step()

        # ==========================================
        # 2. 执行物理动作序列 (抓取毛料并提升)
        # ==========================================
        target_end = my_env.grasp_pose + torch.tensor([0., 0., 0.08, 0., 0., 0., 0.], device=device)
        sub_step_move(target_end, 1500, gripper_val=0.0)

        target_end = my_env.grasp_pose.clone()
        sub_step_move(target_end, 800, gripper_val=0.0)

        sub_step_move(target_end, 400, gripper_val=-1.5, use_touch_ctrl=True, f_grp=10, if_ik=False)
        sub_step_move(target_end, 200, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45, if_ik=False)

        target_end = my_env.xpose_left.clone() + torch.tensor([0., 0., 0.08, 0., 0., 0., 0.], device=device)
        sub_step_move(target_end, 800, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

        # 移动到插入点上方
        target_end = my_env.insert_pose + torch.tensor([0., 0., 0.1, 0., 0., 0., 0.], device=device)
        sub_step_move(target_end, 1500, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)
        
        # ==========================================
        # 3. 施加相对虎钳位姿的随机扰动
        # ==========================================
        # my_env.insert_pose 已经是被随机化过的虎钳位置，我们以此为基准添加噪声
        pos_noise = torch.zeros((current_batch_envs, 3), device=device)
        pos_noise[:, 0].uniform_(pos_rdm_range[0, 0], pos_rdm_range[0, 1]) 
        pos_noise[:, 1].uniform_(pos_rdm_range[1, 0], pos_rdm_range[1, 1]) 
        pos_noise[:, 2].uniform_(pos_rdm_range[2, 0], pos_rdm_range[2, 1]) # Z 包含悬停基准高度与扰动

        new_pos = my_env.insert_pose[:, 0:3] + pos_noise

        cone_half_angle = pos_rdm_range[3, 0] * (math.pi / 180.0) 
        tilt_angle = torch.empty(current_batch_envs, device=device).uniform_(0.0, cone_half_angle)
        azimuth = torch.empty(current_batch_envs, device=device).uniform_(0.0, 2 * math.pi)

        qw = torch.cos(tilt_angle / 2.0)
        qx = torch.sin(tilt_angle / 2.0) * torch.cos(azimuth)
        qy = torch.sin(tilt_angle / 2.0) * torch.sin(azimuth)
        qz = torch.zeros_like(qw) 
        q_noise = torch.stack([qw, qx, qy, qz], dim=-1)

        q_base = my_env.insert_pose[:, 3:7]

        nw, nx, ny, nz = q_noise[:, 0], q_noise[:, 1], q_noise[:, 2], q_noise[:, 3]
        bw, bx, by, bz = q_base[:, 0], q_base[:, 1], q_base[:, 2], q_base[:, 3]

        new_w = nw * bw - nx * bx - ny * by - nz * bz
        new_x = nw * bx + nx * bw + ny * bz - nz * by
        new_y = nw * by - nx * bz + ny * bw + nz * bx
        new_z = nw * bz + nx * by - ny * bx + nz * bw

        q_new = torch.stack([new_w, new_x, new_y, new_z], dim=-1)
        q_new = q_new / torch.norm(q_new, dim=-1, keepdim=True)

        # 🌟 修复 Bug：合并为目标位姿，并且不要覆盖它！
        target_end_noisy = torch.cat([new_pos, q_new], dim=-1)
        
        # 移动到带有随机偏差的预备插入点
        sub_step_move(target_end_noisy, 600, gripper_val=-1.5, use_touch_ctrl=True, f_grp=45)

        # ==========================================
        # 4. 提取底层状态并保存到 CPU 内存字典中
        # ==========================================
        if not hasattr(my_env, 'ctrl_torch'): 
            my_env.ctrl_torch = wp.to_torch(my_env.mjw_data.ctrl)
        if not hasattr(my_env, 'qacc_warmstart_torch'): 
            my_env.qacc_warmstart_torch = wp.to_torch(my_env.mjw_data.qacc_warmstart)

        # 🚨 必须使用 .cpu().clone()！
        # 如果把几万个环境的状态全堆在 GPU 显存里，到后面依然会爆显存。转移到 CPU 内存最稳妥。
        batch_state_pool = {
            'qpos': my_env.qpos_torch.cpu().clone(),
            'qvel': my_env.qvel_torch.cpu().clone(),
            'ctrl': my_env.ctrl_torch.cpu().clone(),
            'qacc_warmstart': my_env.qacc_warmstart_torch.cpu().clone(),
            'vise_open_dis': my_env.vise_open_dis.cpu().clone(),
            'vise_base_pos': my_env.vise_base_pos.cpu().clone(),
            'arm_integral': my_env.controller.integral.cpu().clone(),
            'wrench_eef_left': my_env.wrench_eef_left.cpu().clone(),
            'xwrench_eef_left': my_env.xwrench_eef_left.cpu().clone(),
            'zk_omega': my_env.zk_controller.omega.cpu().clone(),
            'zk_T_touch_old': my_env.zk_controller.T_touch_old.cpu().clone(),
            'zk_flag_touch_current': my_env.zk_controller.flag_touch_current.cpu().clone(),
            'zk_T_touch_filtered': my_env.zk_controller.T_touch_filtered.cpu().clone(),
            'zk_ddq_last': my_env.zk_controller.ddq_last.cpu().clone(),
            'target_x': target_x.cpu().clone(),
            'target_q': target_q.cpu().clone()
        }

        # 累加到全局字典中
        for key, tensor_data in batch_state_pool.items():
            if key not in global_state_pool:
                global_state_pool[key] = []
            global_state_pool[key].append(tensor_data)

        envs_collected += current_batch_envs
        
        # ==========================================
        # 5. 清理显存，准备下一个批次
        # ==========================================
        del my_env
        torch.cuda.empty_cache() 

    # =========================================================
    # 6. 将所有批次的数据在 Dim 0 拼接并保存
    # =========================================================
    if if_save_env:
        print(f"\n🔄 正在合并 {num_batches} 个批次的数据...")
        final_state_pool = {}
        for key, tensor_list in global_state_pool.items():
            # 将 List 里的 Tensor 沿第 0 维拼接
            final_state_pool[key] = torch.cat(tensor_list, dim=0)

        env_save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(final_state_pool, env_save_path)
        print(f"✅ 大功告成！总计 {envs_collected} 个环境的高动态全状态池已保存至:\n   {env_save_path}")

if __name__ == "__main__":
    # 比如你的 GPU 一次最多跑 2500 个环境，但你需要 10000 个池子容量
    # 这个脚本会自动跑 4 次 2500，然后把结果无缝拼装成一个 10000 的大池子！
    generate_state_pool(total_envs=40000, batch_size=2000, timestep_control=0.01)