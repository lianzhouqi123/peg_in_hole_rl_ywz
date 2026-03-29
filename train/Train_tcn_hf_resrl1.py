import os
import sys
import time
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULT_ROOT = PROJECT_ROOT / "result"

torch.set_float32_matmul_precision("high")

cuda_stub_paths = [
    "/usr/local/cuda/lib64/stubs",
    "/usr/lib/x86_64-linux-gnu/stubs",
    "/usr/lib/x86_64-linux-gnu",
]
current_lib_path = os.environ.get("LIBRARY_PATH", "")
os.environ["LIBRARY_PATH"] = ":".join(cuda_stub_paths) + ":" + current_lib_path

from developsuit.envs.pibot_rl.env_tcn_hf_resrl1 import EnvTcnHfRes as Env
from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork as BaseActorNetwork
from developsuit.DRL_utils.NN.TCN_nn2_res_sac import SACActorNetwork

# dm-control 测试脚本默认关闭 torch.compile，避免首轮编译拖慢联调。
import torch._dynamo
torch._dynamo.disable()


run_mode = "test"

base_model_path = RESULT_ROOT / "warp_train_tcn" / "1002"
base_load_name = "_best"

residual_model_path = RESULT_ROOT / "warp_train_sac_resrl" / "101"
residual_load_name = "_best"

env_load_path = RESULT_ROOT / "demo_grasp_stock_left_warp" / "state_pre_put_warp_5cm_base_stock_rdm_1e5.pt"

show_mode = "show"
# show_mode = "no_show"

deterministic_residual_test = True
done_stop = False
done_sleep = True
test_episodes = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = {
    "history_len": 5,
    "kin_obs_dim": None,
    "force_obs_dim": None,
    "full_single_obs_dim": None,
    "res_single_obs_dim": None,
    "base_action_dim": None,
    "res_action_dim": None,
    "base_action_range": None,
    "res_action_max": None,
    "hidden_dim": 256,
    "env_load_path": env_load_path,
    "step_max": 120,
    "pibot_file_name": "pibot_left.xml",
    "sensor_alpha": 0.11,
    "ctrl_alpha": 0.12,
    "admittance_dt": 0.01,
    "rl_dt": 0.05,
    "if_vise_open_rdm": False,
    "if_vise_base_rdm": True,
    "vise_base_pos_range": np.array([[-0.01, 0.01], [-0.01, 0.01], [-5 / 180 * np.pi, 5 / 180 * np.pi]]),
    "noise_v_linear": 0.01,
    "noise_v_angular": 0.05,
    "obs_noise_range": 0.003,
    "camera_jitter_pos": 0.0001,
    "obs_ori_noise_range": 0.02,
    "camera_jitter_ori": 0.001,
    "wrench_noise_std": np.array([0.5, 0.5, 0.5, 0.02, 0.02, 0.02]),
    "wrench_drift_range": np.array([1.0, 1.0, 1.0, 0.05, 0.05, 0.05]),
    "max_delay_steps": 1,
}


class FrozenTeacherActor:
    """只保留 teacher actor 的轻量推理包装，避免走完整 PPO 链路。"""

    def __init__(self, actor, device, use_compile=False):
        self.actor = actor
        self.device = device
        self.use_compile = use_compile
        self._forward_impl = self._deterministic_forward

    def load_net(self, save_file, name=None):
        save_dir = Path(save_file)
        actor_path = save_dir / "actor.pth" if name is None else save_dir / f"actor{name}.pth"
        actor_state_dict = torch.load(actor_path, map_location=self.device, weights_only=True)
        actor_state_dict = {k.replace("_orig_mod.", ""): v for k, v in actor_state_dict.items()}
        self.actor.load_state_dict(actor_state_dict)
        self.actor.eval()

        if self.use_compile:
            self._forward_impl = torch.compile(self._deterministic_forward)

    def prep_rollout(self):
        self.actor.eval()

    def _deterministic_forward(self, obs):
        features = self.actor.extractor(obs)
        x = self.actor.net(features)
        mean = torch.tanh(self.actor.mean_layer(x))
        return mean * self.actor.action_scale + self.actor.action_bias

    def get_actions(self, obs, deterministic=True):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        with torch.inference_mode():
            if deterministic:
                raw_actions = self._forward_impl(obs)
            else:
                raw_actions, _, _ = self.actor(obs, deterministic=False)

        actions = torch.empty_like(raw_actions)
        actions.copy_(raw_actions)
        return actions, None, None


class FrozenResidualActor:
    """测试阶段只需要 SAC actor，直接加载并输出残差动作。"""

    def __init__(self, actor, device, use_compile=False):
        self.actor = actor
        self.device = device
        self.use_compile = use_compile
        self._forward_impl = self._deterministic_forward

    def load_net(self, save_file, name=None):
        save_dir = Path(save_file)
        actor_path = save_dir / "actor.pth" if name is None else save_dir / f"actor{name}.pth"
        actor_state_dict = torch.load(actor_path, map_location=self.device, weights_only=True)
        actor_state_dict = {k.replace("_orig_mod.", ""): v for k, v in actor_state_dict.items()}
        self.actor.load_state_dict(actor_state_dict)
        self.actor.eval()

        if self.use_compile:
            self._forward_impl = torch.compile(self._deterministic_forward)

    def prep_rollout(self):
        self.actor.eval()

    def _deterministic_forward(self, obs):
        action, _ = self.actor(obs, deterministic=True)
        return action

    def get_actions(self, obs, deterministic=True):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        with torch.inference_mode():
            if deterministic:
                raw_actions = self._forward_impl(obs)
            else:
                raw_actions, _ = self.actor(obs, deterministic=False)

        actions = torch.empty_like(raw_actions)
        actions.copy_(raw_actions)
        return actions


def main():
    if run_mode != "test":
        raise ValueError("Train_tcn_hf_resrl1.py 当前已对齐为 dm-control 残差测试主文件，仅支持 run_mode='test'。")

    print(f"========== 开始 dm-control 残差测试模式 (设备: {device}) ==========")
    env = Env(show_mode=show_mode, config=config)

    config["kin_obs_dim"] = env.kin_obs_dim
    config["force_obs_dim"] = env.force_obs_dim
    config["full_single_obs_dim"] = env.base_single_obs_dim
    config["res_single_obs_dim"] = env.res_single_obs_dim
    config["base_action_dim"] = env.base_action_dim
    config["base_action_range"] = env.base_action_range
    config["res_action_dim"] = env.res_action_dim
    config["res_action_max"] = env.res_action_max

    base_action_min, base_action_max = env.base_action_range
    base_action_scale = (base_action_max - base_action_min) / 2.0
    base_action_bias = (base_action_max + base_action_min) / 2.0

    print(f"base action scale: {base_action_scale}")
    print(f"base action bias: {base_action_bias}")

    base_actor = BaseActorNetwork(
        kin_dim=config["kin_obs_dim"],
        force_dim=config["force_obs_dim"],
        action_dim=config["base_action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
        action_scale=base_action_scale,
        action_bias=base_action_bias,
    )
    base_policy = FrozenTeacherActor(actor=base_actor, device=device, use_compile=False)

    residual_actor = SACActorNetwork(
        obs_dim=config["res_single_obs_dim"],
        action_dim=config["res_action_dim"],
        history_len=config["history_len"],
        hidden_dim=config["hidden_dim"],
    )
    residual_policy = FrozenResidualActor(actor=residual_actor, device=device, use_compile=False)

    try:
        base_policy.load_net(base_model_path, name=base_load_name)
        base_policy.prep_rollout()
        print(f"✅ 成功加载 teacher base actor: {base_model_path}")
    except Exception as e:
        print(f"❌ 加载 teacher base actor 失败: {e}")
        return

    try:
        residual_policy.load_net(residual_model_path, name=residual_load_name)
        residual_policy.prep_rollout()
        print(f"✅ 成功加载 residual SAC actor: {residual_model_path}")
    except Exception as e:
        print(f"❌ 加载 residual SAC actor 失败: {e}")
        return

    if env_load_path:
        try:
            env.load_environment_state(env_load_path)
            print(f"✅ 成功加载环境状态池: {env_load_path}")
        except Exception as e:
            print(f"❌ 加载环境状态失败: {e}")
            return

    for episode in range(1, test_episodes + 1):
        env.reset(
            if_reset_data=True,
            if_vise_open_rdm=config.get("if_vise_open_rdm"),
            if_vise_base_rdm=config.get("if_vise_base_rdm"),
        )
        flat_full_obs = env.get_observation()
        flat_res_obs = env.get_residual_observation()
        episode_reward = 0.0
        max_steps = env.step_max

        print(f"\n--- 开始残差测试回合 {episode}/{test_episodes} ---")

        for step in range(max_steps):
            full_obs_seq = torch.as_tensor(flat_full_obs, dtype=torch.float32, device=device).reshape(
                1, config["history_len"], config["full_single_obs_dim"]
            )
            res_obs_seq = torch.as_tensor(flat_res_obs, dtype=torch.float32, device=device).reshape(
                1, config["history_len"], config["res_single_obs_dim"]
            )

            base_action_t, _, _ = base_policy.get_actions(full_obs_seq, deterministic=True)
            res_action_t = residual_policy.get_actions(res_obs_seq, deterministic=deterministic_residual_test)

            base_action_np = base_action_t.squeeze(0).cpu().numpy()
            res_action_np = res_action_t.squeeze(0).cpu().numpy()

            try:
                next_flat_res_obs, reward, done, info = env.step(
                    residual_action=res_action_np,
                    base_action=base_action_np,
                )
            except Exception as e:
                print(f"   [警告] 物理引擎步进异常: {e}")
                done = True
                reward = -100.0
                next_flat_res_obs = flat_res_obs
                info = {
                    "is_success": False,
                    "ik_fail": True,
                    "drop_fail": False,
                    "runaway_fail": False,
                    "pos_err": 99.0,
                    "force_norm": 0.0,
                }

            flat_full_obs = info.get("full_obs", flat_full_obs)
            flat_res_obs = next_flat_res_obs
            episode_reward += reward

            base_k = np.asarray(base_action_np[6:12], dtype=np.float32)
            print(
                f"   步数: {step:03d}/{max_steps} | "
                f"res_action: {np.array2string(res_action_np, precision=3)} | "
                f"base_k: {np.array2string(base_k, precision=2)}"
            )

            if done:
                print("-" * 60)
                is_success = bool(info.get("is_success", False))
                final_pos_err = float(info.get("pos_err", 0.0))
                final_force_norm = float(info.get("force_norm", 0.0))

                if is_success:
                    print(f"✅ 回合 {episode} 成功！总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                else:
                    print(f"❌ 回合 {episode} 失败。总步数: {step + 1}, 累加奖励: {episode_reward:.2f}")
                    print(f"   最终状态 -> 位置误差: {final_pos_err:.4f}m, 接触力: {final_force_norm:.2f}N")

                if info.get("ik_fail", False):
                    print("   失败原因: IK 失败")
                if info.get("drop_fail", False):
                    print("   失败原因: 物体掉落 / 抓取力不足")
                if info.get("runaway_fail", False):
                    print("   失败原因: 位置发散")
                if info.get("time_limit", False):
                    print("   结束原因: 达到时间上限")

                if done_sleep:
                    time.sleep(1.0)
                if done_stop:
                    input("按 Enter 键继续下一次测试...")
                break


if __name__ == "__main__":
    main()
