import csv
import os
import time

import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_eval_row(save_dir, row):
    eval_csv_path = os.path.join(save_dir, "eval_success.csv")
    file_exists = os.path.exists(eval_csv_path)
    fieldnames = [
        "episode",
        "avg_success_rate",
        "avg_success_rate_percent",
        "success_rate",
        "successes",
        "total_episodes",
        "ik_fail",
        "drop_fail",
        "runaway_fail",
        "timeout_fail",
        "other_fail",
        "time_sec",
    ]
    with open(eval_csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _get_eval_env_setting(config, name, default=None):
    return config.get(f"eval_{name}", config.get(name, default))


def make_eval_env_from_train_env(train_env, config):
    eval_num_envs = max(
        1,
        int(config.get("eval_num_envs", config.get("eval_episodes", train_env.num_envs))),
    )
    eval_config = dict(config)
    eval_config["num_envs"] = eval_num_envs

    eval_config["joint_target_rand_enabled"] = _get_eval_env_setting(
        config, "joint_target_rand_enabled", False
    )
    eval_config["controller_gain_rand_enabled"] = _get_eval_env_setting(
        config, "controller_gain_rand_enabled", False
    )

    for key in (
        "if_vise_open_rdm",
        "if_vise_base_rdm",
        "step_max",
        "vise_base_pos_range",
        "obs_noise_range",
        "camera_jitter_pos",
        "obs_ori_noise_range",
        "camera_jitter_ori",
        "max_delay_steps",
    ):
        eval_key = f"eval_{key}"
        if eval_key in config:
            eval_config[key] = config[eval_key]

    show_mode = config.get("eval_show_mode", "no_show")
    eval_env = type(train_env)(num_envs=eval_num_envs, show_mode=show_mode, config=eval_config)
    env_load_path = eval_config.get("env_load_path")
    if env_load_path:
        eval_env.load_environment_state(env_load_path)
    return eval_env, eval_config


def evaluate_policy_on_warp_env(eval_env, eval_config, ppo, config, obs_builder):
    total_eval_episodes = int(config.get("eval_episodes", 512))
    deterministic = config.get("eval_deterministic", True)
    if_change_k = config.get("eval_if_change_k", True)
    history_len = config["history_len"]
    single_obs_dim = config["single_obs_dim"]

    eval_num_envs = eval_env.num_envs
    total_batches = int(np.ceil(total_eval_episodes / eval_num_envs))

    total_successes = 0
    total_fail_reasons = {
        "ik_fail": 0,
        "drop_fail": 0,
        "runaway_fail": 0,
        "timeout_fail": 0,
        "other_fail": 0,
    }
    completed_episodes = 0

    ppo.prep_rollout()

    with torch.inference_mode():
        for _ in range(total_batches):
            batch_target = min(eval_num_envs, total_eval_episodes - completed_episodes)
            eval_mask = torch.zeros(eval_num_envs, dtype=torch.bool, device=device)
            eval_mask[:batch_target] = True
            retired_mask = torch.zeros(eval_num_envs, dtype=torch.bool, device=device)

            eval_env.reset(
                if_reset_data=True,
                if_vise_open_rdm=eval_config.get("if_vise_open_rdm", False),
                if_vise_base_rdm=eval_config.get("if_vise_base_rdm", False),
            )
            flat_obs = eval_env.get_observation()
            obs = obs_builder(flat_obs, eval_num_envs, history_len, single_obs_dim)

            while not torch.all(retired_mask[eval_mask]):
                real_action_t, _, _ = ppo.get_actions(obs, deterministic=deterministic)
                flat_next_obs, _, done, info = eval_env.step(
                    real_action_t, if_change_k=if_change_k
                )
                next_obs = obs_builder(flat_next_obs, eval_num_envs, history_len, single_obs_dim)

                done_mask = done.bool()
                new_done_mask = done_mask & eval_mask & (~retired_mask)

                if new_done_mask.any():
                    newly_finished = int(new_done_mask.sum().item())
                    newly_success = int(info["is_success"][new_done_mask].sum().item())
                    ik_fail_count = int(info["ik_fail"][new_done_mask].sum().item())
                    drop_fail_count = int(info["drop_fail"][new_done_mask].sum().item())
                    runaway_fail_count = int(
                        info.get("runaway_fail", torch.zeros_like(done_mask))[
                            new_done_mask
                        ].sum().item()
                    )
                    timeout_fail_count = int(
                        info.get("time_limit", torch.zeros_like(done_mask))[
                            new_done_mask
                        ].sum().item()
                    )
                    other_fail_count = max(
                        newly_finished
                        - newly_success
                        - ik_fail_count
                        - drop_fail_count
                        - runaway_fail_count
                        - timeout_fail_count,
                        0,
                    )

                    total_successes += newly_success
                    total_fail_reasons["ik_fail"] += ik_fail_count
                    total_fail_reasons["drop_fail"] += drop_fail_count
                    total_fail_reasons["runaway_fail"] += runaway_fail_count
                    total_fail_reasons["timeout_fail"] += timeout_fail_count
                    total_fail_reasons["other_fail"] += other_fail_count

                    retired_mask |= new_done_mask
                    eval_env.reset(
                        if_reset_data=True,
                        if_vise_open_rdm=eval_config.get("if_vise_open_rdm", False),
                        if_vise_base_rdm=eval_config.get("if_vise_base_rdm", False),
                        env_mask=new_done_mask,
                    )
                    flat_next_obs = eval_env.get_observation()
                    next_obs = obs_builder(
                        flat_next_obs, eval_num_envs, history_len, single_obs_dim
                    )

                obs = next_obs

            completed_episodes += batch_target

    success_rate = total_successes / max(total_eval_episodes, 1)
    return success_rate, total_successes, total_fail_reasons


def run_eval_and_log(eval_env, eval_config, ppo, config, save_dir, episode, max_episodes, obs_builder):
    eval_episodes = int(config.get("eval_episodes", 512))
    eval_min_success_rate = float(config.get("eval_min_success_rate", 0.0))
    eval_start = time.time()
    eval_success_rate, eval_successes, eval_fail_reasons = evaluate_policy_on_warp_env(
        eval_env=eval_env,
        eval_config=eval_config,
        ppo=ppo,
        config=config,
        obs_builder=obs_builder,
    )
    eval_cost = time.time() - eval_start
    print(
        f"🧪 [Warp评估] Epi {episode}/{max_episodes} | "
        f"SR: {eval_success_rate*100:.2f}% ({eval_successes}/{eval_episodes}) | "
        f"IK {eval_fail_reasons['ik_fail']} | 掉落 {eval_fail_reasons['drop_fail']} | "
        f"逃逸 {eval_fail_reasons['runaway_fail']} | 超时 {eval_fail_reasons['timeout_fail']} | "
        f"其他 {eval_fail_reasons['other_fail']} | Time: {eval_cost:.2f}s"
    )
    write_eval_row(
        save_dir,
        {
            "episode": episode,
            "avg_success_rate": eval_success_rate,
            "avg_success_rate_percent": eval_success_rate * 100.0,
            "success_rate": eval_success_rate,
            "successes": eval_successes,
            "total_episodes": eval_episodes,
            "ik_fail": eval_fail_reasons["ik_fail"],
            "drop_fail": eval_fail_reasons["drop_fail"],
            "runaway_fail": eval_fail_reasons["runaway_fail"],
            "timeout_fail": eval_fail_reasons["timeout_fail"],
            "other_fail": eval_fail_reasons["other_fail"],
            "time_sec": eval_cost,
        },
    )
    return eval_success_rate, eval_min_success_rate
