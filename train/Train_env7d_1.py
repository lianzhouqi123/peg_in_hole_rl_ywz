import csv
import time
from developsuit.DRL_utils.PPO.Policy import *
from developsuit.DRL_utils.NN.nn2 import *
from developsuit.DRL_utils.Buffer.buffer1 import Buffer
from developsuit.DRL_utils.runner.runner_eval import Runner_eval as Runner_use
from developsuit.DRL_utils.runner.runner_eval import run
from developsuit.envs.arm7d.env1 import Env
from developsuit.utils.log_train import *
from testfile.plot_reward_arm import plot_reward_arm
from testfile.plot_value_loss import plot_value_loss
from testfile.plot_eval_return import plot_eval_return
from testfile.plot_eval_success_rate import plot_eval_success_rate
from developsuit.DRL_utils.utils.MeadStd import *

# 不同pre_train
# 注意修改runner中的env
run_mode = "train"
run_mode = "test"

load_file_test = "../result/1/1/"
epi_load = None
# epi_load = 20000

load_file_train = "../result/1/1/"
load_file_train = None

save_file = "../result/1/1/"

show_mode = "show"
# show_mode = "no_show"

success_ratio_test = False
# success_ratio_test = True

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = True
done_sleep = True
cnt_done = True

env_reset_state = "random"
# env_reset_state = "edge"

if success_ratio_test:
    done_stop = True
    done_sleep = True
    cnt_done = True
    show_mode = "no_show"

log_file_all = "../log/1/"
###########################################################
actor_lr = 1e-4
critic_lr = 3e-4
min_lr = 0
reward_stop_n = 1e7
gamma = 0.98
gae_lambda = 0.95
device = torch.device("cuda")

ppo_epoch = 140
mini_batch_size = 40
threading = 10
episodes = 50
episode_length = 500
eval_epi = 10
eval_times = 10
pre_train_epoch = 20
explore_rate_pre = 0.7
save_epi_list = [20, 40]
# save_epi_list = []

env = Env(show_mode=show_mode)

param_train = {"threading": threading, "episodes": episodes, "episode_length": episode_length,
               "actor_lr": actor_lr, "critic_lr": critic_lr, "min_lr": min_lr, "mini_batch_size": mini_batch_size,
               "gamma": gamma, "gae_lambda": gae_lambda, "ppo_epoch": ppo_epoch, "explore_rate_pre": explore_rate_pre,
               "pre_train_epoch": pre_train_epoch, "save_epi_list": save_epi_list,
               }

other_func = [run]

obs_dim = env.obs_dim_robot
act_dim = env.action_dim_robot
critic_obs_dim = env.obs_critic_dim
max_act = env.action_max

env_create_info_size = env.env_create_info_size

actor = Actor(obs_dim, act_dim, max_act, device)
critic = Critic(critic_obs_dim, device)
policy = PPO(actor, critic, actor_lr, critic_lr, ppo_epoch, mini_batch_size, device)

if run_mode == "train":
    policy_create = (obs_dim, act_dim, max_act, critic_obs_dim,
                     actor_lr, critic_lr, ppo_epoch, mini_batch_size)
    buffer = Buffer()

    runner = Runner_use(buffer, policy,  threading, reward_stop_n, gamma, gae_lambda, min_lr,
                        device, explore_rate_pre, episodes, episode_length, policy_create, pre_train_epoch,
                        eval_epi, eval_times, save_epi_list, save_file)

    text_func = log_func(env, runner, other_func)

    if load_file_train is not None:
        policy.load_net(load_file_train)

    if not os.path.exists(save_file):
        os.mkdir(save_file)

    reward_list, value_loss_list, policy_loss_list, eval_terminate_all, eval_return_all, train_info = runner.run()

    eval_return_all = np.array(eval_return_all)
    eval_return_all = [np.mean(eval_return_all[eval_times * ii: eval_times * (ii + 1)])
                       for ii in range(eval_return_all.size // eval_times)]
    eval_terminate_all = np.array(eval_terminate_all)
    eval_terminate_all = [np.mean(eval_terminate_all[eval_times * ii: eval_times * (ii + 1)])
                       for ii in range(eval_terminate_all.size // eval_times)]

    ###########################################################
    # 存模型

    policy.save_net(save_file)
    with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(reward_list)
    with open('{}/value_loss.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(value_loss_list)
    with open('{}/eval_terminate.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(eval_terminate_all)
    with open('{}/eval_return.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(eval_return_all)
    ##########################################################
    # 画图
    fig_all = []
    fig_name_all = []

    fig = plot_reward_arm(save_file, if_save=False, show_mode="no_show")
    fig_name = "rewards"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_value_loss(save_file, if_save=False, show_mode="no_show")
    fig_name = "value_loss"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_eval_return(save_file, if_save=False, show_mode="no_show", eval_epi=eval_epi)
    fig_name = "eval_return"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_eval_success_rate(save_file, if_save=False, show_mode="no_show", eval_epi=eval_epi)
    fig_name = "eval_success_rate"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    ##########################################################
    # 生成日志

    demo_file_path = __file__
    train_env_file_path = inspect.getfile(Env)
    network_file_path = inspect.getfile(Actor)
    policy_file_path = inspect.getfile(PPO)
    Buffer_file_path = inspect.getfile(Buffer)
    runner_file_path = inspect.getfile(Runner_use)
    save_file_path = save_file
    load_file_path = load_file_train

    file_info = {"demo_file_path": demo_file_path, "train_env_file_path": train_env_file_path,
                 "network_file_path": network_file_path, "policy_file_path": policy_file_path,
                 "Buffer_file_path": Buffer_file_path, "runner_file_path": runner_file_path,
                 "save_file_path": save_file_path, "load_file_path": load_file_path, }

    log_train(file_info, train_info, param_train, text_func,
              log_file_all, fig_all, fig_name_all)

#########################################################################################
elif run_mode == "test":
    if epi_load is not None:
        policy.load_net(load_file_test, name="_" + str(epi_load))
    else:
        policy.load_net(load_file_test)
    policy.prep_rollout()
    env.reset()
    xpos_start = env.arm_xpos.copy()

    reward_pl = [0] * episodes  # 记录每回合奖励总和
    dis_min_r_all = [0] * episodes
    success = 0
    for episode in range(episodes):
        if env_reset_state == "edge":
            env.reset("edge")
        else:
            env.reset()
        reward_total = 0
        contact = False
        for step in range(episode_length):
            # 取robot观测
            obs = env.get_obs()
            obs = np.expand_dims(np.expand_dims(obs, axis=0), axis=0)

            # 计算robot动作
            with torch.no_grad():
                actions, _, _ = policy.get_actions(obs, deterministic=deterministic_test)
                actions = actions.detach().cpu().numpy()

            # step
            reward, done, terminate, contact = env.step(actions, test=True)
            reward_total += reward.mean()
            if step == episode_length - 1:
                done = True
            if cnt_done and done_stop and contact:
                print("Cnt =_=!")
                if done_sleep:
                    time.sleep(0.1)
                break
            if done:
                if contact:
                    print("Cnt =_=!")
                else:
                    if terminate:
                        print("Success ^_^")
                        success += 1
                    else:
                        print("Not arrived =_=!")

                if done_stop:
                    if done_sleep:
                        time.sleep(0.1)
                    break

        reward_pl[episode] = reward_total
        print("Episode {}，成功率：{:.2f}%，奖励：{}, cnt_robot: {}".format(
            episode, success / (episode + 1) * 100, reward_total, contact))
    print("成功率为：{:.2f}%".format(success / episodes * 100))
