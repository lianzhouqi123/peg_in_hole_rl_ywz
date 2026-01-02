from developsuit.utils.transform_utils import *
from developsuit.utils.dis_polygon import *
from developsuit.envs.arm7d.single_arm7d_obsavoid import SingleArm7dObsAvoid


class Env(SingleArm7dObsAvoid):
    def __init__(self, show_mode="no_show"):
        super().__init__(show_mode=show_mode, obstacle_have=True, obstacle_size_mode="random",
                         obstacle_pos_mode="random", fix_obs_arena_name=None)
        self.easy_state_count = None
        self.difficult_state_count = None
        self.target_end = None
        self.dis_t_old = None

        self.obs_dim_robot = 20
        self.action_dim_robot = 7
        self.obs_critic_dim = self.obs_dim_robot
        self.arm_vel_max_step = np.array([0.01] * self.arm.num_joints)
        self.action_max = self.arm_vel_max_step
        self.env_create_info_size = 3 + 3

        self.max_obs_dis = 1.5  # 相对于基座
        # self.target_range = np.array([[0.5, 0.65], [-0.2, 0.2], [0.3, 0.6]])
        # self.goal_space = np.array([[0.5, 0.65], [-0.2, 0.2], [0.3, 0.6]])
        #
        # self.rdm_pos_range = np.array([[0.2, 0.45],
        #                                [-0.4, 0.4],
        #                                [0.1, 0.9], ])
        self.target_range = np.array([[0.3, 0.55], [-0.3, 0.3], [0.1, 0.2]])
        self.goal_space = np.array([[0.3, 0.55], [-0.3, 0.3], [0.1, 0.2]])

        self.rdm_pos_range = np.array([[0.25, 0.65],
                                       [-0.4, 0.4],
                                       [0.30, 0.5], ])
        self.rdm_size_range = np.array([[0.03, 0.03], ])
        self.obstacle_arena.set_property(rdm_pos_range=self.rdm_pos_range, rdm_size_range=self.rdm_size_range)
        self.add_space(self.goal_space, color=np.array([0.0, 0.0, 0.5]), alpha=0.1)
        self.add_space(self.rdm_pos_range, color=np.array([0.0, 0.5, 0.0]), alpha=0.1)

    def reset(self, env_info=None):
        x_min = self.target_range[0, 0]
        y_min = self.target_range[1, 0]
        z_min = self.target_range[2, 0]
        x_range = self.target_range[0, 1] - x_min
        y_range = self.target_range[1, 1] - y_min
        z_range = self.target_range[2, 1] - z_min
        if env_info is None:
            super().init_env()

            good_target = False
            for ii in range(50):
                self.target_end = (np.array([x_range, y_range, z_range]) * np.random.rand(3)
                                   + np.array([x_min, y_min, z_min]))
                for jj in range(10):
                    dis_obs = (np.linalg.norm(self.target_end - self.obstacle_pos, axis=1) - 0.1
                               - self.obstacle_size[:, 0])
                    if np.min(dis_obs) < 0:
                        index = np.argmin(dis_obs)
                        self.target_end = ((self.target_end - self.obstacle_pos[index, :])
                                           / np.linalg.norm(self.target_end - self.obstacle_pos[index, :])
                                           * (0.1 + self.obstacle_size[index, 0] + 1e-4)
                                           + self.obstacle_pos[index, :]
                                           )
                    elif ((self.target_range[:, 0] < self.target_end).all()
                          and (self.target_end < self.target_range[:, 1]).all()):
                        good_target = True
                        break
                    else:
                        good_target = False
                        break
                if good_target:
                    break
        elif type(env_info) == str:
            if env_info == "edge":
                super().init_env()
                self.target_end = (np.array([x_range, y_range, z_range]) * np.random.rand(3)
                                   + np.array([x_min, y_min, z_min]))
                Aback = y_range * z_range
                Aleft = x_range * z_range
                Aright = x_range * z_range
                Abottom = x_range * y_range
                Aall = Aback + Aleft + Aright + Abottom
                face_probs = [Aback / Aall, Aleft / Aall, Aright / Aall, Abottom / Aall]
                face = np.random.choice([0, 1, 2, 3], p=face_probs)
                if face == 0:
                    # back
                    self.target_end[0] = self.target_range[0, 1]
                elif face == 1:
                    # left
                    self.target_end[1] = self.target_range[1, 1]
                elif face == 2:
                    # right
                    self.target_end[1] = self.target_range[1, 0]
                elif face == 3:
                    # bottom
                    self.target_end[2] = self.target_range[2, 0]
        else:
            env_info = env_info.reshape([-1])
            obs_pos_norm = env_info[3:6].reshape([-1, 3])
            obs_pos = obs_pos_norm * (self.rdm_pos_range[:, 1] - self.rdm_pos_range[:, 0]) / 2 \
                      + (self.rdm_pos_range[:, 1] + self.rdm_pos_range[:, 0]) / 2
            # obs_size_norm = (2 * np.random.rand(1) - 1).reshape([-1, 1])
            # obs_size = obs_size_norm * (self.rdm_size_range[:, 1] - self.rdm_size_range[:, 0]) / 2 \
            #            + (self.rdm_size_range[:, 1] + self.rdm_size_range[:, 0]) / 2
            super().init_env(obs_pos, self.rdm_size_range[0, 0].reshape([-1, 1]))
            target_end_norm = env_info[0:3]
            self.target_end = target_end_norm * (self.goal_space[:, 1] - self.goal_space[:, 0]) / 2 \
                              + (self.goal_space[:, 1] + self.goal_space[:, 0]) / 2

        self.physics.bind(self.mocap_t).mocap_pos[:] = (
            np.array([self.target_end[0], self.target_end[1], self.target_end[2]]))

        target_ref_end = self.target_end - self.arm_xpos
        self.dis_t_old = np.linalg.norm(target_ref_end, axis=1)

    def step(self, action, test=False):
        action = action.reshape([1, -1])
        self.robots_ctrl(joint_steps=action)
        self.physics_step()

        reward, flag_arrive, cnt = self.get_reward(test)
        done = flag_arrive
        terminate = flag_arrive

        return reward, done, terminate, cnt

    def env_info(self):
        if not self.in_goal_space(self.arm_xpos[0]):
            return None

        arm_xpos_norm = ((self.arm_xpos[0] - (self.goal_space[:, 0] + self.goal_space[:, 1]) / 2) /
                         (self.goal_space[:, 1] - (self.goal_space[:, 0] + self.goal_space[:, 1]) / 2)).reshape([-1])
        obstacle_pos_norm = ((self.obstacle_pos[0] - (self.rdm_pos_range[:, 0] + self.rdm_pos_range[:, 1]) / 2) /
                             (self.rdm_pos_range[:, 1] - (
                                     self.rdm_pos_range[:, 0] + self.rdm_pos_range[:, 1]) / 2)).reshape([-1])
        # obstacle_size_norm = ((self.obstacle_size[0] - (self.rdm_size_range[:, 0] + self.rdm_size_range[:, 1]) / 2) /
        #                       (self.rdm_size_range[:, 1] - (
        #                               self.rdm_size_range[:, 0] + self.rdm_size_range[:, 1]) / 2)).reshape([-1])
        # data = np.hstack((arm_xpos_norm, obstacle_pos_norm, obstacle_size_norm))
        data = np.hstack((arm_xpos_norm, obstacle_pos_norm))

        return data

    def goal_norm(self, goal):
        goal = goal.reshape([-1, 3])
        if goal.shape[0] == 0:
            return goal

        goal_norm_x = ((goal[:, 0] * 2 - (self.goal_space[0, 0] + self.goal_space[0, 1])) /
                       (self.goal_space[0, 1] - self.goal_space[0, 0])).reshape([-1, 1])
        goal_norm_y = ((goal[:, 1] * 2 - (self.goal_space[1, 0] + self.goal_space[1, 1])) /
                       (self.goal_space[1, 1] - self.goal_space[1, 0])).reshape([-1, 1])
        goal_norm_z = ((goal[:, 2] * 2 - (self.goal_space[2, 0] + self.goal_space[2, 1])) /
                       (self.goal_space[2, 1] - self.goal_space[2, 0])).reshape([-1, 1])

        goal_norm = np.hstack((goal_norm_x, goal_norm_y, goal_norm_z))

        return goal_norm

    def goal_from_norm(self, goal_norm):
        goal_norm = goal_norm.reshape([-1, 3])
        if goal_norm.shape[0] == 0:
            return goal_norm

        goal_x = (goal_norm[:, 0] * (self.goal_space[0, 1] - self.goal_space[0, 0]) + (
                    self.goal_space[0, 0] + self.goal_space[0, 1])).reshape([-1, 1]) / 2
        goal_y = (goal_norm[:, 1] * (self.goal_space[1, 1] - self.goal_space[1, 0]) + (
                    self.goal_space[1, 0] + self.goal_space[1, 1])).reshape([-1, 1]) / 2
        goal_z = (goal_norm[:, 2] * (self.goal_space[2, 1] - self.goal_space[2, 0]) + (
                    self.goal_space[2, 0] + self.goal_space[2, 1])).reshape([-1, 1]) / 2

        goal = np.hstack((goal_x, goal_y, goal_z))

        return goal

    def obsinfo_norm(self, obsinfo):
        # [[pos, size]...]
        obsinfo = obsinfo.reshape([-1, 3])
        if obsinfo.shape[0] == 0:
            return obsinfo

        obspos_norm_x = ((obsinfo[:, 0] * 2 - (self.rdm_pos_range[0, 0] + self.rdm_pos_range[0, 1])) /
                         (self.rdm_pos_range[0, 1] - self.rdm_pos_range[0, 0])).reshape([-1, 1])
        obspos_norm_y = ((obsinfo[:, 1] * 2 - (self.rdm_pos_range[1, 0] + self.rdm_pos_range[1, 1])) /
                         (self.rdm_pos_range[1, 1] - self.rdm_pos_range[1, 0])).reshape([-1, 1])
        obspos_norm_z = ((obsinfo[:, 2] * 2 - (self.rdm_pos_range[2, 0] + self.rdm_pos_range[2, 1])) /
                         (self.rdm_pos_range[2, 1] - self.rdm_pos_range[2, 0])).reshape([-1, 1])
        # obssize_norm = ((obsinfo[:, 3] * 2 - (self.rdm_size_range[0, 0] + self.rdm_size_range[0, 1])) /
        #                 (self.rdm_size_range[0, 1] - self.rdm_size_range[0, 0])).reshape([-1, 1])

        # goal_norm = np.hstack((obspos_norm_x, obspos_norm_y, obspos_norm_z, obssize_norm))
        goal_norm = np.hstack((obspos_norm_x, obspos_norm_y, obspos_norm_z))

        return goal_norm

    def obsinfo_from_norm(self, obsinfo_norm):
        obsinfo_norm = obsinfo_norm.reshape([-1, 3])
        if obsinfo_norm.shape[0] == 0:
            return obsinfo_norm

        obspos_x = (obsinfo_norm[:, 0] * (self.rdm_pos_range[0, 1] - self.rdm_pos_range[0, 0]) + (
                    self.rdm_pos_range[0, 0] + self.rdm_pos_range[0, 1])).reshape([-1, 1]) / 2
        obspos_y = (obsinfo_norm[:, 1] * (self.rdm_pos_range[1, 1] - self.rdm_pos_range[1, 0]) + (
                self.rdm_pos_range[1, 0] + self.rdm_pos_range[1, 1])).reshape([-1, 1]) / 2
        obspos_z = (obsinfo_norm[:, 2] * (self.rdm_pos_range[2, 1] - self.rdm_pos_range[2, 0]) + (
                self.rdm_pos_range[2, 0] + self.rdm_pos_range[2, 1])).reshape([-1, 1]) / 2
        # obssize = (obsinfo_norm[:, 0] * (self.rdm_size_range[0, 1] - self.rdm_size_range[0, 0]) + (
        #         self.rdm_size_range[0, 0] + self.rdm_size_range[0, 1])).reshape([-1, 1]) / 2

        # obsinfo = np.hstack((obspos_x, obspos_y, obspos_z, obssize))
        obsinfo = np.hstack((obspos_x, obspos_y, obspos_z))

        return obsinfo

    def in_goal_space(self, pos):
        pos = pos.reshape([-1])
        if (self.goal_space[:, 0] < pos).all() and (pos < self.goal_space[:, 1]).all():
            return True
        else:
            return False

    def add_space(self, space, color, alpha):
        space = space.reshape([3, 2])
        pos = np.mean(space, axis=1)
        size = space[:, 1] - pos
        color = color.reshape([3])

        space = self._arena.mjcf_model.worldbody.add("body", mocap=True)
        space.add(
            "geom",
            type="box",
            size=[size[0], size[1], size[2]],
            rgba=[color[0], color[1], color[2], alpha],
            conaffinity=0,
            contype=0,
            pos=[pos[0], pos[1], pos[2]],
            quat=[1, 0, 0, 0],
        )

    def get_obs(self):
        obstacle_pos = self.obstacle_pos
        # obstacle_size = self.obstacle_size
        # 机器人关节角[7]
        arm_qpos = self.arm_qpos.reshape([-1]) / m.pi
        # 机器人关节角速度[7]
        arm_qvel = self.arm_qvel.reshape([-1]) / m.pi
        # 目标相对位置 [3] 相对于基座
        target_pos = self.goal_norm(self.target_end).reshape([-1])
        # 障碍物信息（圆柱体） [3 + 6d] 相对于基座
        # dis_obs = np.min(np.linalg.norm(obstacle_pos, axis=1) - obstacle_size[:, 0])  # 相对于基座
        obs_info = []
        obs_pos_rel = obstacle_pos[0, :]  # 相对于基座
        # if dis_obs > self.max_obs_dis:
        #     pos = - target_pos / np.linalg.norm(target_pos) * self.max_obs_dis
        #     obs_info.append(pos)
        #     # obs_info.append(0.03)
        # else:
        obs_info.append(obs_pos_rel)
            # obs_info.append(obstacle_size[0, 0])

        obs_info = self.obsinfo_norm(np.hstack(obs_info)).reshape([-1])

        observation = np.hstack((arm_qpos, arm_qvel, target_pos, obs_info))

        return observation.reshape([-1])

    def get_reward(self, test=False):
        R_Is_Cnt = -15

        # 到达奖励
        R_T, flag_arrive, dis_t = self.get_reward_arrive(test)
        self.dis_t_old = dis_t.copy()

        # R_Cnt 碰撞奖励
        if self.cnt_id.size != 0:
            R_Cnt = np.array([R_Is_Cnt])
            cnt = True
        else:
            R_Cnt = np.zeros([1])
            cnt = False

        # 障碍奖励
        R_obstacle = self.get_reward_robot_obs()

        reward = R_T + R_obstacle + R_Cnt
        reward[flag_arrive] = R_T[flag_arrive]

        reward /= 3

        return reward, flag_arrive, cnt

    def get_reward_arrive(self, test=False):
        if test:
            dis_min_t = 0.05
        else:
            dis_min_t = 0.02
        R_Arrive = 10
        c_T, c_T2, c_T3 = 3, 0, -2

        # 算每个follower的目标位置
        target_ref_end = self.target_end - self.arm_xpos
        dis_t = np.linalg.norm(target_ref_end, axis=1)

        R_T = np.zeros([1])
        # self.dis_t_old - dis_t > 0
        logic1 = (self.dis_t_old - dis_t) > 0
        R_T[logic1] = 100 * (self.dis_t_old - dis_t)[logic1]
        R_T[logic1] = np.clip(R_T[logic1], -1e6, 1)
        # self.dis_t_old - dis_t <= 0, dis_t_ii < delta
        logic2 = (self.dis_t_old - dis_t) <= 0
        R_T[logic2] = -c_T * dis_t[logic2] ** 2 / 2 + c_T3

        # dis_t < dis_min_t
        R_T[dis_t < dis_min_t] = R_Arrive

        flag_arrive = np.array([False])
        # dis_t < dis_min_t
        flag_arrive[dis_t < dis_min_t] = True

        return R_T, flag_arrive, dis_t

    def get_reward_robot_obs(self):
        delta_o1, delta_o2, delta_o3 = 0.1, 0.25, 0.15
        c_O = 1 / 1

        # 障碍奖励
        dis_obstacle = np.min(self.obs_dis, keepdims=True)
        R_obstacle = np.zeros([1])

        # dis_obstacle < delta_o1
        R_obstacle[dis_obstacle < delta_o1] = -0.5 * (
                1 / (delta_o1 + delta_o3) - 1 / (delta_o2 + delta_o3)) ** 2
        # dis_obstacle < delta_o2
        logic1 = np.logical_and(delta_o1 <= dis_obstacle, dis_obstacle < delta_o2)
        R_obstacle[logic1] = -0.5 * (1 / (dis_obstacle[logic1] + delta_o3) - 1 / (delta_o2 + delta_o3)) ** 2

        R_obstacle *= c_O

        return R_obstacle
