from developsuit.assets.bodies.obstacle.obstacle_sphere_nomove import Obstacle
import numpy as np
import numpy.random as rdm
import math as m


class Rdm_Obs:
    def __init__(self, arena, obs_num=1, rdm_size_range=None, rdm_pos_range=None):
        self.arena = arena
        self.obs_num = int(obs_num)
        # rdm_range = [[rmin, rmax]]
        if rdm_size_range is None:
            rdm_size_range = np.array([[0.01, 0.08], ])
        self.rdm_size_range = rdm_size_range
        if rdm_pos_range is None:
            rdm_pos_range = np.array([[0.25, 0.35],
                                       [-0.5, 0.5],
                                       [0.0, 1.0], ])
        self.rdm_pos_range = rdm_pos_range

        self.obstacles = []
        self.obs_sizes = []
        self.obs_poses = []

    def set_property(self, rdm_size_range=None, rdm_pos_range=None):
        if rdm_size_range is not None:
            self.rdm_size_range = rdm_size_range

        if rdm_pos_range is not None:
            self.rdm_pos_range = rdm_pos_range

    def reset(self, obs_size=None):
        self.obstacle_detach()

        if obs_size is not None:
            self.obs_num = obs_size.shape[0]
        self.obstacles = [Obstacle(self.arena)]
        self.obs_sizes = []
        self.obs_poses = []

    def obstacle_create(self, obs_size=None):
        for ii in range(self.obs_num):
            if obs_size is not None:
                r = obs_size[ii, 0]
            else:
                r = rdm.uniform(low=self.rdm_size_range[0, 0], high=self.rdm_size_range[0, 1])
            size = np.array([r])
            self.obs_sizes.append(size)

            self.obstacles[ii].obstacle_create(size)

    def obstacle_detach(self):
        for obs in self.obstacles:
            obs.body.mjcf_model.detach()

    def obstacle_set_pos(self, obs_pos=None):
        # rdm_range = [[xmin, xmax], [ymin, ymax]]
        self.obs_poses = []
        for ii in range(self.obs_num):
            if obs_pos is not None:
                pos = obs_pos[ii]
            else:
                pos_x = rdm.uniform(low=self.rdm_pos_range[0, 0], high=self.rdm_pos_range[0, 1])
                pos_y = rdm.uniform(low=self.rdm_pos_range[1, 0], high=self.rdm_pos_range[1, 1])
                pos_z = rdm.uniform(low=self.rdm_pos_range[2, 0], high=self.rdm_pos_range[2, 1])
                pos = np.array([pos_x, pos_y, pos_z])

            self.obs_poses.append(pos)
            self.obstacles[ii].set_pos(pos)

    @property
    def geoms(self):
        geoms = []
        for ii in range(self.obs_num):
            geoms += self.obstacles[ii].geom

        return geoms
