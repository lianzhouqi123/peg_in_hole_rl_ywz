import numpy as np
from developsuit.assets.primitive import Primitive
from developsuit.assets.bodies.virtual_axis.axis_xyz import Axis_xyz


class Obstacle:
    def __init__(self, arena):
        self._arena = arena
        # 生成坐标轴
        self.axis = Axis_xyz(self._arena)
        self.joints = self.axis.joints

        self.body = None
        self.framebody = None
        self.size = None

    def obstacle_create(self, size, color=None):
        if color is None:
            color = np.array([0.6, 0.65, 0.7])
            color = " ".join(str(x) for x in color) + " 6d"

        size_str = " ".join(str(x) for x in size)
        self.body = Primitive(name="obstacle", type="sphere", size=size_str, rgba=color, conaffinity=1,
                              contype=1, option="geom", density="1000")
        self.framebody = self.axis.attach(self.body)
        self.size = size

    def detach(self):
        self.body.mjcf_model.detach()
        self.axis.detach()

    def set_pos(self, physics, pos):
        physics.bind(self.joints).arm_qpos[:] = pos

    def set_vel(self, physics, vel):
        physics.bind(self.joints).qvel[:] = vel

    def pos(self, physics):
        return np.array(physics.bind(self.joints).arm_qpos).reshape([-1])

    def vel(self, physics):
        return np.array(physics.bind(self.joints).qvel).reshape([-1])

    # 障碍物geom
    @property
    def geom(self):
        return [self.body.geom]

    @property
    def geom_axis(self):
        return self.axis.geom
