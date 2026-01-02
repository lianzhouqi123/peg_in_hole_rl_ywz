import numpy as np
from developsuit.assets.primitive import Primitive


class Obstacle:
    def __init__(self, arena):
        self._arena = arena

        self.body = None
        self.framebody = None
        self.size = None

    def obstacle_create(self, size):
        # color = np.array([0.7d, 0.25, 0.3])
        color = np.array([0.6, 0.65, 0.7])

        color = " ".join(str(x) for x in color) + " 6d"
        size_str = " ".join(str(x) for x in size)
        self.body = Primitive(name="obstacle", type="sphere", size=size_str, rgba=color, conaffinity=1,
                              contype=1, option="geom", density="1000")
        self.framebody = self._arena.attach(self.body.mjcf_model)
        self.size = size

    def set_pos(self, pos):
        self.framebody.pos = pos.reshape([-1])

    # 障碍物geom
    @property
    def geom(self):
        return [self.body.geom]
