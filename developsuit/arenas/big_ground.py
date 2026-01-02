from dm_control import mjcf
import numpy as np


class Arena:  # 场景初始化
    def __init__(self, timestep=0.01, g=np.array([0, 0, -9.8])) -> None:
        self._mjcf_model = mjcf.RootElement()
        self._mjcf_model.option.timestep = timestep
        self._mjcf_model.option.gravity = g
        self._mjcf_model.option.flag.warmstart = "enable"

        self.size_ground = np.array([5, 8])
        size_block = 0.5

        # chequered = self._mjcf_model.asset.add(
        #     "texture",
        #     type="2d",
        #     builtin="checker",  # 'none', 'gradient', 'checker', 'flat'
        #     width=500,
        #     height=500,
        #     rgb1=[0.8, 0.8, 0.8],
        #     rgb2=[0.5, 0.5, 0.5],
        # )
        chequered = self._mjcf_model.asset.add(
            "texture",
            type="2d",
            builtin="flat",  # 'none', 'gradient', 'checker', 'flat'
            width=500,
            height=500,
            rgb1=[0.6, 0.44, 0.24],
            rgb2=[0.5, 0.5, 0.5],
        )
        grid = self._mjcf_model.asset.add(
            "material",
            name="grid",
            texture=chequered,
            texrepeat=[self.size_ground[0]*2/size_block, self.size_ground[1]*2/size_block],
            reflectance=0.00,
        )
        self.ground_geom = self._mjcf_model.worldbody.add(
            "geom", type="plane", size=[self.size_ground[0], self.size_ground[1], 0.01], material=grid, contype=1, conaffinity=1)

        for x in [-2, 2]:
            self._mjcf_model.worldbody.add("light", pos=[x, -1, 3], dir=[-x, 1, -2])

    def attach(self, child, pos=None, quat=None) -> mjcf.Element:
        """
        Attaches a child element to the MJCF model at a specified position and orientation.

        Args:
            child: The child element to attach.
            pos: The position of the child element.
            quat: The orientation of the child element.

        Returns:
            The frame of the attached child element.
        """
        if quat is None:
            quat = [1, 0, 0, 0]
        if pos is None:
            pos = [0, 0, 0]
        frame = self._mjcf_model.attach(child)
        frame.pos = pos
        frame.quat = quat
        return frame

    def attach_axis(self, child, pos=None, quat=None, joint_axis=None) -> [
        mjcf.Element, mjcf.Element]:
        if joint_axis is None:
            joint_axis = [0, 0, 1]
        if quat is None:
            quat = [1, 0, 0, 0]
        if pos is None:
            pos = [0, 0, 0]
        frame = self.attach(child)
        freejoint = frame.add('joint', type='slide', axis=joint_axis)  #type optimal: slide, hinge, ball
        frame.pos = pos
        frame.quat = quat
        return frame, freejoint

    def attach_free(self, child, pos=None, quat=None) -> [mjcf.Element, mjcf.Element]:
        if quat is None:
            quat = [1, 0, 0, 0]
        if pos is None:
            pos = [0, 0, 0]
        frame = self.attach(child)
        freejoint = frame.add('freejoint')  #type optimal: slide, hinge, ball
        frame.pos = pos
        frame.quat = quat
        return frame, freejoint

    @property
    def mjcf_model(self):
        return self._mjcf_model
