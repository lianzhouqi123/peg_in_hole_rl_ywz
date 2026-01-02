from dm_control import mjcf
from developsuit.utils.transform_utils import *
import os


class Arm_6dof:
    def __init__(self):
        xml_path = os.path.join(
            os.path.dirname(__file__),
            '../rm63/urdf/rm_63_6f.xml',
        )
        self.mjcf_root = mjcf.from_path(xml_path)
        self.mjcf_model = self.mjcf_root

        self.joints = self.mjcf_root.find_all("joint")
        self.geoms = self.mjcf_root.find_all("geom")
        self.eef_site = self.mjcf_root.find("site", "eef_site")
        self.attachment_site = self.mjcf_root.find("site", "attachment_site")

    def attach_tool(self, child, pos=None, quat=None):
        if quat is None:
            quat = [1, 0, 0, 0]
        if pos is None:
            pos = [0, 0, 0]
        frame = self.attachment_site.attach(child)
        frame.pos = pos
        frame.quat = quat
        return frame

    def get_eef_pose(self, physics):
        ee_pos = physics.bind(self.eef_site).xpos
        ee_quat = mat2quat(physics.bind(self.eef_site).xmat.reshape(3, 3))
        ee_pose = np.concatenate((ee_pos, ee_quat))
        return ee_pose
