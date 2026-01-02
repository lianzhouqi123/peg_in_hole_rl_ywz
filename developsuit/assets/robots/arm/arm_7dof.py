from dm_control import mjcf
from developsuit.utils.transform_utils import *
import os


class Arm_7dof:
    def __init__(self):
        xml_path = os.path.join(
            os.path.dirname(__file__),
            "../franka/franka.xml",
        )
        self.mjcf_root = mjcf.from_path(xml_path)
        self.mjcf_model = self.mjcf_root

        self.joints = self.mjcf_root.find_all("joint")
        # geom_name = ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "gripper"]
        geom_name = ["link3", "link4", "link5", "link6", "gripper"]
        self.geoms = [self.mjcf_root.find("geom", name) for name in geom_name]
        self.eef_site = self.mjcf_root.find("site", "end_effector")

    def get_eef_pose(self, physics):
        ee_pos = physics.bind(self.eef_site).xpos
        ee_quat = mat2quat(physics.bind(self.eef_site).xmat.reshape(3, 3))
        ee_pose = np.concatenate((ee_pos, ee_quat))
        return ee_pose
