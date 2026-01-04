from dm_control import mjcf
from developsuit.utils.transform_utils import *
import os


class TwoArm:
    def __init__(self):
        xml_path = os.path.join(
            os.path.dirname(__file__),
            "./my_robot_no_hand.xml",
        )
        self.mjcf_root = mjcf.from_path(xml_path)
        self.mjcf_model = self.mjcf_root

        self.joints = self.mjcf_root.find_all("joint")
        geom_name = ["arm_base_link_left_cnt", "Link1_left_cnt", "Link2_left_cnt", "Link3_left_cnt",
                     "Link4_left_cnt", "Link5_left_cnt", "Link6_left_cnt", "left_hand_ee_link_cnt",
                     "arm_base_link_right_cnt", "Link1_right_cnt", "Link2_right_cnt", "Link3_right_cnt",
                     "Link4_right_cnt", "Link5_right_cnt", "Link6_right_cnt", "right_hand_ee_link_cnt",
                     ]
        self.geoms = [self.mjcf_root.find("geom", name) for name in geom_name]
        eef_site_name = ["end_effector_left" "end_effector_right"]
        self.eef_site = [self.mjcf_root.find("site", name) for name in eef_site_name]
        # self.actuator_names = [
        #     "act_joint1_left", "act_joint2_left", "act_joint3_left", "act_joint4_left", "act_joint5_left",
        #     "act_joint6_left",
        #     "act_joint1_right", "act_joint2_right", "act_joint3_right", "act_joint4_right", "act_joint5_right",
        #     "act_joint6_right"
        # ]
        # self.actuators = [self.mjcf_root.find("actuator", name=name) for name in self.actuator_names]
        self.actuators = self.mjcf_root.find_all("actuator")

    def get_eef_pose(self, physics):
        ee_poses = []
        for ii in range(len(self.eef_site)):
            eef_site = self.eef_site[ii]
            ee_pos = physics.bind(eef_site).xpos
            ee_quat = mat2quat(physics.bind(eef_site).xmat.reshape(3, 3))
            ee_pose = np.concatenate((ee_pos, ee_quat))
            ee_poses.append(ee_pose)

        return ee_poses
