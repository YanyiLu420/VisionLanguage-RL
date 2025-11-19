# ur5_moveit_interface.py
"""
UR5 + MoveIt2 control wrapper.

Provides a minimal interface for:
  - go_to_pose(x, y, z, yaw): Cartesian pose planning and execution
  - open_gripper() / close_gripper(): simple gripper commands

You MUST adapt the following to your own MoveIt2 configuration:
  - joint_names
  - group_name
  - base_link
  - end-effector link name
  - gripper control topic and message format
"""

import math
from typing import Tuple

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64MultiArray

# NOTE: adjust import to match your MoveIt2 Python package name
try:
    from moveit2 import MoveIt2
except ImportError:
    MoveIt2 = None


def yaw_to_quat_xyzw(yaw: float) -> Tuple[float, float, float, float]:
    """
    Convert a yaw rotation (around Z axis, roll=pitch=0) to a quaternion (x, y, z, w).
    """
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    # roll = pitch = 0
    return 0.0, 0.0, sy, cy


class UR5MoveItInterface(Node):
    """
    Thin ROS2/MoveIt2 wrapper for controlling a UR5 arm.

    Example usage:
        node = UR5MoveItInterface()
        node.go_to_pose(x, y, z, yaw)
        node.open_gripper()
        node.close_gripper()
    """

    def __init__(
        self,
        node_name: str = "ur5_moveit_interface",
        group_name: str = "ur_manipulator",
        base_link: str = "base_link",
        eef_link: str = "tool0",
    ):
        super().__init__(node_name)

        if MoveIt2 is None:
            self.get_logger().error(
                "MoveIt2 Python API not found. Please check installation and import path."
            )
            raise RuntimeError("MoveIt2 Python API missing")

        # MoveIt2 planning interface for the UR5 arm
        self.moveit2 = MoveIt2(
            node=self,
            # TODO: update these joint names to match your URDF / MoveIt2 setup
            joint_names=[
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
            base_link_name=base_link,
            end_effector_name=eef_link,
            group_name=group_name,
        )

        # Gripper control publisher (example only)
        # You MUST adapt the topic name and message format to your gripper.
        self.gripper_pub = self.create_publisher(
            Float64MultiArray,
            "/gripper_controller/commands",
            10,
        )

    def go_to_pose(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        execute: bool = True,
    ) -> bool:
        """
        Plan and execute a motion to the given end-effector pose (x, y, z, yaw).

        roll = pitch = 0, only yaw around Z is used.

        Returns:
            True if the motion was executed (best-effort), False otherwise.
            (For now, this always returns True if no exception is raised,
             since MoveIt2 Python API may not expose failure flags directly.)
        """
        qx, qy, qz, qw = yaw_to_quat_xyzw(yaw)

        self.moveit2.move_to_pose(
            position=[x, y, z],
            quat_xyzw=[qx, qy, qz, qw],
        )
        if execute:
            self.moveit2.wait_until_executed()
        return True

    # ==================================================================
    #  Gripper control (placeholder implementation)
    #  You MUST adapt these methods to your real gripper hardware.
    # ==================================================================
    def open_gripper(self) -> None:
        """
        Open a parallel gripper.

        Default example assumes a 2-finger gripper with a Float64MultiArray
        command representing joint positions in meters or radians.
        """
        msg = Float64MultiArray()
        # Example: two fingers, ~4 cm opening (adjust to your hardware)
        msg.data = [0.04, 0.04]
        self.gripper_pub.publish(msg)

    def close_gripper(self) -> None:
        """
        Close a parallel gripper.

        Default example assumes a 2-finger gripper closing to 0 distance.
        """
        msg = Float64MultiArray()
        msg.data = [0.0, 0.0]
        self.gripper_pub.publish(msg)
