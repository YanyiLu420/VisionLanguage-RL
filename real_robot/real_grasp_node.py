# real_robot/real_grasp_node.py

"""
Real robot grasp demo node (Plan A: fixed grasp pose + MoveIt2).

This node runs a simple pick-and-place sequence using pre-defined poses:
  - no RL, no camera, no language commands
  - relies only on MoveIt2 motion planning
  - grasp and place poses are defined as constants at the top of the file
    so they can be manually tweaked on-site.

Requirements:
  1) UR5 + MoveIt2 is configured and can plan in RViz.
  2) ur5_moveit_interface.py has correct group_name, end-effector link and
     gripper control topics.
  3) All poses defined here should be validated in RViz before executing on
     the real robot.
"""

import time

import rclpy
from rclpy.node import Node

from ur5_moveit_interface import UR5MoveItInterface


# ======================================================================
#  User-tunable parameters (world-frame grasp / place poses)
# ======================================================================

# Approximate object position in the base frame (meters)
GRASP_X = 0.45   # forward distance
GRASP_Y = 0.00   # lateral offset (sign depends on your base frame)
GRASP_Z = 0.12   # grasp height (slightly above the table)

# End-effector yaw at grasp pose (radians, around Z axis).
# 0.0 means "gripper facing down, aligned with +X".
GRASP_YAW = 0.0

# Lift height after closing the gripper
LIFT_Z = 0.25

# Place pose (e.g., a target area on the table)
PLACE_X = 0.40
PLACE_Y = -0.20
PLACE_Z = 0.12
PLACE_YAW = 0.0  # often can be the same as GRASP_YAW

# Optional home pose (if ur5_moveit_interface implements go_home()).
USE_HOME_POSE = False


class RealGraspNode(Node):
    """
    Simple fixed-pose pick-and-place demo using MoveIt2.
    """

    def __init__(self) -> None:
        super().__init__("real_grasp_node")

        # Create MoveIt2 control interface.
        # ur5_moveit_interface.py must be compatible with usage from a Node.
        self.moveit = UR5MoveItInterface(node_name="ur5_moveit_interface_node")

        self.get_logger().info(
            "RealGraspNode initialized. Ready to run fixed-pose grasp demo."
        )

    # ==================================================================
    #  Full pick-and-place sequence:
    #    0. optional: go to home pose
    #    1. move to pre-grasp pose above the object
    #    2. descend to grasp height
    #    3. close the gripper
    #    4. lift the object
    #    5. move above the place pose
    #    6. descend to place height
    #    7. open the gripper
    #    8. lift slightly again
    # ==================================================================
    def run_grasp_sequence(self) -> None:
        self.get_logger().info("Starting fixed-pose grasp demo...")

        # 0) optional: go to a safe home pose
        if USE_HOME_POSE and hasattr(self.moveit, "go_home"):
            self.get_logger().info("Moving to home pose...")
            ok = self.moveit.go_home()
            if not ok:
                self.get_logger().warn(
                    "go_home() failed. Please verify MoveIt configuration."
                )
            time.sleep(1.0)

        # 1) move to pre-grasp pose above the object
        pre_grasp_z = GRASP_Z + 0.08  # ~8 cm above grasp height
        self.get_logger().info(
            f"Moving to pre-grasp pose: "
            f"x={GRASP_X:.3f}, y={GRASP_Y:.3f}, z={pre_grasp_z:.3f}, yaw={GRASP_YAW:.3f}"
        )
        ok = self.moveit.go_to_pose(
            x=GRASP_X,
            y=GRASP_Y,
            z=pre_grasp_z,
            yaw=GRASP_YAW,
            execute=True,
        )
        if not ok:
            self.get_logger().error(
                "MoveIt planning to pre-grasp pose failed. Aborting sequence."
            )
            return
        time.sleep(0.5)

        # 2) descend to grasp height
        self.get_logger().info(
            f"Descending to grasp pose: "
            f"x={GRASP_X:.3f}, y={GRASP_Y:.3f}, z={GRASP_Z:.3f}"
        )
        ok = self.moveit.go_to_pose(
            x=GRASP_X,
            y=GRASP_Y,
            z=GRASP_Z,
            yaw=GRASP_YAW,
            execute=True,
        )
        if not ok:
            self.get_logger().error(
                "MoveIt planning to grasp pose failed. Aborting sequence."
            )
            return
        time.sleep(0.3)

        # 3) close the gripper
        self.get_logger().info("Closing gripper...")
        if hasattr(self.moveit, "close_gripper"):
            self.moveit.close_gripper()
        else:
            self.get_logger().warn(
                "close_gripper() not implemented in ur5_moveit_interface. "
                "Please add a gripper control method."
            )
        time.sleep(0.5)

        # 4) lift the object
        self.get_logger().info(f"Lifting object to z={LIFT_Z:.3f}...")
        ok = self.moveit.go_to_pose(
            x=GRASP_X,
            y=GRASP_Y,
            z=LIFT_Z,
            yaw=GRASP_YAW,
            execute=True,
        )
        if not ok:
            self.get_logger().error("Lift motion failed. Aborting sequence.")
            return
        time.sleep(0.5)

        # 5) move above place pose
        self.get_logger().info(
            f"Moving above place pose: "
            f"x={PLACE_X:.3f}, y={PLACE_Y:.3f}, z={LIFT_Z:.3f}"
        )
        ok = self.moveit.go_to_pose(
            x=PLACE_X,
            y=PLACE_Y,
            z=LIFT_Z,
            yaw=PLACE_YAW,
            execute=True,
        )
        if not ok:
            self.get_logger().error(
                "MoveIt planning above place pose failed. Aborting sequence."
            )
            return
        time.sleep(0.5)

        # 6) descend to place height
        self.get_logger().info(
            f"Descending to place height: "
            f"x={PLACE_X:.3f}, y={PLACE_Y:.3f}, z={PLACE_Z:.3f}"
        )
        ok = self.moveit.go_to_pose(
            x=PLACE_X,
            y=PLACE_Y,
            z=PLACE_Z,
            yaw=PLACE_YAW,
            execute=True,
        )
        if not ok:
            self.get_logger().error(
                "MoveIt planning to place pose failed. Aborting sequence."
            )
            return
        time.sleep(0.3)

        # 7) open the gripper and release the object
        self.get_logger().info("Opening gripper (place object)...")
        if hasattr(self.moveit, "open_gripper"):
            self.moveit.open_gripper()
        else:
            self.get_logger().warn(
                "open_gripper() not implemented in ur5_moveit_interface. "
                "Please add a gripper control method."
            )
        time.sleep(0.5)

        # 8) lift slightly after placing to avoid collision with the object
        self.get_logger().info("Lifting slightly after placing...")
        ok = self.moveit.go_to_pose(
            x=PLACE_X,
            y=PLACE_Y,
            z=LIFT_Z,
            yaw=PLACE_YAW,
            execute=True,
        )
        if not ok:
            self.get_logger().warn(
                "Post-place lift failed, but the object has already been released."
            )
        time.sleep(0.5)

        self.get_logger().info("Fixed-pose grasp demo finished successfully.")

    # If you later want to trigger the sequence via a service / topic,
    # you can add callbacks here instead of calling run_grasp_sequence()
    # directly in main().


def main() -> None:
    rclpy.init()
    node = RealGraspNode()

    try:
        node.run_grasp_sequence()
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
