# real_robot/run_real_robot.py
import rclpy
from .real_grasp_node import RealGraspNode

def main():
    rclpy.init()
    node = RealGraspNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
