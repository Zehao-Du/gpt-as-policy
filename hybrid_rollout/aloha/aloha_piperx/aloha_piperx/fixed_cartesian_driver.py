"""Opt-in Piper MOVE_P comparison. Launch through the single-arm verifier."""
import math


def send_fixed_move_p(piper, xyz, rpy, gripper, *, has_gripper):
    # Match the installed ROS driver's quantization to isolate the mode change.
    position = [round(value * 1000) * 1000 for value in xyz]
    angles = [round(math.degrees(value) * 1000) for value in rpy]
    piper.MotionCtrl_1(0x00, 0x00, 0x00)
    piper.MotionCtrl_2(0x01, 0x00, 50, 0x00)
    piper.EndPoseCtrl(*position, *angles)
    if has_gripper:
        piper.GripperCtrl(round(gripper * 1_000_000), 1000, 0x01, 0)


def main():
    import rclpy
    from piper.piper_ctrl_single_node import C_PiperRosNode

    class FixedCartesianNode(C_PiperRosNode):
        def pos_callback(self, msg):
            xyz = (msg.x, msg.y, msg.z)
            rpy = (msg.roll, msg.pitch, msg.yaw)
            if not all(math.isfinite(value) for value in (*xyz, *rpy, msg.gripper)):
                self.get_logger().error('MOVE_P 对照拒绝非有限目标')
                return
            if not self.GetEnableFlag():
                self.get_logger().warning('MOVE_P 对照尚未使能')
                return
            self.get_logger().info(f'MOVE_P 对照目标 xyz={xyz} rpy={rpy}')
            send_fixed_move_p(
                self.piper, xyz, rpy, max(0., msg.gripper), has_gripper=self.girpper_exist
            )

    rclpy.init()
    node = None
    try:
        node = FixedCartesianNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
