#!/usr/bin/env python3
"""sonic_state_bridge — converts SONIC's env_state_act ByteMultiArray into sensor_msgs/JointState.

Subscribes to G1Env/env_state_act (msgpack-encoded state from SONIC C++ deploy),
extracts body_q[29] joint positions, and republishes as JointState on /joint_states
for robot_state_publisher to consume and produce the TF tree.
"""

import msgpack
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import ByteMultiArray

# SONIC uses G1JointIndex (hardware/URDF ordering, 29-DOF).
# Maps index → URDF joint name.
G1_JOINT_NAMES = [
    "left_hip_pitch_joint",      # 0
    "left_hip_roll_joint",       # 1
    "left_hip_yaw_joint",        # 2
    "left_knee_joint",           # 3
    "left_ankle_pitch_joint",    # 4
    "left_ankle_roll_joint",     # 5
    "right_hip_pitch_joint",     # 6
    "right_hip_roll_joint",      # 7
    "right_hip_yaw_joint",       # 8
    "right_knee_joint",          # 9
    "right_ankle_pitch_joint",   # 10
    "right_ankle_roll_joint",    # 11
    "waist_yaw_joint",           # 12
    "waist_roll_joint",          # 13
    "waist_pitch_joint",         # 14
    "left_shoulder_pitch_joint", # 15
    "left_shoulder_roll_joint",  # 16
    "left_shoulder_yaw_joint",   # 17
    "left_elbow_joint",          # 18
    "left_wrist_roll_joint",     # 19
    "left_wrist_pitch_joint",    # 20
    "left_wrist_yaw_joint",      # 21
    "right_shoulder_pitch_joint",  # 22
    "right_shoulder_roll_joint",   # 23
    "right_shoulder_yaw_joint",    # 24
    "right_elbow_joint",           # 25
    "right_wrist_roll_joint",      # 26
    "right_wrist_pitch_joint",     # 27
    "right_wrist_yaw_joint",       # 28
]


class SonicStateBridge(Node):

    def __init__(self):
        super().__init__("sonic_state_bridge")

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._sub = self.create_subscription(
            ByteMultiArray, "G1Env/env_state_act", self._cb_state, qos
        )
        self._pub = self.create_publisher(JointState, "/joint_states", qos)

        self.get_logger().info(
            "SonicStateBridge: G1Env/env_state_act → /joint_states"
        )

    def _cb_state(self, msg: ByteMultiArray):
        try:
            # rosidl delivers ByteMultiArray data as a list of 1-byte bytes
            # objects; bytes(list_of_bytes) raises, join instead.
            payload = msgpack.unpackb(b"".join(msg.data), raw=False)
        except Exception as e:
            self.get_logger().warn(f"Failed to unpack state message: {e}", throttle_duration_sec=5.0)
            return

        body_q = payload.get("body_q")
        if body_q is None or len(body_q) < 29:
            return

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(G1_JOINT_NAMES)
        js.position = [float(body_q[i]) for i in range(29)]

        body_dq = payload.get("body_dq")
        if body_dq is not None and len(body_dq) >= 29:
            js.velocity = [float(body_dq[i]) for i in range(29)]

        self._pub.publish(js)


def main(args=None):
    rclpy.init(args=args)
    node = SonicStateBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
