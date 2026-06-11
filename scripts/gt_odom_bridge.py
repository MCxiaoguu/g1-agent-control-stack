#!/usr/bin/env python3
"""Ground-truth odometry bridge for sim runs (use_external_odom path).

ICP odometry (rtabmap_odom F2F on the Mid-360) cannot track yaw during
SONIC's dynamic gait — the heading loop never closes and navigate_to_point
spins in place. In sim we have perfect odometry: republish the simulator's
/sim/ground_truth_odom as /rtabmap/odom and broadcast the odom->pelvis TF
that icp_odometry would have provided.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class GtOdomBridge(Node):

    def __init__(self):
        super().__init__("gt_odom_bridge")
        qos = QoSProfile(depth=10)
        self._pub = self.create_publisher(Odometry, "/rtabmap/odom", qos)
        self._tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/sim/ground_truth_odom", self._cb, qos)
        self.get_logger().info("gt_odom_bridge: /sim/ground_truth_odom -> /rtabmap/odom + TF odom->pelvis")

    def _cb(self, msg: Odometry):
        msg.header.frame_id = "odom"
        msg.child_frame_id = "pelvis"
        self._pub.publish(msg)

        t = TransformStamped()
        t.header = msg.header
        t.child_frame_id = "pelvis"
        t.transform.translation.x = msg.pose.pose.position.x
        t.transform.translation.y = msg.pose.pose.position.y
        t.transform.translation.z = msg.pose.pose.position.z
        t.transform.rotation = msg.pose.pose.orientation
        self._tf.sendTransform(t)


def main():
    rclpy.init()
    node = GtOdomBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == "__main__":
    main()
