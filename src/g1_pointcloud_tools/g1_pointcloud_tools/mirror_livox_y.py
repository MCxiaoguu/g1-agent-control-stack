#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import struct


class MirrorLivoxY(Node):
    def __init__(self):
        super().__init__("mirror_livox_y")

        self.input_topic = self.declare_parameter(
            "input_topic", "/livox/lidar_raw"
        ).value
        self.output_topic = self.declare_parameter(
            "output_topic", "/livox/lidar"
        ).value
        self.output_frame = self.declare_parameter(
            "output_frame", "mid360_link"
        ).value

        self.sub = self.create_subscription(
            PointCloud2,
            self.input_topic,
            self.callback,
            10,
        )

        self.pub = self.create_publisher(
            PointCloud2,
            self.output_topic,
            10,
        )

        self.get_logger().info(
            f"Mirroring PointCloud2 Y axis: {self.input_topic} -> {self.output_topic}, frame={self.output_frame}"
        )

    def callback(self, msg: PointCloud2):
        out = PointCloud2()
        out.header = msg.header
        out.header.frame_id = self.output_frame
        out.height = msg.height
        out.width = msg.width
        out.fields = msg.fields
        out.is_bigendian = msg.is_bigendian
        out.point_step = msg.point_step
        out.row_step = msg.row_step
        out.is_dense = msg.is_dense
        out.data = bytearray(msg.data)

        y_offset = None
        for field in msg.fields:
            if field.name == "y":
                y_offset = field.offset
                break

        if y_offset is None:
            self.get_logger().warn("PointCloud2 has no y field; passing through unchanged")
            self.pub.publish(out)
            return

        endian = ">" if msg.is_bigendian else "<"
        fmt = endian + "f"

        point_count = msg.width * msg.height

        for i in range(point_count):
            offset = i * msg.point_step + y_offset
            y = struct.unpack_from(fmt, out.data, offset)[0]
            struct.pack_into(fmt, out.data, offset, -y)

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = MirrorLivoxY()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()