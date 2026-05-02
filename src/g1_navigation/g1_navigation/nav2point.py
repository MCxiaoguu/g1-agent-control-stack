#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Joy
from visualization_msgs.msg import Marker
from std_msgs.msg import Bool

def yaw_from_quat(x, y, z, w):
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(s, c)

def wrap_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a

class Nav2Point(Node):
    def __init__(self):
        super().__init__('nav2point')
        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('exp_gain', 0.8)
        self.declare_parameter('yaw_kp', 1.5)
        self.declare_parameter('lookahead', 0.5)
        self.declare_parameter('goal_tolerance', 0.50)
        self.declare_parameter('goal_yaw_tolerance', 0.7854)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('odom_topic', '/rtabmap/odom')
        self.declare_parameter('joy_topic', '/g1_nav2point/auto_joy')
        self.declare_parameter('path_topic', '/g1_nav2point/path')
        self.declare_parameter('auto_enable_topic', '/g1_nav2point/auto_enable')
        self.declare_parameter('vx_limit', 0.6)
        self.declare_parameter('vy_limit', 0.6)
        self.declare_parameter('wz_limit', 0.5)

        self.rate = self.get_parameter('publish_rate').value
        self.exp_gain = self.get_parameter('exp_gain').value
        self.yaw_kp = self.get_parameter('yaw_kp').value
        self.lookahead = self.get_parameter('lookahead').value
        self.goal_tol = self.get_parameter('goal_tolerance').value
        self.goal_yaw_tol = self.get_parameter('goal_yaw_tolerance').value
        self.frame_id = self.get_parameter('frame_id').value
        self.odom_topic = self.get_parameter('odom_topic').value
        self.joy_topic = self.get_parameter('joy_topic').value
        self.path_topic = self.get_parameter('path_topic').value
        self.vx_lim = self.get_parameter('vx_limit').value
        self.vy_lim = self.get_parameter('vy_limit').value
        self.wz_lim = self.get_parameter('wz_limit').value
        self.auto_enable_topic = self.get_parameter('auto_enable_topic').value

        qos = QoSProfile(depth=10)
        self.sub_odom = self.create_subscription(Odometry, self.odom_topic, self.cb_odom, qos)
        self.sub_auto_enable = self.create_subscription(Bool, self.auto_enable_topic, self.cb_auto_enable, qos)
        self.sub_path = self.create_subscription(Path, self.path_topic, self.cb_path, qos)
        self.pub_joy = self.create_publisher(Joy, self.joy_topic, qos)
        self.pub_wp_marker = self.create_publisher(Marker, '/g1_nav2point/waypoint_marker', qos)
        self.pub_goal_marker = self.create_publisher(Marker, '/g1_nav2point/goal_marker', qos)
        self.timer = self.create_timer(1.0 / self.rate, self.loop)

        self.have_pose = False
        self.auto_enabled = False
        self.path = []
        self.path_frame = self.frame_id
        self.x = self.y = self.yaw = 0.0
        self.goal_yaw = None
        self.goal_reached = False

        self.logged_no_pose = False
        self.logged_no_path = False

    def cb_odom(self, msg: Odometry):
        self.x = float(msg.pose.pose.position.x)
        self.y = float(msg.pose.pose.position.y)
        qx, qy, qz, qw = msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w
        self.yaw = yaw_from_quat(qx, qy, qz, qw)
        self.have_pose = True
        self.logged_no_pose = False

    def cb_auto_enable(self, msg: Bool):
        self.auto_enabled = msg.data

    def cb_path(self, msg: Path):
        new_path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        new_goal = new_path[-1] if new_path else None
        old_goal = self.path[-1] if self.path else None
        self.path = new_path
        self.path_frame = msg.header.frame_id if msg.header.frame_id else self.frame_id
        if new_goal != old_goal:
            self.goal_reached = False
        self.goal_yaw = None
        if msg.poses:
            q = msg.poses[-1].pose.orientation
            self.goal_yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        self.logged_no_path = False
        if self.path:
            self.publish_goal_marker(self.path[-1][0], self.path[-1][1])

    def _find_target_point(self):
        if not self.path:
            return None

        best_idx = 0
        best_dist = math.hypot(self.path[0][0] - self.x, self.path[0][1] - self.y)
        for i in range(1, len(self.path)):
            d = math.hypot(self.path[i][0] - self.x, self.path[i][1] - self.y)
            if d < best_dist:
                best_dist = d
                best_idx = i

        target_idx = best_idx
        accum = 0.0
        for i in range(best_idx, len(self.path) - 1):
            seg = math.hypot(self.path[i+1][0] - self.path[i][0], self.path[i+1][1] - self.path[i][1])
            accum += seg
            target_idx = i + 1
            if accum >= self.lookahead:
                break

        return self.path[target_idx]

    def publish_goal_marker(self, gx, gy):
        m = Marker()
        m.header.frame_id = self.path_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'g1_nav2point_goal'
        m.id = 1
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = gx
        m.pose.position.y = gy
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.12
        m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 1.0, 0.0, 0.9
        self.pub_goal_marker.publish(m)

    def publish_wp_marker(self, wx, wy):
        m = Marker()
        m.header.frame_id = self.path_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'g1_nav2point_wp'
        m.id = 2
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = wx
        m.pose.position.y = wy
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.10
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.6, 0.0, 0.9
        self.pub_wp_marker.publish(m)

    def loop(self):
        try:
            if len(self.path) == 0:
                if not self.logged_no_path:
                    self.get_logger().warn('No path available.')
                    self.logged_no_path = True
                return

            if not self.have_pose:
                if not self.logged_no_pose:
                    self.get_logger().warn('No pose available.')
                    self.logged_no_pose = True
                return

            if self.goal_reached:
                return

            dist_goal = math.hypot(self.path[-1][0] - self.x, self.path[-1][1] - self.y)

            yaw_close = True
            goal_yaw_err = 0.0
            if self.goal_yaw is not None:
                goal_yaw_err = wrap_angle(self.goal_yaw - self.yaw)
                yaw_close = abs(goal_yaw_err) <= self.goal_yaw_tol

            self.get_logger().debug(
                f'dist={dist_goal:.2f} yaw={math.degrees(self.yaw):.0f}° '
                f'goal_yaw={math.degrees(self.goal_yaw):.0f}° '
                f'yaw_err={math.degrees(goal_yaw_err):.0f}° '
                f'pos_tol={self.goal_tol} yaw_tol={math.degrees(self.goal_yaw_tol):.0f}°'
                if self.goal_yaw is not None else
                f'dist={dist_goal:.2f} yaw={math.degrees(self.yaw):.0f}° goal_yaw=None',
                throttle_duration_sec=1.0,
            )

            if dist_goal <= self.goal_tol:
                if yaw_close:
                    joy = Joy()
                    joy.header.stamp = self.get_clock().now().to_msg()
                    joy.axes = [0.0] * 8
                    joy.buttons = [0] * 14
                    self.pub_joy.publish(joy)
                    self.goal_reached = True
                    self.get_logger().info('Goal reached — position and yaw OK.')
                    return

                if self.goal_yaw is not None:
                    wz = max(-self.wz_lim, min(self.wz_lim, self.yaw_kp * goal_yaw_err))
                    self.get_logger().debug(
                        f'Rotating in place: yaw_err={math.degrees(goal_yaw_err):.0f}° wz={wz:.2f}',
                        throttle_duration_sec=1.0,
                    )
                    axes = [0.0] * 8
                    buttons = [0] * 14
                    axes[2] = max(-1.0, min(1.0, -wz / self.wz_lim))
                    buttons[8] = 1
                    joy = Joy()
                    joy.header.stamp = self.get_clock().now().to_msg()
                    joy.axes = axes
                    joy.buttons = buttons
                    self.pub_joy.publish(joy)
                    return

            target = self._find_target_point()
            if target is None:
                return

            wx, wy = target
            self.publish_wp_marker(wx, wy)

            dx = wx - self.x
            dy = wy - self.y
            desired_yaw = math.atan2(dy, dx)
            yaw_err = wrap_angle(desired_yaw - self.yaw)

            wz = max(-self.wz_lim, min(self.wz_lim, self.yaw_kp * yaw_err))

            yaw_factor = max(0.0, 1.0 - abs(yaw_err) / (math.pi / 2.0))
            dist = math.hypot(dx, dy)
            # joy_fwd is the raw joy axis value [0, vx_lim]; holosoma clips to ±0.3
            # then maps to real walking speed internally (~0.5 m/s at clamp)
            joy_fwd = self.vx_lim * (1.0 - math.exp(-self.exp_gain * dist)) * yaw_factor

            axes = [0.0] * 8
            buttons = [0] * 14
            axes[1] = max(-1.0, min(1.0, -joy_fwd))
            axes[2] = max(-1.0, min(1.0, -wz / self.wz_lim))
            buttons[8] = 1

            joy = Joy()
            joy.header.stamp = self.get_clock().now().to_msg()
            joy.axes = axes
            joy.buttons = buttons
            self.pub_joy.publish(joy)

        except Exception as e:
            self.get_logger().error(f'Error in loop: {e}')

def main(args=None):
    rclpy.init(args=args)
    node = Nav2Point()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
