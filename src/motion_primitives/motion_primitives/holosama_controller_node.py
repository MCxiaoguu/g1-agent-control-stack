import json
import logging
import time

import numpy as np
import rclpy
from rclpy.node import Node

from g1_agent_msgs.srv import Describe, ExecuteMotion

logger = logging.getLogger(__name__)

ACTIONS = {
    "walk": "Walk forward continuously at moderate speed",
    "rotate_left": "Rotate in place to the left",
    "rotate_right": "Rotate in place to the right",
    "stop": "Stop all movement and hold position",
}

DEFAULT_SPEED = 0.3
DEFAULT_ROTATE_SPEED = 0.4


class HolosamaControllerNode(Node):

    def __init__(self):
        super().__init__('holosama_controller_node')

        self.declare_parameter('robot_ip', '192.168.123.164')
        self.declare_parameter('dds_interface', 'enP8p1s0')
        self.declare_parameter('camera_port', 5555)

        self._robot = None
        self._connected = False

        self.create_service(Describe, '~/describe', self._describe_callback)
        self.create_service(ExecuteMotion, '~/execute', self._execute_callback)

        self._connect_robot()
        self.get_logger().info('HolosamaControllerNode ready')

    def _connect_robot(self):
        robot_ip = self.get_parameter('robot_ip').get_parameter_value().string_value
        camera_port = self.get_parameter('camera_port').get_parameter_value().integer_value

        from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig
        from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config
        from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1

        cfg = UnitreeG1Config(
            is_simulation=False,
            robot_ip=robot_ip,
            dex3=True,
            controller="HolosomaLocomotionController",
            cameras={
                "head_camera": ZMQCameraConfig(
                    server_address=robot_ip,
                    port=camera_port,
                    camera_name="head_camera",
                    width=640, height=480, fps=30,
                )
            },
        )
        self._robot = UnitreeG1(cfg)
        self._robot.connect()
        self._connected = True
        self.get_logger().info('Robot connected (HolosomaLocomotionController)')

    def _describe_callback(self, request, response):
        response.name = 'holosama_controller'
        response.description = (
            'HoloSoma locomotion controller for Unitree G1. '
            'Provides continuous walking and rotation via lerobot UnitreeG1 interface.'
        )
        response.actions = list(ACTIONS.keys())
        response.action_descriptions = list(ACTIONS.values())
        return response

    def _execute_callback(self, request, response):
        action = request.action
        params = {}
        if request.parameters_json:
            try:
                params = json.loads(request.parameters_json)
            except json.JSONDecodeError:
                response.success = False
                response.message = f'Invalid parameters_json: {request.parameters_json}'
                return response

        if action not in ACTIONS:
            response.success = False
            response.message = f'Unknown action: {action}'
            return response

        if not self._connected or self._robot is None:
            response.success = False
            response.message = 'Robot not connected'
            return response

        try:
            self._send_action(action, params)
            response.success = True
            response.message = ''
        except Exception as e:
            self.get_logger().error(f'Execute failed: {e}')
            response.success = False
            response.message = str(e)

        return response

    def _send_action(self, action: str, params: dict):
        obs = self._robot.get_observation()
        cmd = {}
        for k in self._robot.action_features.keys():
            if k in obs and np.isscalar(obs[k]):
                cmd[k] = float(obs[k])
            else:
                cmd[k] = 0.0

        speed = params.get('speed', DEFAULT_SPEED)
        rotate_speed = params.get('rotate_speed', DEFAULT_ROTATE_SPEED)

        if action == 'walk':
            cmd['remote.lx'] = 0.0
            cmd['remote.ly'] = speed
            cmd['remote.rx'] = 0.0
            cmd['remote.ry'] = 0.0
        elif action == 'rotate_left':
            cmd['remote.lx'] = 0.0
            cmd['remote.ly'] = 0.0
            cmd['remote.rx'] = -rotate_speed
            cmd['remote.ry'] = 0.0
        elif action == 'rotate_right':
            cmd['remote.lx'] = 0.0
            cmd['remote.ly'] = 0.0
            cmd['remote.rx'] = rotate_speed
            cmd['remote.ry'] = 0.0
        elif action == 'stop':
            cmd['remote.lx'] = 0.0
            cmd['remote.ly'] = 0.0
            cmd['remote.rx'] = 0.0
            cmd['remote.ry'] = 0.0

        self._robot.send_action(cmd)

    def destroy_node(self):
        if self._robot is not None:
            self.get_logger().info('Disconnecting robot...')
            self._robot.disconnect()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HolosamaControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
