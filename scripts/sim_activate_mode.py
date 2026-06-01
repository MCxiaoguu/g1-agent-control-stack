#!/usr/bin/env python3
"""Activate a g1 motion mode via the agent's service (drive the robot without the LLM).

Run in the g1-agent container (workspace sourced):
    python3 scripts/sim_activate_mode.py rotate_in_place '{"degrees": 90}'
    python3 scripts/sim_activate_mode.py navigate_to_point '{"x": 500, "y": 600, "angle": 0}'
    python3 scripts/sim_activate_mode.py no_op '{}'
"""

import sys

import rclpy
from g1_agent_msgs.srv import ActivateMode

rclpy.init()
node = rclpy.create_node("sim_activate_mode")
cli = node.create_client(ActivateMode, "/motion_mode_manager/activate_mode")
if not cli.wait_for_service(timeout_sec=15.0):
    print("ERROR: /motion_mode_manager/activate_mode not available")
    sys.exit(1)

req = ActivateMode.Request()
req.mode_name = sys.argv[1] if len(sys.argv) > 1 else "rotate_in_place"
req.parameters_json = sys.argv[2] if len(sys.argv) > 2 else "{}"
print(f"activating mode={req.mode_name} params={req.parameters_json}")
fut = cli.call_async(req)
rclpy.spin_until_future_complete(node, fut, timeout_sec=15.0)
res = fut.result()
print("result:", "success=" + str(res.success), "| message=" + res.message if res else "NO RESPONSE")
rclpy.shutdown()
