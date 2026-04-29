# ROS 2 Agent Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the monolithic Python agent into ROS 2 nodes with dynamic backend discovery, separating agent logic, motion primitives, and navigation into independent packages.

**Architecture:** Three new packages (`g1_agent_msgs`, `g1_agent`, `motion_primitives`) plus wiring changes to existing `g1_navigation_bringup`. The agent's core logic (LLMs, memory, voice) stays the same — only the transport layer changes from direct Python calls to ROS 2 services. Motion backends self-describe via a `Describe` service so the agent builds LLM tool schemas dynamically at startup.

**Tech Stack:** ROS 2 (Humble/Iron), Python, ament_python, ament_cmake (msgs only), rosidl, google-genai, lerobot

---

## File Map

**New files:**

| File | Responsibility |
|---|---|
| `src/g1_agent_msgs/srv/Describe.srv` | Service definition: backend self-description |
| `src/g1_agent_msgs/srv/ExecuteMotion.srv` | Service definition: generic motion dispatch |
| `src/g1_agent_msgs/srv/GetObjects.srv` | Service definition: SLAM object query |
| `src/g1_agent_msgs/CMakeLists.txt` | CMake build for msg generation |
| `src/g1_agent_msgs/package.xml` | Package manifest |
| `src/g1_agent/g1_agent/__init__.py` | Package init |
| `src/g1_agent/g1_agent/agent_node.py` | ROS 2 node entry point (replaces `main.py`) |
| `src/g1_agent/config/agent.yaml` | Node parameters |
| `src/g1_agent/launch/agent.launch.xml` | Launch file |
| `src/g1_agent/setup.py` | ament_python setup |
| `src/g1_agent/setup.cfg` | ament_python config |
| `src/g1_agent/package.xml` | Package manifest |
| `src/g1_agent/resource/g1_agent` | ament resource marker |
| `src/motion_primitives/motion_primitives/__init__.py` | Package init |
| `src/motion_primitives/motion_primitives/holosama_controller_node.py` | HoloSoma backend node |
| `src/motion_primitives/config/holosama.yaml` | Node parameters |
| `src/motion_primitives/launch/motion.launch.xml` | Launch file |
| `src/motion_primitives/setup.py` | ament_python setup |
| `src/motion_primitives/setup.cfg` | ament_python config |
| `src/motion_primitives/package.xml` | Package manifest |
| `src/motion_primitives/resource/motion_primitives` | ament resource marker |

**Moved files (agent/ → src/g1_agent/g1_agent/):**

| From | To |
|---|---|
| `agent/harness/loop.py` | `src/g1_agent/g1_agent/harness/loop.py` |
| `agent/harness/voice.py` | `src/g1_agent/g1_agent/harness/voice.py` |
| `agent/harness/mic_server.py` | `src/g1_agent/g1_agent/harness/mic_server.py` |
| `agent/high_level/memory.py` | `src/g1_agent/g1_agent/high_level/memory.py` |
| `agent/high_level/planner.py` | `src/g1_agent/g1_agent/high_level/planner.py` |
| `agent/high_level/prompts.py` | `src/g1_agent/g1_agent/high_level/prompts.py` |
| `agent/high_level/task.py` | `src/g1_agent/g1_agent/high_level/task.py` |
| `agent/low_level/executor.py` | `src/g1_agent/g1_agent/low_level/executor.py` |
| `agent/low_level/low_level_agent.py` | `src/g1_agent/g1_agent/low_level/low_level_agent.py` |
| `agent/low_level/monitor.py` | `src/g1_agent/g1_agent/low_level/monitor.py` |
| `agent/low_level/prompts_low.py` | `src/g1_agent/g1_agent/low_level/prompts_low.py` |
| `agent/logger.py` | `src/g1_agent/g1_agent/logger.py` |
| `agent/test/*` | `src/g1_agent/test/*` |

**Deleted files:**

| File | Reason |
|---|---|
| `agent/interaction/robot_interface.py` | Hardware boundary moves to `holosama_controller_node` |
| `agent/interaction/ros_bridge.py` | Agent talks ROS natively |
| `agent/harness/main.py` | Replaced by `agent_node.py` |
| `agent/interaction/__init__.py` | Directory removed |

**Modified files:**

| File | Change |
|---|---|
| `src/g1_agent/g1_agent/harness/loop.py` | Remove `RobotInterface`/`RosBridge` imports, receive service clients instead |
| `src/g1_agent/g1_agent/low_level/executor.py` | Replace `RobotInterface` calls with ROS service client calls, remove `Action` subclasses |
| `src/g1_agent/g1_agent/low_level/monitor.py` | Remove `RosBridge` import, receive ROS node for topic subscriptions |
| `src/g1_agent/g1_agent/low_level/prompts_low.py` | `build_tools()` accepts dynamic action list instead of hardcoded enum |
| `src/g1_agent/g1_agent/high_level/prompts.py` | `build_tools()` adds `get_objects` tool |
| `src/g1_agent/g1_agent/logger.py` | Remove `ROBOT_IP`/`CAMERA_PORT` import from `robot_interface`, accept as params |
| `src/g1_navigation_bringup/launch/g1_nav.launch.py` | Include agent and motion launch files |

---

### Task 1: Create `g1_agent_msgs` package

**Files:**
- Create: `src/g1_agent_msgs/srv/Describe.srv`
- Create: `src/g1_agent_msgs/srv/ExecuteMotion.srv`
- Create: `src/g1_agent_msgs/srv/GetObjects.srv`
- Create: `src/g1_agent_msgs/CMakeLists.txt`
- Create: `src/g1_agent_msgs/package.xml`

- [ ] **Step 1: Create the package directory structure**

```bash
mkdir -p src/g1_agent_msgs/srv
```

- [ ] **Step 2: Create Describe.srv**

Create `src/g1_agent_msgs/srv/Describe.srv`:

```
# Request (empty)
---
# Response
string name
string description
string[] actions
string[] action_descriptions
```

- [ ] **Step 3: Create ExecuteMotion.srv**

Create `src/g1_agent_msgs/srv/ExecuteMotion.srv`:

```
string action
string parameters_json
---
bool success
string message
```

- [ ] **Step 4: Create GetObjects.srv**

Create `src/g1_agent_msgs/srv/GetObjects.srv`:

```
bool include_coordinates
---
string[] labels
string[] descriptions
float64[] x
float64[] y
```

- [ ] **Step 5: Create CMakeLists.txt**

Create `src/g1_agent_msgs/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.8)
project(g1_agent_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/Describe.srv"
  "srv/ExecuteMotion.srv"
  "srv/GetObjects.srv"
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
```

- [ ] **Step 6: Create package.xml**

Create `src/g1_agent_msgs/package.xml`:

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>g1_agent_msgs</name>
  <version>0.1.0</version>
  <description>Service definitions for G1 agent: Describe, ExecuteMotion, GetObjects</description>
  <maintainer email="engram@todo.todo">engram</maintainer>
  <license>Apache-2.0</license>

  <buildtool_depend>ament_cmake</buildtool_depend>
  <buildtool_depend>rosidl_default_generators</buildtool_depend>

  <exec_depend>rosidl_default_runtime</exec_depend>

  <member_of_group>rosidl_interface_packages</member_of_group>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

- [ ] **Step 7: Build and verify**

```bash
cd /home/engram/workareas/agent_design
colcon build --packages-select g1_agent_msgs
source install/setup.bash
ros2 interface show g1_agent_msgs/srv/Describe
ros2 interface show g1_agent_msgs/srv/ExecuteMotion
ros2 interface show g1_agent_msgs/srv/GetObjects
```

Expected: All three services display their request/response fields.

- [ ] **Step 8: Commit**

```bash
git add src/g1_agent_msgs/
git commit -m "feat: add g1_agent_msgs package with Describe, ExecuteMotion, GetObjects services"
```

---

### Task 2: Create `motion_primitives` package scaffold

**Files:**
- Create: `src/motion_primitives/motion_primitives/__init__.py`
- Create: `src/motion_primitives/config/holosama.yaml`
- Create: `src/motion_primitives/launch/motion.launch.xml`
- Create: `src/motion_primitives/setup.py`
- Create: `src/motion_primitives/setup.cfg`
- Create: `src/motion_primitives/package.xml`
- Create: `src/motion_primitives/resource/motion_primitives`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p src/motion_primitives/motion_primitives
mkdir -p src/motion_primitives/config
mkdir -p src/motion_primitives/launch
mkdir -p src/motion_primitives/resource
touch src/motion_primitives/motion_primitives/__init__.py
touch src/motion_primitives/resource/motion_primitives
```

- [ ] **Step 2: Create package.xml**

Create `src/motion_primitives/package.xml`:

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>motion_primitives</name>
  <version>0.1.0</version>
  <description>Motion backend nodes for G1 robot (HoloSoma controller, future IL models)</description>
  <maintainer email="engram@todo.todo">engram</maintainer>
  <license>Apache-2.0</license>

  <depend>rclpy</depend>
  <depend>g1_agent_msgs</depend>

  <test_depend>ament_copyright</test_depend>
  <test_depend>ament_flake8</test_depend>
  <test_depend>ament_pep257</test_depend>
  <test_depend>python3-pytest</test_depend>

  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
```

- [ ] **Step 3: Create setup.cfg**

Create `src/motion_primitives/setup.cfg`:

```ini
[develop]
script_dir=$base/lib/motion_primitives
[install]
install_scripts=$base/lib/motion_primitives
```

- [ ] **Step 4: Create setup.py**

Create `src/motion_primitives/setup.py`:

```python
import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'motion_primitives'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='engram',
    maintainer_email='engram@todo.todo',
    description='Motion backend nodes for G1 robot',
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'holosama_controller_node = motion_primitives.holosama_controller_node:main',
        ],
    },
)
```

- [ ] **Step 5: Create config/holosama.yaml**

Create `src/motion_primitives/config/holosama.yaml`:

```yaml
holosama_controller_node:
  ros__parameters:
    robot_ip: "192.168.123.164"
    dds_interface: "enP8p1s0"
    camera_port: 5555
```

- [ ] **Step 6: Create launch/motion.launch.xml**

Create `src/motion_primitives/launch/motion.launch.xml`:

```xml
<launch>
  <node pkg="motion_primitives" exec="holosama_controller_node" name="holosama_controller_node" output="screen">
    <param from="$(find-pkg-share motion_primitives)/config/holosama.yaml"/>
  </node>
</launch>
```

- [ ] **Step 7: Commit**

```bash
git add src/motion_primitives/
git commit -m "feat: add motion_primitives package scaffold"
```

---

### Task 3: Implement `holosama_controller_node`

**Files:**
- Create: `src/motion_primitives/motion_primitives/holosama_controller_node.py`

- [ ] **Step 1: Write the node**

Create `src/motion_primitives/motion_primitives/holosama_controller_node.py`:

```python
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
```

- [ ] **Step 2: Build and verify the package compiles**

```bash
colcon build --packages-select g1_agent_msgs motion_primitives
source install/setup.bash
```

Expected: Build succeeds.

- [ ] **Step 3: Commit**

```bash
git add src/motion_primitives/motion_primitives/holosama_controller_node.py
git commit -m "feat: implement holosama_controller_node with Describe and ExecuteMotion services"
```

---

### Task 4: Move `agent/` into `g1_agent` package and create scaffold

**Files:**
- Create: `src/g1_agent/setup.py`
- Create: `src/g1_agent/setup.cfg`
- Create: `src/g1_agent/package.xml`
- Create: `src/g1_agent/resource/g1_agent`
- Create: `src/g1_agent/config/agent.yaml`
- Create: `src/g1_agent/launch/agent.launch.xml`
- Move: `agent/` → `src/g1_agent/g1_agent/`

- [ ] **Step 1: Create package scaffold**

```bash
mkdir -p src/g1_agent/g1_agent
mkdir -p src/g1_agent/config
mkdir -p src/g1_agent/launch
mkdir -p src/g1_agent/resource
mkdir -p src/g1_agent/test
touch src/g1_agent/resource/g1_agent
```

- [ ] **Step 2: Move agent source tree**

```bash
cp -r agent/harness src/g1_agent/g1_agent/harness
cp -r agent/high_level src/g1_agent/g1_agent/high_level
cp -r agent/low_level src/g1_agent/g1_agent/low_level
cp agent/logger.py src/g1_agent/g1_agent/logger.py
cp agent/__init__.py src/g1_agent/g1_agent/__init__.py
cp -r agent/test/* src/g1_agent/test/
```

- [ ] **Step 3: Create package.xml**

Create `src/g1_agent/package.xml`:

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>g1_agent</name>
  <version>0.1.0</version>
  <description>G1 agent node: LLM planner, voice, memory, dynamic backend discovery</description>
  <maintainer email="engram@todo.todo">engram</maintainer>
  <license>Apache-2.0</license>

  <depend>rclpy</depend>
  <depend>g1_agent_msgs</depend>

  <test_depend>ament_copyright</test_depend>
  <test_depend>ament_flake8</test_depend>
  <test_depend>ament_pep257</test_depend>
  <test_depend>python3-pytest</test_depend>

  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
```

- [ ] **Step 4: Create setup.cfg**

Create `src/g1_agent/setup.cfg`:

```ini
[develop]
script_dir=$base/lib/g1_agent
[install]
install_scripts=$base/lib/g1_agent
```

- [ ] **Step 5: Create setup.py**

Create `src/g1_agent/setup.py`:

```python
import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'g1_agent'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='engram',
    maintainer_email='engram@todo.todo',
    description='G1 agent node: LLM planner, voice, memory, dynamic backend discovery',
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'agent_node = g1_agent.agent_node:main',
        ],
    },
)
```

- [ ] **Step 6: Create config/agent.yaml**

Create `src/g1_agent/config/agent.yaml`:

```yaml
agent_node:
  ros__parameters:
    model: "gemini-robotics-er-1.6-preview"
    replan_interval: 2.0
    log_level: "INFO"
```

- [ ] **Step 7: Create launch/agent.launch.xml**

Create `src/g1_agent/launch/agent.launch.xml`:

```xml
<launch>
  <node pkg="g1_agent" exec="agent_node" name="agent_node" output="screen">
    <param from="$(find-pkg-share g1_agent)/config/agent.yaml"/>
  </node>
</launch>
```

- [ ] **Step 8: Commit**

```bash
git add src/g1_agent/
git commit -m "feat: create g1_agent package scaffold, move agent source tree"
```

---

### Task 5: Rewrite imports from `agent.*` to `g1_agent.*`

All moved files still use `from agent.xxx` imports. These must become `from g1_agent.xxx`.

**Files:**
- Modify: All `.py` files under `src/g1_agent/g1_agent/`
- Modify: All `.py` files under `src/g1_agent/test/`

- [ ] **Step 1: Rename all imports in source files**

Run this sed command from the repo root:

```bash
find src/g1_agent -name "*.py" -not -path "*__pycache__*" -exec sed -i 's/from agent\./from g1_agent./g; s/import agent\./import g1_agent./g' {} +
```

- [ ] **Step 2: Verify no stale `agent.` imports remain**

```bash
grep -rn "from agent\.\|import agent\." src/g1_agent/ --include="*.py" | grep -v __pycache__
```

Expected: No output (all imports renamed).

- [ ] **Step 3: Commit**

```bash
cd src/g1_agent && git add -A && cd ../..
git commit -m "refactor: rename agent.* imports to g1_agent.* across all moved files"
```

---

### Task 6: Rewrite `executor.py` — replace `RobotInterface` with ROS service client

The executor currently imports `RobotInterface` and calls hardware methods directly. It needs to call the backend's `~/execute` service instead. The `Action` subclasses (`WalkAction`, `RotateAction`, etc.) that encode hardware commands get removed — the controller node now handles that.

**Files:**
- Modify: `src/g1_agent/g1_agent/low_level/executor.py`

- [ ] **Step 1: Rewrite executor.py**

Replace the full contents of `src/g1_agent/g1_agent/low_level/executor.py` with:

```python
import json
import logging
import threading
import time

from g1_agent.low_level.monitor import ActionStatus, Monitor

logger = logging.getLogger(__name__)


class ActionHandle:

    def __init__(self):
        self.done = threading.Event()
        self.status: ActionStatus = ActionStatus.RUNNING
        self._lock = threading.Lock()

    def complete(self, status: ActionStatus) -> bool:
        with self._lock:
            if self.done.is_set():
                return False
            self.status = status
            self.done.set()
            return True


class ActionExecutor:
    """Dispatches motion commands via a ROS service client.

    The service_call_fn is injected by agent_node — it calls the
    appropriate backend's ~/execute service synchronously and returns
    (success: bool, message: str).
    """

    def __init__(self, service_call_fn, monitor: Monitor):
        self._call = service_call_fn
        self._monitor = monitor
        self._current_cancel: threading.Event | None = None
        self._current_handle: ActionHandle = ActionHandle()
        self._lock = threading.Lock()

    def get_active_motion(self) -> str:
        return self._monitor.get_active_motion()

    def submit_motion(self, motion: str, parameters: dict | None = None) -> ActionHandle:
        if motion == self._monitor.get_active_motion():
            self._current_handle = ActionHandle()
            return self._current_handle

        self._monitor.set_active_motion(motion)
        self._current_handle = self._submit(motion, parameters or {})
        return self._current_handle

    def stop(self) -> None:
        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            self._current_cancel = None
        self._call("stop", "{}")

    def _submit(self, motion: str, parameters: dict) -> ActionHandle:
        handle = ActionHandle()

        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            cancel_event = threading.Event()
            self._current_cancel = cancel_event

        thread = threading.Thread(
            target=self._run_and_monitor,
            args=(motion, parameters, cancel_event, handle),
            daemon=True,
            name=f"action-{motion}",
        )
        thread.start()
        return handle

    def _run_and_monitor(
        self,
        motion: str,
        parameters: dict,
        cancel_event: threading.Event,
        handle: ActionHandle,
    ) -> None:
        monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(cancel_event, handle),
            daemon=True,
            name="monitor-poll",
        )
        monitor_thread.start()

        try:
            while not cancel_event.is_set():
                params_json = json.dumps(parameters)
                success, message = self._call(motion, params_json)
                if not success:
                    logger.warning("Execute service returned failure: %s", message)
                    cancel_event.set()
                    handle.complete(ActionStatus.FAILED)
                    return
                time.sleep(0.05)
        except Exception:
            logger.exception("Action %s failed", motion)
            cancel_event.set()
            handle.complete(ActionStatus.FAILED)
            return

        handle.complete(ActionStatus.DONE)

    def _monitor_loop(self, cancel_event: threading.Event, handle: ActionHandle) -> None:
        while not cancel_event.is_set():
            status = self._monitor.check()
            if status == ActionStatus.FAILED:
                logger.warning("Monitor detected failure, cancelling action")
                cancel_event.set()
                handle.complete(ActionStatus.FAILED)
                return
            if status == ActionStatus.DONE:
                cancel_event.set()
                handle.complete(ActionStatus.DONE)
                return
            time.sleep(0.05)
```

- [ ] **Step 2: Commit**

```bash
git add src/g1_agent/g1_agent/low_level/executor.py
git commit -m "refactor: rewrite executor to dispatch motions via ROS service client"
```

---

### Task 7: Rewrite `monitor.py` — remove `RosBridge` dependency

The monitor currently imports `RosBridge` and `RobotState`. It needs to work without `RosBridge`, receiving robot state through a simpler interface that `agent_node` can feed from ROS topic subscriptions.

**Files:**
- Modify: `src/g1_agent/g1_agent/low_level/monitor.py`

- [ ] **Step 1: Rewrite monitor.py**

Replace the full contents of `src/g1_agent/g1_agent/low_level/monitor.py` with:

```python
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ActionStatus(Enum):
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"


@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    nearest_obstacle_distance: float = float("inf")
    nearest_obstacle_angle: float = 0.0
    joint_fault: bool = False
    nav_status: str = "idle"


class Monitor:
    """Polls robot state and decides if the current action is healthy.

    Robot state is updated externally via update_state() — called by
    agent_node from ROS topic callbacks.
    """

    def __init__(self):
        self._state = RobotState()
        self._active_motion: str = "stop"

    def update_state(self, state: RobotState) -> None:
        self._state = state

    def set_active_motion(self, motion: str) -> None:
        self._active_motion = motion

    def get_active_motion(self) -> str:
        return self._active_motion

    def check(self) -> ActionStatus:
        state = self._state

        if self._check_critical_fault(state):
            return ActionStatus.FAILED

        if self._active_motion in ("walk", "walk_to"):
            if self._check_walk_fault(state):
                return ActionStatus.FAILED

        if self._active_motion == "nav_goal":
            return self._check_nav_status(state)

        return ActionStatus.RUNNING

    def _check_critical_fault(self, state: RobotState) -> bool:
        # TODO: implement thresholds
        return False

    def _check_walk_fault(self, state: RobotState) -> bool:
        # TODO: implement thresholds
        return False

    def _check_nav_status(self, state: RobotState) -> ActionStatus:
        # TODO: map nav2 statuses to ActionStatus
        return ActionStatus.RUNNING
```

- [ ] **Step 2: Commit**

```bash
git add src/g1_agent/g1_agent/low_level/monitor.py
git commit -m "refactor: decouple monitor from RosBridge, accept state via update_state()"
```

---

### Task 8: Update `prompts_low.py` — dynamic tool schema

The low-level prompt currently hardcodes the motion enum. It needs to accept a dynamic action list from discovered backends.

**Files:**
- Modify: `src/g1_agent/g1_agent/low_level/prompts_low.py`

- [ ] **Step 1: Rewrite build_tools() to accept dynamic actions**

Replace the full contents of `src/g1_agent/g1_agent/low_level/prompts_low.py` with:

```python
"""Prompt assembly for the low-level movement agent.

The low-level agent picks atomic motion commands to execute a given subtask.
It receives the subtask, camera frame, and memory state. No audio — voice
is the high-level planner's concern.
"""

import numpy as np
from google.genai import types

from g1_agent.high_level.prompts import image_part


SYSTEM_PROMPT = """\
You are the low-level movement controller for a Unitree G1 humanoid robot. \
You have a head-mounted camera and legs. A high-level planner gives you subtasks \
to execute using motion commands.

Each cycle you receive:
  - Your current SUBTASK (what you need to accomplish).
  - A camera image (what you see right now).
  - Your MEMORY (position, recent action history, spatial map).

You must respond with exactly one call to the `act` tool:

  motion: A locomotion or gesture command from the available actions.

  done: Set to true when you believe the subtask is complete (based on what you \
see and the completion hint). Set to false otherwise.

RULES:
  1. OBSTACLE AVOIDANCE IS MANDATORY. If you see an obstacle directly ahead, \
stop or rotate regardless of your subtask.
  2. COMMIT to movement. Do not alternate walk/stop without reason.
  3. Use "stop" only when: (a) subtask is done, (b) an obstacle is ahead, \
or (c) you need to observe before acting.
  4. If an action just failed (visible in ACTION HISTORY), try a different motion.
  5. You CANNOT speak. If something is wrong, set done=true so the high-level \
planner can decide what to say.\
"""


def build_tools(available_actions: list[tuple[str, str]]) -> list:
    """Build Gemini tool declarations from discovered backend actions.

    available_actions: list of (action_name, action_description) tuples
        collected from backend ~/describe services.
    """
    action_names = [name for name, _ in available_actions]

    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="act",
                description="Issue a motion command and signal whether the subtask is complete.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "motion": types.Schema(
                            type=types.Type.STRING,
                            enum=action_names,
                            description="A motion command. Available: " + ", ".join(
                                f'"{n}" ({d})' for n, d in available_actions
                            ),
                        ),
                        "done": types.Schema(
                            type=types.Type.BOOLEAN,
                            description="True if the subtask is complete.",
                        ),
                    },
                    required=["motion", "done"],
                ),
            ),
        ])
    ]


def build_prompt(
    subtask: str,
    memory_text: str,
    frame: np.ndarray | None,
) -> list[types.Part]:
    parts = [
        types.Part.from_text(text=f"[CURRENT SUBTASK] {subtask}"),
        types.Part.from_text(text=memory_text),
    ]
    if frame is not None:
        parts.append(image_part(frame))
    return parts
```

- [ ] **Step 2: Update LowLevelAgent to accept dynamic actions**

Edit `src/g1_agent/g1_agent/low_level/low_level_agent.py`. The `initialize()` method needs to accept `available_actions` and pass them to `build_tools()`:

Replace:

```python
    def initialize(self) -> None:
        self._client = genai.Client(api_key=self._api_key)
        self._config = types.GenerateContentConfig(
            system_instruction=prompts_low.SYSTEM_PROMPT,
            tools=prompts_low.build_tools(),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
        )
        logger.info("LowLevelAgent initialized with model %s", self._model_name)
```

With:

```python
    def initialize(self, available_actions: list[tuple[str, str]] | None = None) -> None:
        self._client = genai.Client(api_key=self._api_key)
        if available_actions is None:
            available_actions = [
                ("stop", "Stop all movement"),
                ("walk", "Walk forward"),
                ("rotate_left", "Rotate left"),
                ("rotate_right", "Rotate right"),
            ]
        self._config = types.GenerateContentConfig(
            system_instruction=prompts_low.SYSTEM_PROMPT,
            tools=prompts_low.build_tools(available_actions),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
        )
        logger.info("LowLevelAgent initialized with model %s (actions: %s)",
                     self._model_name, [a[0] for a in available_actions])
```

- [ ] **Step 3: Commit**

```bash
git add src/g1_agent/g1_agent/low_level/prompts_low.py src/g1_agent/g1_agent/low_level/low_level_agent.py
git commit -m "refactor: make low-level tool schema dynamic from discovered backend actions"
```

---

### Task 9: Update `prompts.py` — add `get_objects` tool for SLAM

**Files:**
- Modify: `src/g1_agent/g1_agent/high_level/prompts.py`

- [ ] **Step 1: Add get_objects to build_tools()**

In `src/g1_agent/g1_agent/high_level/prompts.py`, replace the `build_tools()` function:

Replace:

```python
def build_tools() -> list:
    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="plan",
                description=(
                    "Issue a subtask, speech, or both. Optionally update objective."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "subtask": types.Schema(
                            type=types.Type.OBJECT,
                            nullable=True,
                            description="A task to delegate to the low-level movement agent.",
                            properties={
                                "description": types.Schema(
                                    type=types.Type.STRING,
                                    description="What the low-level agent should do.",
                                ),
                                "completion_hint": types.Schema(
                                    type=types.Type.STRING,
                                    description="How to know the subtask is done.",
                                ),
                            },
                        ),
                        "speech": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="A sentence to say aloud. Can accompany a subtask.",
                        ),
                        "objective": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="Optional. Full replacement of your current objective.",
                        ),
                        "user_said": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="If you heard voice input, transcribe what the user said.",
                        ),
                    },
                ),
            ),
        ])
    ]
```

With:

```python
def build_tools() -> list:
    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="plan",
                description=(
                    "Issue a subtask, speech, or both. Optionally update objective."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "subtask": types.Schema(
                            type=types.Type.OBJECT,
                            nullable=True,
                            description="A task to delegate to the low-level movement agent.",
                            properties={
                                "description": types.Schema(
                                    type=types.Type.STRING,
                                    description="What the low-level agent should do.",
                                ),
                                "completion_hint": types.Schema(
                                    type=types.Type.STRING,
                                    description="How to know the subtask is done.",
                                ),
                            },
                        ),
                        "speech": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="A sentence to say aloud. Can accompany a subtask.",
                        ),
                        "objective": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="Optional. Full replacement of your current objective.",
                        ),
                        "user_said": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="If you heard voice input, transcribe what the user said.",
                        ),
                    },
                ),
            ),
            types.FunctionDeclaration(
                name="get_objects",
                description=(
                    "Query SLAM for known objects and landmarks. Returns semantic labels "
                    "and descriptions of objects the robot has observed."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={},
                ),
            ),
        ])
    ]
```

- [ ] **Step 2: Update SYSTEM_PROMPT to mention get_objects**

In the same file, add to the end of `SYSTEM_PROMPT` (before the closing `"""`):

Replace:

```python
  10. When you hear voice input, always fill user_said with what the user said. \
This builds conversation history. Be accurate and concise.\
"""
```

With:

```python
  10. When you hear voice input, always fill user_said with what the user said. \
This builds conversation history. Be accurate and concise.

TOOLS:
  11. You can call get_objects to query SLAM for known objects and landmarks. \
Use this when you need to know what locations or objects are available for navigation \
or interaction. The response provides semantic labels and descriptions.\
"""
```

- [ ] **Step 3: Commit**

```bash
git add src/g1_agent/g1_agent/high_level/prompts.py
git commit -m "feat: add get_objects tool to high-level planner for SLAM queries"
```

---

### Task 10: Update `loop.py` — remove `RobotInterface`/`RosBridge` dependencies

The agent loop currently imports `RobotInterface` and `RosBridge` and calls their methods directly. After this change it receives callable functions injected by `agent_node`.

**Files:**
- Modify: `src/g1_agent/g1_agent/harness/loop.py`

- [ ] **Step 1: Rewrite loop.py constructor and imports**

In `src/g1_agent/g1_agent/harness/loop.py`:

Replace the imports and constructor:

```python
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from g1_agent.high_level.memory import Memory, SlamSnapshot
from g1_agent.high_level.planner import HighLevelPlanner
from g1_agent.high_level.task import PlanResult, Subtask
from g1_agent.interaction.robot_interface import RobotInterface
from g1_agent.interaction.ros_bridge import RosBridge
from g1_agent.low_level.executor import ActionExecutor
from g1_agent.low_level.low_level_agent import LowLevelAgent
from g1_agent.logger import DashboardServer

logger = logging.getLogger(__name__)


class AgentLoop:

    def __init__(
        self,
        planner: HighLevelPlanner,
        low_level: LowLevelAgent,
        executor: ActionExecutor,
        robot: RobotInterface,
        listener,
        memory: Memory,
        ros_bridge: RosBridge,
        dashboard: DashboardServer,
        replan_interval: float = 5.0,
        voice_poll_interval: float = 0.1,
    ):
        self._planner = planner
        self._low_level = low_level
        self._executor = executor
        self._robot = robot
        self._listener = listener
        self._memory = memory
        self._ros_bridge = ros_bridge
        self._dashboard = dashboard
        self._replan_interval = replan_interval
        self._voice_poll_interval = voice_poll_interval
        self._shutdown = False
        self._replan_now = threading.Event()
        self._planner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._generation = 0
        self._gen_lock = threading.Lock()
```

With:

```python
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

from g1_agent.high_level.memory import Memory
from g1_agent.high_level.planner import HighLevelPlanner
from g1_agent.high_level.task import PlanResult, Subtask
from g1_agent.low_level.executor import ActionExecutor
from g1_agent.low_level.low_level_agent import LowLevelAgent
from g1_agent.logger import DashboardServer

logger = logging.getLogger(__name__)


class AgentLoop:

    def __init__(
        self,
        planner: HighLevelPlanner,
        low_level: LowLevelAgent,
        executor: ActionExecutor,
        get_camera_frame_fn: Callable,
        speak_fn: Callable,
        listener,
        memory: Memory,
        dashboard: DashboardServer,
        replan_interval: float = 5.0,
        voice_poll_interval: float = 0.1,
    ):
        self._planner = planner
        self._low_level = low_level
        self._executor = executor
        self._get_camera_frame = get_camera_frame_fn
        self._speak = speak_fn
        self._listener = listener
        self._memory = memory
        self._dashboard = dashboard
        self._replan_interval = replan_interval
        self._voice_poll_interval = voice_poll_interval
        self._shutdown = False
        self._replan_now = threading.Event()
        self._planner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._generation = 0
        self._gen_lock = threading.Lock()
```

- [ ] **Step 2: Replace `self._robot` usages in the loop**

In the same file, replace all `self._robot.get_camera_frame()` with `self._get_camera_frame()` and `self._robot.speak(...)` with `self._speak(...)`:

Replace `self._robot.get_camera_frame()` (3 occurrences) with `self._get_camera_frame()`:

```
frame = self._robot.get_camera_frame()
```
→
```
frame = self._get_camera_frame()
```

Replace `self._robot.speak` usage in `_apply_plan_result`:

```python
                threading.Thread(target=self._robot.speak, args=(result.speech,), daemon=True, name="tts").start()
            else:
                self._robot.speak(result.speech)
```
→
```python
                threading.Thread(target=self._speak, args=(result.speech,), daemon=True, name="tts").start()
            else:
                self._speak(result.speech)
```

- [ ] **Step 3: Remove `_refresh_slam` method**

Delete the `_refresh_slam` method entirely. Remove all calls to `self._refresh_slam()` in the file (3 occurrences: once in `_high_level_tick` at the top, once in the voice-during-planner block, and once in `_low_level_tick`).

The SLAM data will now come through the `get_objects` tool call flow handled by `agent_node`.

- [ ] **Step 4: Commit**

```bash
git add src/g1_agent/g1_agent/harness/loop.py
git commit -m "refactor: decouple AgentLoop from RobotInterface/RosBridge, use injected callables"
```

---

### Task 11: Update `logger.py` — remove `robot_interface` import

**Files:**
- Modify: `src/g1_agent/g1_agent/logger.py`

- [ ] **Step 1: Remove the import and use constructor params**

In `src/g1_agent/g1_agent/logger.py`:

Replace:

```python
from g1_agent.interaction.robot_interface import CAMERA_PORT, ROBOT_IP
```

With nothing (delete the line).

The `DashboardServer.__init__` already accepts `camera_host` and `camera_port` as params with defaults. Change the defaults to string literals:

Replace:

```python
    def __init__(self, camera_host=ROBOT_IP, camera_port=CAMERA_PORT,
                 dashboard_port=DASHBOARD_PORT, memory=None):
```

With:

```python
    def __init__(self, camera_host="192.168.123.164", camera_port=5555,
                 dashboard_port=DASHBOARD_PORT, memory=None):
```

- [ ] **Step 2: Commit**

```bash
git add src/g1_agent/g1_agent/logger.py
git commit -m "refactor: remove robot_interface import from logger, use literal defaults"
```

---

### Task 12: Delete old `agent/interaction/` and `agent/harness/main.py`

**Files:**
- Delete: `agent/interaction/robot_interface.py`
- Delete: `agent/interaction/ros_bridge.py`
- Delete: `agent/interaction/__init__.py`
- Delete: `agent/harness/main.py`

- [ ] **Step 1: Remove the files**

```bash
rm agent/interaction/robot_interface.py
rm agent/interaction/ros_bridge.py
rm agent/interaction/__init__.py
rmdir agent/interaction
rm agent/harness/main.py
```

- [ ] **Step 2: Commit**

```bash
git add -A agent/interaction agent/harness/main.py
git commit -m "chore: delete RobotInterface, RosBridge, and old main.py (replaced by ROS nodes)"
```

---

### Task 13: Write `agent_node.py` — the ROS 2 entry point

This is the main node that replaces `main.py`. It initializes all subsystems, discovers backends, and wires everything together.

**Files:**
- Create: `src/g1_agent/g1_agent/agent_node.py`

- [ ] **Step 1: Write agent_node.py**

Create `src/g1_agent/g1_agent/agent_node.py`:

```python
import logging
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from openai import OpenAI
from unitree_sdk2py.core.channel import ChannelFactoryInitialize as DDSChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

from g1_agent_msgs.srv import Describe, ExecuteMotion

from g1_agent.high_level.memory import Memory, MemoryIO
from g1_agent.high_level.planner import HighLevelPlanner
from g1_agent.low_level.executor import ActionExecutor
from g1_agent.low_level.low_level_agent import LowLevelAgent
from g1_agent.low_level.monitor import Monitor
from g1_agent.harness.loop import AgentLoop
from g1_agent.harness.voice import RemoteVoiceListener, TypedVoiceListener, VoiceListener
from g1_agent.logger import DashboardServer

logger = logging.getLogger(__name__)

DDS_INTERFACE = "enP8p1s0"
ROBOT_IP = "192.168.123.164"
CAMERA_PORT = 5555
CAMERA_STREAM_NAME = "head_camera"


class AgentNode(Node):

    def __init__(self):
        super().__init__('agent_node')

        self.declare_parameter('model', 'gemini-robotics-er-1.6-preview')
        self.declare_parameter('replan_interval', 2.0)
        self.declare_parameter('log_level', 'INFO')

        model = self.get_parameter('model').get_parameter_value().string_value
        replan_interval = self.get_parameter('replan_interval').get_parameter_value().double_value
        log_level = self.get_parameter('log_level').get_parameter_value().string_value

        logging.basicConfig(
            level=getattr(logging, log_level),
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            force=True,
        )
        for name in ["httpx", "openai", "google", "urllib3", "cyclonedds",
                      "lerobot", "unitree_sdk2py", "httpcore"]:
            logging.getLogger(name).setLevel(logging.WARNING)

        openai_key = os.environ.get("OPENAI_API_KEY")
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if not openai_key:
            self.get_logger().fatal("OPENAI_API_KEY environment variable not set")
            sys.exit(1)
        if not gemini_key:
            self.get_logger().fatal("GEMINI_API_KEY environment variable not set")
            sys.exit(1)

        DDSChannelFactoryInitialize(0, DDS_INTERFACE)

        self._init_tts(openai_key)
        self._init_camera()

        self._backend_clients: dict[str, rclpy.client.Client] = {}
        available_actions = self._discover_backends()

        planner = HighLevelPlanner(gemini_api_key=gemini_key, model=model)
        planner.initialize()
        self.get_logger().info("High-level planner initialized")

        low_level = LowLevelAgent(gemini_api_key=gemini_key, model=model)
        low_level.initialize(available_actions=available_actions)
        self.get_logger().info("Low-level agent initialized")

        # TODO: support --type-as-voice and --mic-server via ROS params
        listener = TypedVoiceListener()
        listener.start()
        self.get_logger().info("Voice listener started")

        monitor = Monitor()
        executor = ActionExecutor(
            service_call_fn=self._execute_motion,
            monitor=monitor,
        )

        memory_io = MemoryIO(root="artifacts/memory")
        memory = Memory(io=memory_io)

        dashboard = DashboardServer(
            camera_host=ROBOT_IP,
            camera_port=CAMERA_PORT,
            memory=memory,
        )
        dashboard.start()
        self.get_logger().info("Dashboard started at http://0.0.0.0:8080")

        self._loop = AgentLoop(
            planner=planner,
            low_level=low_level,
            executor=executor,
            get_camera_frame_fn=self.get_camera_frame,
            speak_fn=self.speak,
            listener=listener,
            memory=memory,
            dashboard=dashboard,
            replan_interval=replan_interval,
        )

        self._loop.run()
        self.get_logger().info("Agent loop started")

    def _discover_backends(self) -> list[tuple[str, str]]:
        """Scan for nodes offering ~/describe services, call each, collect actions."""
        all_actions: list[tuple[str, str]] = []

        service_names_and_types = self.get_service_names_and_types()
        describe_services = [
            (name, types) for name, types in service_names_and_types
            if name.endswith('/describe')
            and 'g1_agent_msgs/srv/Describe' in types
        ]

        if not describe_services:
            self.get_logger().warn(
                "No backend ~/describe services found, waiting 5s and retrying..."
            )
            time.sleep(5.0)
            service_names_and_types = self.get_service_names_and_types()
            describe_services = [
                (name, types) for name, types in service_names_and_types
                if name.endswith('/describe')
                and 'g1_agent_msgs/srv/Describe' in types
            ]

        for service_name, _ in describe_services:
            client = self.create_client(Describe, service_name)
            if not client.wait_for_service(timeout_sec=5.0):
                self.get_logger().warn("Timeout waiting for %s", service_name)
                continue

            request = Describe.Request()
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)

            if future.result() is None:
                self.get_logger().warn("No response from %s", service_name)
                continue

            resp = future.result()
            self.get_logger().info(
                "Discovered backend: %s (%d actions)", resp.name, len(resp.actions)
            )

            execute_service = service_name.replace('/describe', '/execute')
            execute_client = self.create_client(ExecuteMotion, execute_service)
            if execute_client.wait_for_service(timeout_sec=5.0):
                self._backend_clients[resp.name] = execute_client
            else:
                self.get_logger().warn("No ~/execute service for %s", resp.name)
                continue

            for action, desc in zip(resp.actions, resp.action_descriptions):
                all_actions.append((action, desc))

        self.get_logger().info("Discovery complete: %d total actions from %d backends",
                               len(all_actions), len(self._backend_clients))
        return all_actions

    def _execute_motion(self, action: str, parameters_json: str) -> tuple[bool, str]:
        """Call the first available backend's ~/execute service."""
        for name, client in self._backend_clients.items():
            if not client.service_is_ready():
                continue
            request = ExecuteMotion.Request()
            request.action = action
            request.parameters_json = parameters_json
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
            if future.result() is not None:
                resp = future.result()
                return (resp.success, resp.message)
            else:
                logger.warning("No response from backend %s", name)
        return (False, "No available backend")

    def _init_tts(self, openai_key: str) -> None:
        self._openai_client = OpenAI(api_key=openai_key)
        self._audio_client = AudioClient()
        self._audio_client.SetTimeout(10.0)
        self._audio_client.Init()
        self._audio_client.SetVolume(100)
        self.get_logger().info("TTS initialized (OpenAI + AudioClient)")

    def _init_camera(self) -> None:
        from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig
        from lerobot.cameras.zmq.camera_zmq import ZMQCamera
        logging.getLogger("lerobot.cameras.zmq.camera_zmq").setLevel(logging.ERROR)
        cam_cfg = ZMQCameraConfig(
            server_address=ROBOT_IP,
            port=CAMERA_PORT,
            camera_name=CAMERA_STREAM_NAME,
            width=640, height=480, fps=30,
        )
        self._camera = ZMQCamera(cam_cfg)
        self._camera.connect()
        self.get_logger().info("ZMQ camera connected")

    def get_camera_frame(self, timeout: float = 5.0) -> np.ndarray | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = self._camera.async_read()
            if frame is not None and isinstance(frame, np.ndarray):
                return frame
            time.sleep(0.1)
        self.get_logger().warn("Camera frame timeout after %.1fs", timeout)
        return None

    def speak(self, text: str) -> float:
        if self._openai_client is None or self._audio_client is None:
            self.get_logger().warn("TTS not available, cannot speak: %s", text)
            return 0.0

        stream_id = str(int(time.time() * 1000))
        total_16k_bytes = 0
        buf = b""
        CHUNK_24K = 48000

        with self._openai_client.audio.speech.with_streaming_response.create(
            model="tts-1",
            voice="nova",
            input=text,
            response_format="pcm",
        ) as response:
            for data in response.iter_bytes():
                buf += data
                while len(buf) >= CHUNK_24K:
                    pcm_16k = self._resample_24k_to_16k(buf[:CHUNK_24K])
                    buf = buf[CHUNK_24K:]
                    ret, _ = self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
                    if ret != 0:
                        self.get_logger().warn("PlayStream failed: code=%d", ret)
                    total_16k_bytes += len(pcm_16k)
                    time.sleep(len(pcm_16k) / (16000 * 2))

        if len(buf) >= 2:
            pcm_16k = self._resample_24k_to_16k(buf)
            self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
            total_16k_bytes += len(pcm_16k)
            time.sleep(len(pcm_16k) / (16000 * 2))

        audio_duration = total_16k_bytes / (16000 * 2)
        self.get_logger().info("TTS: %s (%.1fs)", text, audio_duration)
        return audio_duration

    @staticmethod
    def _resample_24k_to_16k(pcm_24k: bytes) -> bytes:
        samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
        n_out = int(len(samples) * 16000 / 24000)
        if n_out == 0:
            return b""
        indices = np.linspace(0, len(samples) - 1, n_out)
        resampled = np.interp(indices, np.arange(len(samples)), samples)
        return resampled.astype(np.int16).tobytes()

    def destroy_node(self):
        self.get_logger().info("Stopping agent...")
        self._loop.stop()
        if hasattr(self, '_camera') and self._camera is not None:
            self._camera.disconnect()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Commit**

```bash
git add src/g1_agent/g1_agent/agent_node.py
git commit -m "feat: implement agent_node ROS 2 entry point with dynamic backend discovery"
```

---

### Task 14: Update `g1_navigation_bringup` — launch wiring + GetObjects stub

**Files:**
- Modify: `src/g1_navigation_bringup/launch/g1_nav.launch.py`
- Modify: `src/g1_navigation_bringup/package.xml`

- [ ] **Step 1: Add g1_agent_msgs dependency to package.xml**

In `src/g1_navigation_bringup/package.xml`, add before `</package>`:

Replace:

```xml
  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
```

With:

```xml
  <depend>g1_agent_msgs</depend>

  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
```

- [ ] **Step 2: Update g1_nav.launch.py to include agent + motion launches**

In `src/g1_navigation_bringup/launch/g1_nav.launch.py`, replace the full file:

```python
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    g1_bringup_share = get_package_share_directory("g1_navigation_bringup")

    livox_mid360_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "livox_mid360.launch.py")
        )
    )

    realsense_d435i_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "realsense_d435i.launch.py")
        )
    )

    robot_state = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "robot_state.launch.py")
        )
    )

    rtabmap_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "rtab.launch.py")
        )
    )

    motion_primitives_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("motion_primitives"),
                "launch", "motion.launch.xml",
            )
        )
    )

    agent_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("g1_agent"),
                "launch", "agent.launch.xml",
            )
        )
    )

    return LaunchDescription([
        robot_state,
        realsense_d435i_launch,
        livox_mid360_launch,
        rtabmap_launch,
        Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge',
        ),
        motion_primitives_launch,
        agent_launch,
    ])
```

- [ ] **Step 3: Commit**

```bash
git add src/g1_navigation_bringup/launch/g1_nav.launch.py src/g1_navigation_bringup/package.xml
git commit -m "feat: wire agent and motion_primitives into g1_nav master launch"
```

---

### Task 15: Update tests — fix imports and remove deleted-module references

Several test files reference deleted modules (`robot_interface`, `ros_bridge`, old `main.py` functions). Fix or remove these tests.

**Files:**
- Modify: `src/g1_agent/test/test_executor.py`
- Modify: `src/g1_agent/test/test_monitor.py`
- Modify: `src/g1_agent/test/test_continuous_motion.py`
- Modify: `src/g1_agent/test/test_with_dummy.py`
- Delete: `src/g1_agent/test/test_main.py` (tests functions that no longer exist)
- Delete: `src/g1_agent/test/test_robot_interface.py` (module deleted)

- [ ] **Step 1: Delete tests for deleted modules**

```bash
rm src/g1_agent/test/test_main.py
rm src/g1_agent/test/test_robot_interface.py
```

- [ ] **Step 2: Fix test_executor.py imports**

The executor no longer takes `RobotInterface` — it takes `service_call_fn`. Update the test to provide a mock callable.

Read the current `src/g1_agent/test/test_executor.py`, then rewrite it to match the new `ActionExecutor(service_call_fn, monitor)` constructor. Replace any `RobotInterface` mock with a simple lambda or `MagicMock` that returns `(True, "")`.

- [ ] **Step 3: Fix test_monitor.py imports**

The monitor no longer imports from `ros_bridge`. Update imports from:
```python
from g1_agent.low_level.monitor import ActionStatus, Monitor
```
(This import is already correct — just verify `RosBridge` isn't referenced. The monitor constructor is now `Monitor()` with no args.)

- [ ] **Step 4: Fix test_continuous_motion.py**

Same pattern as test_executor — replace `RobotInterface` mock with `service_call_fn` mock.

- [ ] **Step 5: Fix test_with_dummy.py**

Remove imports of `RobotState` from `g1_agent.interaction.ros_bridge`. Import `RobotState` from `g1_agent.low_level.monitor` instead. Replace `RobotInterface` usage with mock callables matching the new `AgentLoop` constructor signature.

- [ ] **Step 6: Run all tests**

```bash
cd src/g1_agent
python -m pytest test/ -v
```

Expected: All remaining tests pass (some may need further adjustment based on exact test contents).

- [ ] **Step 7: Commit**

```bash
cd ../..
git add src/g1_agent/test/
git add -A agent/  # if deleting the old agent/ directory
git commit -m "fix: update tests for new ROS service-based architecture"
```

---

### Task 16: Build all packages and verify

- [ ] **Step 1: Build everything**

```bash
colcon build --packages-select g1_agent_msgs motion_primitives g1_agent
source install/setup.bash
```

Expected: All three packages build without errors.

- [ ] **Step 2: Verify service definitions**

```bash
ros2 interface show g1_agent_msgs/srv/Describe
ros2 interface show g1_agent_msgs/srv/ExecuteMotion
ros2 interface show g1_agent_msgs/srv/GetObjects
```

Expected: All three display correctly.

- [ ] **Step 3: Verify node entry points are registered**

```bash
ros2 run motion_primitives holosama_controller_node --help 2>&1 | head -5
ros2 run g1_agent agent_node --help 2>&1 | head -5
```

Expected: No "executable not found" errors (will fail at runtime due to missing hardware, but the entry point should resolve).

- [ ] **Step 4: Commit any build fixes**

```bash
git add -A
git commit -m "fix: resolve build issues across all packages"
```

(Skip if no fixes needed.)

---

### Task 17: Clean up old `agent/` directory

After verifying everything works from the new location, remove the old `agent/` directory.

- [ ] **Step 1: Remove old agent directory**

```bash
rm -rf agent/
```

- [ ] **Step 2: Update .gitignore if needed**

Check if `.gitignore` references `agent/` paths that should now point to `src/g1_agent/`.

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "chore: remove old agent/ directory (moved to src/g1_agent/)"
```
