# ROS 2 Agent Refactor Design

## Goal

Convert the Python agent into ROS 2 nodes to:
1. Make motion backends dynamically discoverable at runtime via ROS 2 node/service discovery.
2. Split the system into separate packages: agent, motion primitives, and navigation.
3. Convert SLAM from passive memory injection into an explicit tool call the LLM invokes.

## Package Structure

Four packages under `src/`:

| Package | Build Type | Contents |
|---|---|---|
| `g1_agent_msgs` | `ament_cmake` | Shared `.srv` definitions: `Describe`, `ExecuteMotion`, `GetObjects` |
| `g1_agent` | `ament_python` | `agent_node` — LLMs, voice, memory, discovery, tool dispatch, TTS, dashboard |
| `motion_primitives` | `ament_python` | `holosama_controller_node` — lerobot UnitreeG1 + HolosomaLocomotionController |
| `g1_navigation_bringup` | existing | Unchanged nav/SLAM. Launch wiring updated to include agent + motion nodes. `GetObjects` service stub (TODO). |

### Directory Layout

```
src/
├── g1_agent_msgs/
│   ├── srv/
│   │   ├── Describe.srv
│   │   ├── ExecuteMotion.srv
│   │   └── GetObjects.srv
│   ├── CMakeLists.txt
│   └── package.xml
│
├── g1_agent/
│   ├── g1_agent/
│   │   ├── __init__.py
│   │   ├── agent_node.py          # ROS 2 node entry point (replaces main.py)
│   │   ├── harness/               # moved from agent/harness/
│   │   │   ├── loop.py
│   │   │   ├── mic_server.py
│   │   │   └── voice.py
│   │   ├── high_level/            # moved from agent/high_level/
│   │   │   ├── memory.py
│   │   │   ├── planner.py
│   │   │   ├── prompts.py
│   │   │   └── task.py
│   │   ├── low_level/             # moved from agent/low_level/
│   │   │   ├── executor.py
│   │   │   ├── low_level_agent.py
│   │   │   ├── monitor.py
│   │   │   └── prompts_low.py
│   │   └── logger.py
│   ├── config/
│   │   └── agent.yaml
│   ├── launch/
│   │   └── agent.launch.xml
│   ├── test/                      # moved from agent/test/
│   ├── setup.py
│   ├── setup.cfg
│   └── package.xml
│
├── motion_primitives/
│   ├── motion_primitives/
│   │   ├── __init__.py
│   │   └── holosama_controller_node.py
│   ├── config/
│   │   └── holosama.yaml
│   ├── launch/
│   │   └── motion.launch.xml
│   ├── setup.py
│   ├── setup.cfg
│   └── package.xml
│
├── g1_navigation_bringup/         # existing, minimal changes
│   └── ...
```

## Service Definitions (`g1_agent_msgs`)

### Describe.srv

Every backend node exposes `~/describe`. The agent calls it at startup, collects responses, and dynamically builds LLM tool schemas from them.

```
# Request (empty)
---
# Response
string name
string description
string[] actions
string[] action_descriptions
```

### ExecuteMotion.srv

Generic motion dispatch. `action` is one of the strings from the `Describe` response.

```
string action
string parameters_json
---
bool success
string message
```

### GetObjects.srv

SLAM query. High-level planner calls with `include_coordinates=false` (semantic only), low-level agent calls with `true` (semantic + spatial).

```
bool include_coordinates
---
string[] labels
string[] descriptions
float64[] x
float64[] y
```

## Node Behavior

### `holosama_controller_node`

- On startup: connects to lerobot UnitreeG1 with HolosomaLocomotionController.
- Exposes `~/describe` — returns name, description, available actions (walk, rotate_left, rotate_right, stop).
- Exposes `~/execute` — receives action + parameters_json, calls `robot.send_action()` with locomotion commands.
- Owns the hardware connection lifecycle (connect on init, disconnect on shutdown).
- Camera is NOT managed here — stays on agent side via ZMQ.

### `agent_node`

- On startup: initializes planner, low-level agent, voice listener, memory, dashboard.
- Discovery: uses ROS 2 `wait_for_service()` to find nodes offering `~/describe`, calls each, collects responses.
- Dynamically builds Gemini tool schemas from discovered backend descriptions (replaces hardcoded motion enums in `prompts_low.py`).
- `ActionExecutor.submit_motion()` becomes a ROS service client call to the backend's `~/execute` instead of calling `RobotInterface` directly.
- `AgentLoop` logic unchanged — two threads (high-level + low-level), same memory coordination.
- TTS stays in `agent_node` (AudioClient via DDS).
- Camera stays in `agent_node` (ZMQ).

### `g1_navigation_bringup`

- Existing nav/SLAM launch files untouched.
- `GetObjects` service server added as a TODO stub (no fake data).
- Master launch file (`g1_nav.launch.py`) updated to include `agent.launch.xml` and `motion.launch.xml`.

## Config

### `g1_agent/config/agent.yaml`

```yaml
agent_node:
  ros__parameters:
    model: "gemini-robotics-er-1.6-preview"
    replan_interval: 2.0
    log_level: "INFO"
```

API keys from environment variables (not in YAML).

### `motion_primitives/config/holosama.yaml`

```yaml
holosama_controller_node:
  ros__parameters:
    robot_ip: "192.168.123.164"
    dds_interface: "enP8p1s0"
    camera_port: 5555
```

## Launch

XML format per project convention.

- `g1_agent/launch/agent.launch.xml` — launches `agent_node` with `agent.yaml`.
- `motion_primitives/launch/motion.launch.xml` — launches `holosama_controller_node` with `holosama.yaml`.
- `g1_navigation_bringup/launch/g1_nav.launch.py` — existing nav/SLAM + includes for the two new launch files.

## What Gets Deleted

- `agent/interaction/robot_interface.py` — hardware boundary moves to `holosama_controller_node`.
- `agent/interaction/ros_bridge.py` — agent talks ROS natively.
- SDK/LocoClient mode — removed entirely.
- `agent/harness/main.py` — replaced by `agent_node.py`.

## What Stays Unchanged

- `HighLevelPlanner`, `LowLevelAgent` — core LLM logic intact.
- `Memory`, `MemoryIO` — same coordination surface.
- `Monitor` — same pattern, reads from ROS topics directly now.
- `AgentLoop` — same two-thread coordination.
- Voice listeners (`VoiceListener`, `RemoteVoiceListener`, `TypedVoiceListener`).
- Dashboard (`DashboardServer`).

## What Changes (Transport Only)

- `prompts_low.py` `build_tools()` — motion enum built dynamically from discovered backend descriptions instead of hardcoded list.
- `prompts.py` `build_tools()` — adds `get_objects` tool for SLAM queries.
- `executor.py` `submit_motion()` — calls ROS service client instead of `RobotInterface` methods.
- `loop.py` `_refresh_slam()` — replaced by tool call pattern (LLM calls `get_objects` explicitly).

## Adding a New Motion Backend (Future)

1. Create a new node in `motion_primitives` (e.g., `groot_controller_node.py`).
2. Implement `~/describe` and `~/execute` services.
3. Add it to `motion.launch.xml`.
4. Agent discovers it automatically at startup — no agent code changes needed.

## Out of Scope

- Controller conflict management (only one motion backend runs at a time for now).
- `GetObjects` implementation (TODO stub only).
- Changes to nav/SLAM internals.
- IL model integration (future backend node).
