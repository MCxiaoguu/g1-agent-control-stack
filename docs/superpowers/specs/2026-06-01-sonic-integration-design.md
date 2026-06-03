# GEAR-SONIC Whole-Body Control Integration

## Goal

Replace the lerobot-based motion pipeline with NVIDIA GEAR-SONIC whole-body control. Everything runs in a single Docker container. The agent's primitives produce locomotion commands and upper-body joint targets; SONIC's C++ deploy tracks them while maintaining balance at 50Hz via a 42M-parameter RL policy.

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│  Docker container (--network host, --privileged, --runtime nvidia)   │
│  Base: nvcr.io/nvidia/isaac/ros (ARM64 JetPack, CUDA 12.6, Humble)   │
│                                                                      │
│  ┌──────────────┐    ROS 2 srv     ┌───────────────────┐             │
│  │ Agent Brain  │ ───────────────→ │ MotionModeManager │             │
│  │ (hi/lo LLM)  │  ActivateMode    │   (50Hz tick)     │             │
│  └──────────────┘                  └─────────┬─────────┘             │
│                                              │                       │
│                                              │ ROS 2 pub             │
│                                              │ ControlPolicy/        │
│                                              │   upper_body_pose     │
│                                              │ (ByteMultiArray,      │
│                                              │  msgpack payload)     │
│                                              ▼                       │
│                                     ┌───────────────────┐            │
│                                     │ SONIC C++ Deploy  │            │
│                                     │ (HAS_ROS2=1)      │            │
│                                     │ - Policy Decoder   (50Hz)      │
│                                     │ - Motor Writer     (500Hz)     │
│                                     └────────┬──────────┘            │
│                                              │                       │
│         ┌────────────────────────────────────┤                       │
│         │ ROS 2 pub                          │ DDS (FastRTPS)        │
│         │ G1Env/env_state_act                │ 192.168.123.x         │
│         ▼                                    │                       │
│  ┌──────────────┐                            │                       │
│  │ sonic_state  │  /joint_states             │                       │
│  │ _bridge node │ ──→ robot_state_publisher  │                       │
│  └──────────────┘       ──→ TF tree          │                       │
│                                              │                       │
│  ┌──────────────┐                            │                       │
│  │ Nav stack    │  ROS 2 topics              │                       │
│  │ (rtabmap,    │ ←── odometry ──────────────┼── robot sensors       │
│  │  dijkstra)   │                            │                       │
│  └──────────────┘                            ▼                       │
│                                         rt/lowcmd → Robot            │
└──────────────────────────────────────────────────────────────────────┘
```

## Communication Interface

### MotionModeManager → SONIC

| Topic | Type | QoS | Rate |
|---|---|---|---|
| `ControlPolicy/upper_body_pose` | `std_msgs/ByteMultiArray` | depth=10, reliable | 50Hz |

Payload (msgpack map):

```python
{
    "navigate_cmd": [lin_vel_x, lin_vel_y, ang_vel_z],  # m/s, m/s, rad/s
    "wrist_pose": [x,y,z,qw,qx,qy,qz, x,y,z,qw,qx,qy,qz],  # left, right (optional)
    "left_hand_joint": [7 floats],       # Dex3 DOFs (optional)
    "right_hand_joint": [7 floats],      # Dex3 DOFs (optional)
    "base_height_command": 0.78,         # metres, 0.1-0.88 (0.78 = normal walk, lower = squat)
    "locomotion_mode": 0,                # always 0 (slow walk)
}
```

### SONIC → Agent Stack (robot state)

| Topic | Type | QoS | Rate |
|---|---|---|---|
| `G1Env/env_state_act` | `std_msgs/ByteMultiArray` | depth=10 | 50Hz |

Payload includes: `body_q[29]`, `body_dq[29]`, `base_quat[4]`, `base_ang_vel[3]`, hand joints, last actions, token_state.

### New Node: `sonic_state_bridge`

Subscribes to `G1Env/env_state_act`, unpacks msgpack, republishes as `sensor_msgs/JointState` on `/joint_states` for the existing `robot_state_publisher` → TF tree pipeline.

## MotionModeBase Interface Change

Current:
```python
def tick(self) -> dict | None:
    return {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
```

New:
```python
def tick(self) -> dict | None:
    return {
        "navigate_cmd": [0.0, 0.0, 0.0],       # [vx, vy, wz]
        "wrist_pose": None,                      # [14] or omit
        "left_hand_joint": None,                 # [7] or omit
        "right_hand_joint": None,                # [7] or omit
        "base_height_command": 0.78,
    }
```

Rules:
- `navigate_cmd` always present (defaults to [0,0,0] = stand still)
- Upper-body fields optional — if None/absent, not included in msgpack
- Modes can do locomotion + upper body simultaneously

NOOP_ACTION:
```python
NOOP_ACTION = {
    "navigate_cmd": [0.0, 0.0, 0.0],
    "base_height_command": 0.78,
}
```

## MotionModeManager Changes

1. Delete TCP socket to lerobot bridge (`_connect_bridge`, `_send_to_bridge`, `_recv_line`)
2. Add ROS 2 publisher for `ControlPolicy/upper_body_pose` (ByteMultiArray)
3. Add msgpack serialization of tick output
4. Bump tick rate from 20Hz to 50Hz (matches SONIC's control loop)

The `_tick()` method becomes:
```python
def _tick(self):
    # ... same mode dispatch logic ...
    action = self._active_mode.tick()
    if action is not None:
        self._publish_to_sonic(action)
    else:
        self._publish_to_sonic(NOOP_ACTION)

def _publish_to_sonic(self, action: dict):
    payload = {k: v for k, v in action.items() if v is not None}
    payload.setdefault("locomotion_mode", 0)
    msg = ByteMultiArray()
    msg.data = list(msgpack.packb(payload))
    self._sonic_pub.publish(msg)
```

## Motion Mode Rewrites

### navigate_to_point

Still does: pixel → ProjectPixel service → map pose → Dijkstra path → follow path.

Changes:
- Path-following logic (lookahead, exp decay, yaw correction) absorbed FROM `Nav2Point` node INTO this mode
- `Nav2Point` node eliminated as separate process
- Subscribes to odometry directly
- Output: `{"navigate_cmd": [vx, vy, wz], "base_height_command": 0.78}`

### rotate_in_place

Changes:
```python
def tick(self) -> dict | None:
    yaw_err = self._angle_diff(self._target_yaw, current_yaw)
    if abs(yaw_err) < tolerance:
        self._finished = True
        return NOOP_ACTION
    wz = clamp(self._YAW_KP * yaw_err, -self._WZ_LIM, self._WZ_LIM)
    return {"navigate_cmd": [0.0, 0.0, wz], "base_height_command": 0.78}
```

### Future upper-body IK modes (custom primitives)

```python
def tick(self) -> dict | None:
    return {
        "navigate_cmd": [0.0, 0.0, 0.0],
        "wrist_pose": [x, y, z, qw, qx, qy, qz, x, y, z, qw, qx, qy, qz],
        "left_hand_joint": [...],
        "right_hand_joint": [...],
        "base_height_command": 0.78,
    }
```

## Deletions

| File/Component | Reason |
|---|---|
| `robot_bridge/lerobot_bridge.py` | Replaced by SONIC C++ deploy |
| `robot_bridge/dummy_bridge.py` | SONIC has its own sim mode (`./deploy.sh sim`) |
| `src/g1_agent_brain/.../high_level/bridge.py` | TCP BridgeClient no longer needed |
| `src/g1_navigation/g1_navigation/nav2point.py` | Absorbed into navigate_to_point mode |
| `scripts/run_teleop.sh` | VR teleop goes through SONIC natively |
| `vr.Dockerfile` | Absorbed into unified container |
| Lerobot dependency | Eliminated |
| `unitree_sdk2py` dependency | SONIC owns DDS path |
| Conda / Python 3.12 env | Not needed |
| CycloneDDS build-from-source | SONIC uses FastRTPS via ROS 2 |

## Unchanged Components

| Component | Why |
|---|---|
| Agent brain (planner, memory, low-level agent) | Still picks primitives via ActivateMode |
| `ActivateMode` service interface | Correct abstraction |
| Navigation stack (rtabmap, dijkstra, pixel_to_pose) | Still produces paths |
| Dashboard, perception, voice/mic | No coupling to motion output |
| Camera pipeline | ROS 2 topics unchanged |

## Dockerfile

Base: NVIDIA Isaac ROS container (ARM64, JetPack 6, CUDA + ROS 2 Humble).
TensorRT 10.7 pre-downloaded TAR baked into image.

```dockerfile
FROM nvcr.io/nvidia/isaac/ros:isaac_ros_28556f8bc78a98822bd08b2d7c6fcf9b-arm64-jetpack

ENV DEBIAN_FRONTEND=noninteractive

# --- TensorRT 10.7 (pre-downloaded, required by GEAR-SONIC) ---
# Download from https://developer.nvidia.com/tensorrt/download/10x (requires login)
# Filename: TensorRT-10.7.0.23.l4t.aarch64-gnu.cuda-12.6.tar.gz
COPY TensorRT-10.7.0.23.l4t.aarch64-gnu.cuda-12.6.tar.gz /tmp/
RUN tar -xzf /tmp/TensorRT-10.7.0.23.l4t.aarch64-gnu.cuda-12.6.tar.gz -C /opt && \
    rm /tmp/TensorRT-10.7.0.23.l4t.aarch64-gnu.cuda-12.6.tar.gz
ENV TensorRT_ROOT=/opt/TensorRT-10.7.0.23

# --- Agent ROS 2 dependencies ---
RUN apt update && apt install -y \
    git build-essential cmake \
    python3-pip python3-colcon-common-extensions \
    libpcl-dev ros-humble-pcl-conversions ros-humble-pcl-ros \
    ros-humble-foxglove-bridge \
    ros-humble-realsense2-camera \
    ros-humble-realsense2-description \
    ros-humble-rtabmap-ros \
    ros-humble-rtabmap-msgs \
    ros-humble-image-transport \
    ros-humble-compressed-image-transport \
    ros-humble-depth-image-proc \
    ros-humble-robot-state-publisher \
    ros-humble-joint-state-publisher \
    ros-humble-xacro \
    ros-humble-tf2-ros \
    ros-humble-octomap-server \
    ros-humble-octomap-msgs \
    libportaudio2 usbutils v4l-utils \
    && rm -rf /var/lib/apt/lists/*

RUN /usr/bin/python3 -m pip install --no-cache-dir \
    openai google-genai sounddevice opencv-python \
    aiohttp numpy pyzmq msgpack

# --- LiDAR SDK ---
RUN git clone https://github.com/Livox-SDK/Livox-SDK2.git /Livox-SDK2 && \
    cd /Livox-SDK2 && mkdir build && cd build && \
    cmake .. && make -j && make install && ldconfig

# --- GEAR-SONIC deploy ---
RUN git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git /groot-wbc && \
    cd /groot-wbc && git lfs pull

RUN cd /groot-wbc/gear_sonic_deploy && \
    chmod +x scripts/install_deps.sh && \
    ./scripts/install_deps.sh

ENV HAS_ROS2=1
RUN cd /groot-wbc/gear_sonic_deploy && \
    . /opt/ros/humble/setup.sh && \
    source scripts/setup_env.sh && \
    just build

# Download ONNX models from HuggingFace
RUN cd /groot-wbc && python3 download_from_hf.py

# --- Agent ROS 2 packages ---
COPY src/ /ros2_ws/src/
RUN cd /ros2_ws && \
    . /opt/ros/humble/setup.sh && \
    colcon build --symlink-install
```

Runtime:
```bash
docker run --rm -it \
    --network host --privileged --runtime nvidia \
    -v /dev:/dev \
    -v "$(pwd):/ros2_ws" \
    -w /ros2_ws \
    g1-agent-sonic
```

Host prerequisites (one-time):
- Jetson Orin flashed to JetPack 6.2
- TensorRT 10.7 TAR downloaded from NVIDIA Developer (login required)
- Placed in Docker build context before `docker build`

## Launch Order (inside container)

1. SONIC C++ deploy: `/groot-wbc/gear_sonic_deploy/build/g1_deploy_onnx_ref` (starts control loop, subscribes to `ControlPolicy/upper_body_pose`, publishes `G1Env/env_state_act`)
2. `sonic_state_bridge` node (converts SONIC state → JointState)
3. `robot_state_publisher` (JointState → TF)
4. Navigation stack (rtabmap, realsense, dijkstra)
5. `MotionModeManager` (publishes commands to SONIC)
6. Agent brain nodes (high-level + low-level)

## Summary of Changes

| Layer | Before | After |
|---|---|---|
| Container | ROS 2 only, bridge lives outside | Single: CUDA + ROS 2 + SONIC |
| Command path | TCP JSON → lerobot → HolosomaController | ROS 2 topic → SONIC decode → DDS |
| State path | unitree_sdk2py (external) + ROS for SLAM | SONIC publishes state on ROS 2 |
| Tick format | `{lx, ly, rx, ry}` joystick | `{navigate_cmd, wrist_pose, hand_joints, base_height}` |
| Nav2Point | Separate node, Joy msgs | Absorbed into navigate_to_point mode |
| Balance | HolosomaLocomotionController (limited) | SONIC 42M-param whole-body policy |
| Upper body | Not supported | Wrist SE(3) + hand joints, tracked while walking |
| Python envs | 3.10 (ROS) + 3.12 (conda/lerobot) | 3.10 only (no conda) |

## Risks and Open Questions

1. **TensorRT 10.7 on Isaac ROS base image** — The Isaac ROS container ships TensorRT 10.3 via JetPack. We layer 10.7 on top via TAR. If there are library conflicts, we may need to fully override the system TensorRT paths.
2. **SONIC ROS 2 interface undocumented** — The `HAS_ROS2=1` path exists in code but is not covered in NVIDIA's tutorials. May require reading the C++ source to resolve integration issues.
3. **ControlGoalMsg 1-second timeout** — If MotionModeManager stops publishing for >1s, SONIC resets to neutral. The 50Hz tick should prevent this, but mode transitions need to avoid gaps.
4. **Joint ordering** — SONIC uses MuJoCo joint order. The `sonic_state_bridge` must map these to URDF joint names for `robot_state_publisher`.
5. **First-run TensorRT engine compilation** — ONNX→TensorRT engine conversion happens on first run and takes several minutes. Subsequent runs use cached engines.
