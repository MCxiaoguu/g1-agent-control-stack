# G1 LLM Agent

Two-level LLM agent for the Unitree G1 humanoid robot. A high-level planner (Gemini) decomposes objectives into subtasks and talks to the user. A low-level agent picks motions and gestures to execute each subtask.

## Setup

Simply ensure the submodules are loaded, then build the docker image.

```bash
git submodule update --init --recursive
docker build --network=host . -t g1-agent
```

## Running the agent

### 1. Start the docker container

```bash
docker run -it --rm --name ros2-humble-nav \
  --network host \
  --privileged \
  -v /dev:/dev \
  -v "$(pwd):/ros2_ws" \
  -w /ros2_ws \
  g1-agent
```

### 2. Build the packages

```bash
cd /ros2_ws
bash scripts/build_packages.sh
```

### 3. Run the agent (real robot)

```bash
cd /ros2_ws
bash scripts/run_agent.sh
```

### 4. Run against the Isaac sim

To drive the [simulation-platform](../simulation-platform) Isaac sim instead of the robot, use
the sim launcher. It runs the same ROS graph, but the sim supplies the sensors and the `:9876`
motion bridge, so there is no hardware ZMQ server / lerobot bridge to start. `agent:=true` also
starts the Gemini brain + dashboard (`:8080`, reads `GEMINI_API_KEY` from `.env`); omit it for
nav-only. Re-running cleanly kills any prior launch first.

```bash
cd /ros2_ws
bash scripts/run_agent_sim.sh agent:=true
```

The sim-platform docker-compose names this container `g1-agent`, so from the host you can also
launch it in one shot:

```bash
docker exec -it g1-agent ./scripts/run_agent_sim.sh agent:=true
```

## Architecture (old)

See `agent/AGENT_CLAUDE.md` for the full design document.

**High-level planner** — receives audio + memory, returns subtask and/or speech + transcription of what user said. Runs in its own thread, queries on schedule or immediately on voice interrupt.

**Low-level agent** — receives subtask + camera + memory, returns motion/gesture command + done flag. Runs in its own thread, polls active subtask from shared memory.

**Available motions:** `walk`, `rotate_left`, `rotate_right`, `stop`

**Available gestures (SDK mode only):** `wave_hand`, `shake_hand`, `clap`, `high five`, `hands up`, `hug`, `heart`, `reject`, `high wave`
