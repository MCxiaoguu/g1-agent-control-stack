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

### 3. Run the agent

```bash
cd /ros2_ws
bash scripts/run_agent.sh
```

## Architecture (old)

See `agent/AGENT_CLAUDE.md` for the full design document.

**High-level planner** — receives audio + memory, returns subtask and/or speech + transcription of what user said. Runs in its own thread, queries on schedule or immediately on voice interrupt.

**Low-level agent** — receives subtask + camera + memory, returns motion/gesture command + done flag. Runs in its own thread, polls active subtask from shared memory.

**Available motions:** `walk`, `rotate_left`, `rotate_right`, `stop`

**Available gestures (SDK mode only):** `wave_hand`, `shake_hand`, `clap`, `high five`, `hands up`, `hug`, `heart`, `reject`, `high wave`
