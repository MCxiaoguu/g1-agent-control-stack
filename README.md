# G1 LLM Agent

Two-level LLM agent for the Unitree G1 humanoid robot. A high-level planner (Gemini) decomposes objectives into subtasks and talks to the user. A low-level agent picks motions and gestures to execute each subtask.

## Setup

### 1. Create conda env

```bash
conda create -y -n g1-agent python=3.12
conda activate g1-agent
```

### 2. Install the Unitree SDK

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
cd cyclonedds && mkdir build install && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=../install
cmake --build . --target install
cd ~/unitree_sdk2_python
export CYCLONEDDS_HOME=~/cyclonedds/install
pip install -e .
```

### 3. Install Lerobot with Dex3 support

```bash
git clone git@github.com:owenonline/lerobot.git
cd lerobot
conda install -c conda-forge "pinocchio>=3.0.0,<4.0.0"
python -m pip install -e '.[unitree_g1]'
```

### 4. Install agent dependencies

```bash
sudo apt-get update
sudo apt-get install libportaudio2
pip install -r requirements.txt
```

## Running

### SDK mode (default — recommended for testing)

Uses the robot's built-in sport service for locomotion and gestures. No Groot controller needed.

**1. Start the G1 camera server** (on the robot or over SSH):

```bash
conda activate g1-agent
cd lerobot
python src/lerobot/robots/unitree_g1/run_g1_server.py --camera --dex3
```

**2. Run the agent:**

```bash
source .env  # OPENAI_API_KEY and GEMINI_API_KEY
python -m agent.harness.main --controller sdk --replan-time 2.0
```

### Groot mode (neural locomotion controller)

Uses lerobot's GrootLocomotionController for learned locomotion. Gestures not available (controller conflict).

**1. Start the G1 server:**

```bash
conda activate g1-agent
cd lerobot
python src/lerobot/robots/unitree_g1/run_g1_server.py --camera --dex3
```

**2. Run the agent:**

```bash
source .env
python -m agent.harness.main --controller groot --replan-time 2.0
```

### Dryrun (no robot)

```bash
source .env
python -m agent.harness.main --dryrun --replan-time 2.0
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--controller` | `sdk` | `sdk` (built-in sport service) or `groot` (lerobot neural controller) |
| `--replan-time` | `2.0` | Seconds between high-level planner cycles |
| `--model` | `gemini-robotics-er-1.6-preview` | Gemini model for both agents |
| `--dryrun` | off | Skip robot hardware, log commands only |
| `--mic-server` | none | URL for remote microphone server |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

## Architecture

See `agent/AGENT_CLAUDE.md` for the full design document.

**High-level planner** — receives audio + memory, returns subtask and/or speech + transcription of what user said. Runs in its own thread, queries on schedule or immediately on voice interrupt.

**Low-level agent** — receives subtask + camera + memory, returns motion/gesture command + done flag. Runs in its own thread, polls active subtask from shared memory.

**Available motions:** `walk`, `rotate_left`, `rotate_right`, `stop`

**Available gestures (SDK mode only):** `wave_hand`, `shake_hand`, `clap`, `high five`, `hands up`, `hug`, `heart`, `reject`, `high wave`
