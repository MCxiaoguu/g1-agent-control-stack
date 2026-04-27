RULES:
1. no cap on text.
2. use gemini-robotics-er-1.6-preview for all gemini default model. 

# Agent Architecture

## Two-Loop Design

The agent runs two concurrent loops at different speeds:

**High-level planner (~2-5s)** — A multimodal LLM (Gemini Robotics) observes camera, audio, and memory, then decides a single action per cycle: either a motion command or a speech utterance, never both. On failure, the cycle breaks immediately and the planner re-decides.

**Low-level executor+monitor (~50ms)** — Runs the physical action while polling robot state. Signals completion or failure back to the high-level loop via a per-submission ActionHandle. The high-level loop blocks on this handle (with a timeout equal to the replan interval), so it naturally re-queries the planner at the configured rate.

## Memory Model

All agent state lives in a single unified Memory with named parts:

- **objective** — Current goal string, updated by the planner when voice commands arrive or progress changes.
- **context** — Compacted narrative (future: maintained by a dedicated memory agent).
- **action_history** — Rolling window of recent (motion, outcome) records.
- **slam** — Spatial snapshot (x, y, yaw, map summary) from ROS bridge.

Memory is rendered into a single text block (`to_prompt_text()`) and injected into the planner prompt each cycle. All reads and writes are thread-safe.

## Dispatch: Motion XOR Speech

Each planner cycle produces exactly one of:
- A motion command → submitted to the executor, high-level blocks until done/failed/timeout.
- A speech utterance → played synchronously via TTS, listener muted during playback.

This avoids concurrency between speaking and moving. If a motion fails, the outcome is recorded in memory and the loop re-enters immediately, giving the planner a chance to speak about the failure or try a different motion.

## Failure Flow

1. Monitor detects failure → sets ActionHandle to FAILED via atomic `complete()`.
2. High-level loop sees FAILED → records it in action history → returns immediately.
3. Next cycle: planner sees the failure in ACTION HISTORY and can react (speak, retry, change plan).

## Prompt Assembly

The planner prompt is assembled from independent parts:
- Memory text (objective + context + action history + SLAM position)
- Audio (WAV bytes from microphone, or a "no input" placeholder)
- Camera frame (JPEG-encoded from head camera)

The system prompt enforces the one-action-per-cycle constraint and rules for obstacle avoidance, commitment to movement, and voice command priority.

## Interaction Layer

`RobotInterface` is the hardware boundary — locomotion, camera, TTS all go through it. `RosBridge` (skeleton) will subscribe to ROS topics from the SLAM/nav packages in `src/` and feed spatial data into memory.

## Open Design Questions

- **Monitor logic**: `Monitor.check()` needs to define what constitutes failure (IMU thresholds, joint limits, contact detection, nav2 status).
- **Memory agent**: A separate agent to summarize and compact the context part of memory in real time, keeping the planner prompt bounded.
- **Route planning tool**: Add a `get_route()` function call to the planner that queries a nav2 route planning microservice.
- **Richer motion primitives**: Replace `walk` with `walk_to(x, y)` or other parameterized actions as the nav stack matures.
- **MemoryIO**: Persistence and sharing of memory across sessions or between agents.
