# Agent Architecture — Design Doc (v2)

## Core idea: double loop

**High-level (slow, thinks):** picks one action at a time given task, memory, and what it sees.
**Low-level (fast, watches):** executes the chosen action, monitors progress, reports back.

```
HIGH-LEVEL LOOP
    while task not done:
        decide next action from (task, memory, perception)
        hand action + termination conditions to low-level
        wait for low-level to return status
        update memory

LOW-LEVEL LOOP
    given action from high-level:
        start controller
        loop at control freq:
            check status (continue / done / problem)
        return status to high-level
```

---

## Memory structure (high-level)

The high-level agent's context window is laid out as:

```
┌─────────────────────────────────────┐
│ [PINNED] Instruction                │  ← system prompt, never changes
├─────────────────────────────────────┤
│ [PINNED] Choice of actions          │  ← function-call schema
├─────────────────────────────────────┤
│ [ROLLING] Structured memory         │  ← updated each loop, summarized async
│   - semantic-spatial pairs          │
│       "desk with ball" → (x,y,z)    │
│       "room 5"         → (x,y,z)    │
│   - spatial relations               │
│       "desk is in room five"        │
│       "ball is on the table"        │
│   - action history + status         │
│       past:  "picking up completed" │
│              ... (×N)               │
│       now:   "walking back to room" │ ← low-level reads this line
│       next:  "find table"           │
└─────────────────────────────────────┘
```

**Pinned section** is fixed-token. The instruction tells the agent what it is and what role it plays; the action schema is the function-call surface for `walk_to`, `manipulate`, `ask_human`, etc.

**Rolling section** is bounded but mutable. It contains:
- **Semantic-spatial pairs**: dict of `{label: (x, y, z)}`. Populated when robot observes-and-labels something (VLM detects "desk with ball" → SLAM gives current pose → store pair). This is the spatial memory that lets the robot navigate back to places it's been.
- **Spatial relations**: short natural-language facts about scene structure. Inferred by the summarizing agent from observations, used by high-level to reason about goals it hasn't directly visited.
- **Action history + status**: the rolling buffer of past actions and their outcomes, plus the current action and the next planned action. The "now" line is what the low-level agent reads to know what it's executing.

**Summarizing agent (async)** runs over the rolling section when it grows past a threshold. It:
- Compacts old action history entries into shorter summaries
- Promotes repeated observations into spatial relations
- Drops stale or superseded entries
- Runs out-of-band so the main loop is never blocked

**Low-level reads only the "now" line.** It does not see history, spatial memory, or relations. Its only job is to execute the current action and report back; reading more would slow it down and isn't needed for its decision.

---

## SLAM integration

SLAM is the source of truth for the spatial half of memory. The integration points are:

1. **Pose updates**: SLAM publishes current robot pose continuously. The high-level agent reads pose at decision time.
2. **Map**: SLAM maintains the occupancy map. `walk_to(x, y, z)` plans against this map.
3. **Semantic-spatial pair creation**: when the high-level agent (or a perception module) labels something visible, the label is paired with the SLAM pose at observation time. This pair is written into the rolling memory.
4. **Map for portal**: SLAM also publishes a top-down view for the debug portal.

The SLAM process runs independently and publishes via ZMQ. The agent subscribes; it does not own SLAM.

---

## File structure

```
agent/
├── __init__.py
├── logger.py                       # central logging, telemetry publish
├── high_level/
│   ├── __init__.py
│   ├── planner.py                  # the high-level agent (LLM call + decision)
│   └── memory.py                   # pinned + rolling memory, summarizer
├── low_level/
│   ├── __init__.py
│   ├── executor.py                 # owns the controller, runs the inner loop
│   ├── monitor.py                  # watchdog: continue / done / problem
│   └── robot_interface.py          # ZMQ client to G1 robot/camera server
└── harness/
    ├── __init__.py
    ├── main.py                     # entry point, wires everything together
    ├── mic_server.py               # speech input
    └── voice.py                    # speech output
```

### Module responsibilities

**`high_level/memory.py`**
- `Memory` class with three regions: `pinned`, `rolling`, `current_obs`
- `rolling` has slots for `spatial_pairs`, `spatial_relations`, `action_history`, `now`, `next`
- Methods: `add_spatial_pair(label, coord)`, `log_action(action, outcome)`, `set_now(action)`, `set_next(action)`, `render() → string for LLM context`
- `Summarizer` runs async (separate thread or asyncio task), triggers when `len(rolling) > threshold`
- Subscribes to SLAM pose updates to attach coordinates to observations

**`high_level/planner.py`**
- `Planner` class
- `decide(memory, perception) → (action, termination)` — single LLM call with structured output
- Knows the action schema; outputs function call
- Calls `memory.set_now(action)` and `memory.set_next(predicted_next)` after deciding

**`low_level/executor.py`**
- `Executor` class
- `run(action, termination) → status` — starts controller, runs inner loop until terminated
- Reads `memory.now` to know what it's doing
- Posts status back to high-level via a queue or callback

**`low_level/monitor.py`**
- `Monitor` class
- `check(action, obs, termination) → CONTINUE | DONE | PROBLEM`
- Action-type-specific rules (e.g., for `walk_to`, check distance to target; for `manipulate`, check timeout + scene consistency)
- VLM check at lower frequency, optional in v1

**`low_level/robot_interface.py`**
- ZMQ client wrapping the G1 robot/camera server
- `get_state() → robot_state`, `get_camera() → image`, `send_joints(vec)`
- Pose subscription from SLAM lives here (or in a separate `slam_interface.py` if it grows)

**`harness/main.py`**
- Instantiates `Memory`, `Planner`, `Executor`, `Monitor`, `RobotInterface`
- Wires them together, runs the outer loop
- Dispatches voice input from `mic_server` and speech output via `voice`

**`logger.py`**
- Central place for log lines + ZMQ telemetry publish (for the debug portal)
- Each component imports and uses it; no direct prints

---

## Build order

1. **Skeleton with stub controllers**: get `main.py` running with a fake `RobotInterface` that returns canned states. High-level picks an action, low-level "executes" it (sleeps), reports done. Memory updates. No LLM yet — hand-coded decisions.
2. **Plug in real `robot_interface.py`**: connect to ZMQ, get real camera + state. Still hand-coded decisions.
3. **Plug in SLAM**: subscribe to pose, populate spatial pairs when prompted manually.
4. **Replace hand-coded planner with LLM call**: Gemini or Claude with structured output, action schema, rendered memory as context.
5. **Add summarizer agent** (async) — only when rolling memory actually starts overflowing. Don't pre-build.
6. **Add safety preemption layer** — separate fast loop, hard rules, no LLM. Build only when robot is actually moving and at risk.
7. **Debug portal** — ZMQ subscriber + websocket bridge + browser frontend.

---

## What the low-level sees vs what the high-level sees

| Component   | Sees                                                                 |
|-------------|----------------------------------------------------------------------|
| High-level  | Pinned instruction, action schema, full rolling memory, current obs  |
| Summarizer  | Rolling memory (read/write), no perception                           |
| Low-level   | `memory.now` only, plus live obs (state + camera) for the watchdog   |
| Safety      | Live obs only, no memory                                             |

This asymmetry is intentional: high-level reasons over history, low-level reacts to the current step, safety reacts to the current tick.

---

## Open questions to resolve before coding

- **Who creates spatial-pair labels?** The high-level agent on demand ("what am I looking at?" → VLM call → label + pose), or a perception module running continuously? Suggest: on-demand in v1, continuous later.
- **What triggers the summarizer?** Token count, entry count, or time? Suggest: entry count for v1 (simpler), token count later.
- **How does `now` get read by low-level safely?** Shared object with a lock, or message-passed at action start? Suggest: message-passed — high-level hands the action to low-level explicitly, no shared mutable state.
- **Termination conditions: who defines them?** High-level outputs them with the action, or executor infers from action type? Suggest: high-level outputs explicit conditions when they're non-default (e.g., "walk to within 0.5m of target"), executor uses action-type defaults otherwise.
```

A few notes on changes from the previous version:

- **Dropped the three-loop framing** for now — your file structure is two-loop (high_level/ + low_level/), and the safety layer is an item in the build order rather than a peer component. That matches "build the double loop first" advice from the previous turn.
- **Memory section now matches your sketch directly** — pinned + rolling, with the three substructures (semantic-spatial pairs, spatial relations, action history with now/next), summarizer as an async agent over the rolling section.
- **Low-level reads only `now`** — your purple arrow in the sketch. Made that explicit in the visibility table.
- **SLAM is a peer process you subscribe to**, not something the agent owns. Pose updates feed spatial-pair creation; map feeds `walk_to`.
- **Build order is incremental** — skeleton with stubs first, real interfaces second, LLM third, summarizer fourth, safety fifth. Don't build out of order.

Want me to draft the `Memory` class interface concretely (methods, types, how `render()` produces the LLM context string), or sketch the message contract between `Planner` and `Executor` (how an action gets handed off)?