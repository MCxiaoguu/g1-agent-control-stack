# Semantic SLAM Memory + Planner Tool Redesign

**Date:** 2026-04-30  
**Branch:** agent_design  
**Status:** Approved for implementation

---

## Problem

The planner currently receives the entire `spatial_semantic` list dumped as markdown text on every cycle. This does not scale: as the robot explores, the list grows unboundedly, wasting context tokens and obscuring high-value nearby objects behind distant ones. There is also no mechanism to keep manipulation-resolution detail for objects the robot is actively working with.

---

## Overview

Three coordinated changes:

1. **`SlamMemoryStore`** — a three-tier store replacing the flat `spatial_semantic` list. Manages detail, coarse, and current-interest entries with label-keyed dedup and distance-based tier demotion.
2. **`SlamDetectionLoop`** — an async daemon thread that continuously calls Gemini Robotics to detect objects, fuses labels with user context, resolves 2D→3D via ROS service, and upserts into the store.
3. **Planner changes** — `[KNOWN OBJECTS]` injection into memory text, new `query_object` tool enabling multi-turn planner cycles, exploration-first guidance in system prompt.

---

## Section 1 — SlamMemoryStore

### Dataclass

```python
@dataclass
class SlamEntry:
    label: str          # primary key, e.g. "lab room door"
    x: float            # 3D world-frame coordinate (from SLAM service)
    y: float
    z: float
    description: str    # visual detail + user context fused at detection time
    tier: Literal["current_interest", "detail", "coarse"]
```

No timestamp field — tier membership and label content encode recency implicitly.

### Constructor

```python
SlamMemoryStore(
    interest_capacity: int = 3,
    detail_capacity: int = 5,
    coarse_capacity: int = 7,
)
```

Tier sizes are tunable at init. Total budget = `interest_capacity + detail_capacity + coarse_capacity`.

### Tier semantics

| Tier | Capacity | Eviction | Purpose |
|---|---|---|---|
| `current_interest` | 3 | Immune — only demoted when subtask changes | Objects relevant to active subtask (manipulation targets, nav goals) |
| `detail` | 5 | Distance-based: farthest entry demoted to coarse when full | Nearby objects, full label + coord |
| `coarse` | 7 | Distance-based: farthest entry evicted when full | Distant landmarks, compressed representations |

### Deduplication

Label is the **primary key**. On every upsert:
- If `label` already exists in any tier → update `x, y, z, description` in place. Tier membership unchanged unless `pin=True` is received (see Section 2).
- If label is new → insert into `detail`. If `detail` is full, demote the farthest existing `detail` entry to `coarse` first.

Label-keyed (not proximity-keyed) dedup avoids the problem of a nearby box and a nearby door being accidentally merged because they happen to be within the proximity threshold.

**Pin and tier interaction on upsert:** If an existing entry is in `current_interest` and a new detection arrives for the same label with `pin=False`, the entry stays in `current_interest` — `pin=False` never demotes. Demotion out of `current_interest` only happens via the subtask-change cycle (see `current_interest` demotion above).

### Distance-based demotion

When `detail` is full on insert, the farthest `detail` entry (by Euclidean distance from robot's current pelvis position in the SLAM world frame) is demoted to `coarse`.

> **TODO (distance calc):** Use TF transform to get robot pelvis position in world frame, then compute Euclidean distance to `SlamEntry.{x,y,z}`. Implementation depends on TF listener availability in the agent process. Leave as a stub returning 0.0 for now.

### `current_interest` demotion

`current_interest` entries demote back to `detail` when the active subtask changes and the subtask-relevance call (Section 2) no longer pins them.

### Granularity note

> **TODO (granularity):** Detection interval and tier capacities should be tuned separately for locomotion vs manipulation contexts. During locomotion the robot moves fast — higher detection rate, larger coarse tier. During manipulation the robot is stationary — lower detection rate, larger current_interest tier.

---

## Section 2 — SlamDetectionLoop

A new `SlamDetectionLoop` class runs as a daemon thread, independent of the planner and low-level threads. It owns the Gemini Robotics perception cycle.

### API references

- Gemini Robotics overview: https://ai.google.dev/gemini-api/docs/robotics-overview
- Pointing to objects (official template): https://ai.google.dev/gemini-api/docs/robotics-overview#pointing-to-objects
- Coordinate system: all points are `[y, x]` normalized to `[0, 1000]`. Convert to pixels via `pixel_x = int(norm_x / 1000 * image_width)`.
- Model: `gemini-robotics-er-1.6-preview`
- Recommended config: `temperature=1.0, thinking_budget=0` for detection tasks.

### Detection cycle (minimum interval: `detection_interval` seconds, default 2.0s)

The loop runs as fast as the LLM allows. `detection_interval` is a **floor**, not a fixed sleep — if the LLM call takes longer than the interval, the next cycle starts immediately. If it finishes faster, the loop sleeps only for the remaining time.

```
loop forever:
    t_start = now()
    1. Grab latest camera frame from RobotInterface
    2. Call Gemini Robotics with:
         - camera frame (image/jpeg)
         - current objective (from Memory)
         - active subtask description (from Memory, if any)
         - prompt instructs model to return:
             [{"point": [y, x], "label": <context-fused label>, "pin": <bool>}]
           where:
             - label: rich, context-fused name e.g. "lab room door" or "red ball on table"
               (model fuses visual observation + user context from objective/subtask)
             - pin: true if this object is directly relevant to the active subtask
               (model decides based on subtask text — no separate LLM call needed)
    3. For each detection result:
         a. Convert [y, x] normalized point to pixel coords
         b. Call ROS service `pixel_to_pose` with pixel point  # TODO: confirm service name
            → receive 3D world-frame coordinate {x, y, z}
         c. Upsert into SlamMemoryStore:
              - If pin=True → set tier="current_interest" on upsert
              - Otherwise → normal detail insert with label-keyed dedup
    elapsed = now() - t_start
    sleep(max(0.0, detection_interval - elapsed))
```

Set `detection_interval=0.0` to run fully back-to-back with no artificial delay.

### Prompt template (Section 2, step 2)

```
Get all objects visible in this image. For each object, return a point at its center.

Context — current objective: {objective}
Active subtask: {subtask_description}  (or "none" if no active subtask)

Use the context to generate rich, specific labels. For example:
- If the user mentioned "lab room", label the door "lab room door" not just "door"
- If the subtask is "pick up the ball", mark that ball with pin=true

Return format (JSON array, no code fencing):
[{{"point": [y, x], "label": "<label>", "pin": <true|false>}}, ...]
Points are in [y, x] format normalized to 0-1000.
If no objects are found, return [].
```

### Constructor

```python
SlamDetectionLoop(
    store: SlamMemoryStore,
    robot: RobotInterface,
    memory: Memory,
    ros_bridge: RosBridge,
    gemini_client,
    detection_interval: float = 0.0,  # 0.0 = back-to-back, >0 = minimum interval floor
    model: str = "gemini-robotics-er-1.6-preview",
)
```

### Threading

- Runs as a `threading.Thread(daemon=True)`
- Thread-safe: `SlamMemoryStore` uses a lock for all upserts/reads
- Does not block or coordinate with the planner or low-level threads

---

## Section 3 — Planner Changes

### Memory wiring

`Memory` receives a `SlamMemoryStore` instance at construction time: `Memory(io=..., slam_store=SlamMemoryStore(...))`. If `slam_store` is `None`, the `[KNOWN OBJECTS]` section is omitted (backwards compatible). `SlamDetectionLoop` holds the same `SlamMemoryStore` reference — no special wiring needed, both operate on the same object.

### [KNOWN OBJECTS] injection

`Memory._render()` (and `MemoryIO._write_memory_md()`) appends a `[KNOWN OBJECTS]` section after `[POSITION]`. This is a **snapshot at call time** — consistent within one planning cycle even if `SlamDetectionLoop` updates the store mid-turn.

```
[KNOWN OBJECTS]
current_interest: red ball on table, blue gripper
detail: lab room door, white chair, power outlet
coarse: hallway junction, kitchen counter
```

Labels only — no coordinates. The planner must call `query_object` to get semantic detail or pose.

### `query_object` tool

Unified tool used at both agent levels.

```python
query_object(label: str, get_pose: bool = False)
```

| Caller | `get_pose` | Returns |
|---|---|---|
| High-level planner | `False` (default) | label, description, tier, spatial_hint |
| Low-level agent | `True` | label, description, tier, spatial_hint, x, y, z |

Response schema:

```json
{
  "label": "lab room door",
  "description": "wooden door with lab sign, seen while user said 'go to the lab'",
  "tier": "detail",
  "spatial_hint": "2.3m behind-right of current robot position"
}
```

With `get_pose=True`, additionally includes:

```json
{
  "x": 1.23,
  "y": -0.45,
  "z": 0.0
}
```

`spatial_hint` is a human-readable robot-centric string: direction and distance from the robot's current SLAM position and orientation to the stored 3D coordinate (e.g. `"3m ahead-left"`, `"1.2m directly behind"`).

> **TODO (spatial_hint):** Compute from stored `{x,y,z}` vs robot pelvis pose in world frame via TF transform. Same TF dependency as Section 1 distance calc. Return `"unknown"` as stub.

### Multi-turn planner loop

`_submit_planner_call` in `loop.py` wraps the Gemini call in a multi-turn loop. Both `plan` and `query_object` are declared in `build_tools()`. `mode=ANY` is preserved.

```
gen = current_generation
for turn in range(MAX_TURNS):          # MAX_TURNS = 5
    if not _is_current_generation(gen):
        return                          # voice preempted — discard
    call Gemini(history + [current_parts])
    if response is query_object(label, get_pose):
        result = SlamMemoryStore.query(label, get_pose)
        append function_response Part to current_parts
        continue
    if response is plan(...):
        return PlanResult(...)
raise ValueError("MAX_TURNS exceeded without plan() call")
```

Voice preemption is handled by the existing `_is_current_generation(gen)` check between turns — no new machinery needed.

### System prompt additions

Two new rule sections appended to `SYSTEM_PROMPT`:

```
KNOWN OBJECTS:
  11. Your memory includes a [KNOWN OBJECTS] section listing labels grouped by
  tier (current_interest, detail, coarse). These are objects the robot has
  previously perceived and stored in SLAM memory.
  12. To get semantic info or spatial context for a stored object, call
  query_object(label). This returns a description and a spatial hint
  relative to your current position (e.g. "2.3m behind-right").
  13. query_object only works for labels listed in [KNOWN OBJECTS].
  Calling it with an unknown label returns an error.

EXPLORATION:
  14. If an object you need is NOT in [KNOWN OBJECTS], do not call
  query_object — it will fail. Instead, issue a locomotion subtask first
  (rotate in place, walk forward) to bring the object into camera view.
  The detection loop will register it automatically. Replan once perceived.
  15. Objects behind you or outside the camera frame cannot be detected.
  Rotate or walk to face the likely direction before replanning.
  16. Example: user says "go to the desk behind you" and desk is not in
  [KNOWN OBJECTS] → issue subtask "rotate 180 degrees", then replan.
```

### Low-level agent changes

`query_object` tool declared for the low-level agent with `get_pose=True` as default. Full integration deferred — **TODO**.

---

## Data flow summary

```
SlamDetectionLoop (async, ~2s)
  └── Gemini Robotics call (frame + objective + subtask)
        → [{point, label, pin}, ...]
  └── ROS service call (2D pixel → 3D world coord)  [TODO: service name]
  └── SlamMemoryStore.upsert(label, x, y, z, description, pin)

Memory._render() / _write_memory_md()
  └── SlamMemoryStore.get_labels_by_tier()
        → appends [KNOWN OBJECTS] to memory text snapshot

_submit_planner_call (high-level thread, per cycle)
  └── memory.to_prompt_text()  → snapshot including [KNOWN OBJECTS]
  └── multi-turn Gemini loop
        ├── query_object(label) → SlamMemoryStore.query()
        │     → inject function_response, loop
        └── plan(...) → PlanResult
```

---

## Open TODOs

| # | Item |
|---|---|
| 1 | Confirm ROS service name `pixel_to_pose` for 2D pixel → 3D SLAM coordinate lookup |
| 2 | TF-based distance calculation (pelvis pose in world frame) |
| 3 | `spatial_hint` computation from stored coord vs robot pose |
| 4 | Low-level agent `query_object` integration |
| 5 | Granularity tuning: detection interval + tier capacities per locomotion vs manipulation context |
| 6 | Coarse label compression (cluster of detail entries → single coarse label via LLM) — deferred |

---

## Files to create / modify

Base path: `src/g1_agent_brain/g1_agent_brain/`

| File | Change |
|---|---|
| `high_level/memory.py` | Add `SlamEntry`, `SlamMemoryStore`; wire into `Memory._render()` and `MemoryIO._write_memory_md()` |
| `high_level/prompts.py` | Add `query_object` tool to `build_tools()`; extend `SYSTEM_PROMPT` with KNOWN OBJECTS + EXPLORATION rules |
| `high_level/planner.py` | No changes — multi-turn loop lives in `loop.py` |
| `harness/loop.py` | Wrap `_submit_planner_call` in multi-turn loop; add `SlamDetectionLoop` start/stop |
| `interaction/ros_bridge.py` | Add `pixel_to_pose` stub for 2D→3D ROS service call |
| `perception/__init__.py` | New (empty) |
| `perception/slam_detection_loop.py` | New file — `SlamDetectionLoop` class |
| `low_level/prompts_low.py` | TODO: add `query_object(get_pose=True)` tool |
| `low_level/low_level_agent.py` | TODO: handle `query_object` function call responses |
