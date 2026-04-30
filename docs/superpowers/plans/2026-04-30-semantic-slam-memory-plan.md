# Implementation Plan: Semantic SLAM Memory + Planner Tool Redesign

**Spec:** `docs/superpowers/specs/2026-04-30-semantic-slam-memory-design.md`  
**Branch:** `agent_design`  
**Date:** 2026-04-30

---

## Overview

Implement in 5 sequential steps. Each step is independently testable before moving on.

---

## Step 1 — `SlamEntry` + `SlamMemoryStore` in `memory.py`

**File:** `src/g1_agent_brain/g1_agent_brain/high_level/memory.py`

- Add `SlamEntry` dataclass (label, x, y, z, description, tier)
- Add `SlamMemoryStore` class with:
  - `__init__(interest_capacity=3, detail_capacity=5, coarse_capacity=7)`
  - Internal `threading.Lock`
  - `upsert(label, x, y, z, description, pin=False)` — label-keyed dedup, tier assignment, demotion logic
  - `query(label, get_pose=False) -> dict` — returns semantic info + spatial_hint stub
  - `get_labels_by_tier() -> dict[str, list[str]]` — returns `{tier: [label, ...]}` snapshot for prompt injection
  - `_distance_to_robot(entry) -> float` — TODO stub, returns 0.0
  - `_demote_farthest_detail()` — moves farthest detail entry to coarse
- Remove `SpatialSemanticPair` (replaced by `SlamEntry`)
- Wire `SlamMemoryStore` into `Memory`:
  - `Memory.__init__` accepts optional `slam_store: SlamMemoryStore | None = None`
  - `Memory._render()` appends `[KNOWN OBJECTS]` section if store present
  - `MemoryIO._write_memory_md()` same
  - Remove old `_spatial_semantic` list and all its update/render/IO paths

**Verify:** `test/test_slam_store.py` — covers boot state, detail fill, label-keyed dedup, pinning, full walk scenario (boot → subtask → walk → subtask change), coarse eviction, `query_object`, and `get_labels_by_tier` snapshot isolation.

---

## Step 2 — `SlamDetectionLoop` in `agent/perception/`

**Files:** `src/g1_agent_brain/g1_agent_brain/perception/__init__.py` (new), `src/g1_agent_brain/g1_agent_brain/perception/slam_detection_loop.py` (new)

- `SlamDetectionLoop` class:
  - `__init__(store, robot, memory, ros_bridge, gemini_client, detection_interval=0.0, model="gemini-robotics-er-1.6-preview")`
  - `start()` — spawns `threading.Thread(daemon=True)`
  - `stop()` — sets shutdown event
  - `_loop()` — timing: `sleep(max(0.0, detection_interval - elapsed))`
  - `_run_cycle()`:
    1. `robot.get_camera_frame()`
    2. Read `memory.get("objective")` and `memory.get("active_subtask")`
    3. Encode frame as JPEG, call Gemini Robotics with detection prompt template (from spec)
    4. Parse JSON response `[{point, label, pin}]`
    5. For each detection: convert normalized `[y,x]` → pixel coords, call `ros_bridge.pixel_to_pose(px, py)` → `{x,y,z}`
    6. `store.upsert(label, x, y, z, description=label, pin=pin)`
- Add `RosBridge.pixel_to_pose(px: int, py: int) -> dict` stub to `ros_bridge.py`:
  ```python
  # TODO: confirm service name pixel_to_pose
  # TODO: implement ROS 2 service call
  return {"x": 0.0, "y": 0.0, "z": 0.0}
  ```

**Verify:** Instantiate loop with a mock robot returning a static frame and a mock RosBridge. Run one cycle. Assert `store` has entries.

---

## Step 3 — `query_object` tool in planner prompts

**File:** `src/g1_agent_brain/g1_agent_brain/high_level/prompts.py`

- Add `query_object` to `build_tools()`:
  ```python
  FunctionDeclaration(
      name="query_object",
      description="Look up a stored object from SLAM memory by label.",
      parameters=Schema(
          type=OBJECT,
          properties={
              "label": Schema(type=STRING, description="Exact label from [KNOWN OBJECTS]"),
              "get_pose": Schema(type=BOOLEAN, nullable=True,
                                description="If true, also return 3D world-frame coordinates."),
          },
          required=["label"],
      ),
  )
  ```
- Append KNOWN OBJECTS + EXPLORATION rules (rules 11–16) to `SYSTEM_PROMPT`

**Verify:** `build_tools()` returns two declarations. `SYSTEM_PROMPT` contains rule 11.

---

## Step 4 — Multi-turn planner loop in `loop.py`

**File:** `src/g1_agent_brain/g1_agent_brain/harness/loop.py`

- Refactor `_submit_planner_call` → the submitted callable runs a multi-turn loop:
  ```python
  MAX_TURNS = 5
  for turn in range(MAX_TURNS):
      if not self._is_current_generation(gen):
          return None, gen          # voice preempted
      response = self._planner.get_plan(memory_text, audio_bytes, conversation, frame,
                                        extra_parts=injected_function_responses)
      if response is query_object call:
          result = self._memory.slam_store.query(label, get_pose)
          inject function_response into extra_parts
          continue
      if response is plan call:
          return PlanResult, gen
  raise ValueError("MAX_TURNS exceeded")
  ```
- `HighLevelPlanner.get_plan` needs a small extension to accept `extra_parts` (list of function response Parts to append to current content) — or handle entirely in loop.py by building contents directly
- Wire `SlamDetectionLoop` into `AgentLoop`:
  - `AgentLoop.__init__` accepts optional `slam_detection: SlamDetectionLoop | None = None`
  - `AgentLoop.run()` calls `slam_detection.start()` if present
  - `AgentLoop.stop()` calls `slam_detection.stop()` if present

**Verify:** Mock planner that returns one `query_object` call then a `plan` call. Assert the loop resolves correctly and returns a `PlanResult`. Assert that generation invalidation mid-loop returns `None`.

---

## Step 5 — Wire into `agent_node.py`

**File:** `src/g1_agent_brain/g1_agent_brain/agent_node.py`

- Construct `SlamMemoryStore` with default capacities
- Pass to `Memory(slam_store=slam_store)`
- Construct `SlamDetectionLoop(store=slam_store, robot=robot, memory=memory, ros_bridge=ros_bridge, gemini_client=client)`
- Pass to `AgentLoop(slam_detection=slam_detection, ...)`

**Verify:** Full smoke test — start the agent, confirm `SlamDetectionLoop` thread is alive, confirm `[KNOWN OBJECTS]` appears in `memory.to_prompt_text()` after first detection cycle.

---

## Deferred (TODO, not in this plan)

- Low-level agent `query_object` integration (`prompts_low.py`, `low_level_agent.py`)
- TF-based distance calculation for demotion + `spatial_hint`
- Confirm ROS service name `pixel_to_pose` -> requires double check
- Granularity tuning (locomotion vs manipulation detection interval)
- Coarse label compression via LLM

---

## File change summary

Base path: `src/g1_agent_brain/g1_agent_brain/`

| File | Action |
|---|---|
| `high_level/memory.py` | Add `SlamEntry`, `SlamMemoryStore`; wire into `Memory` + `MemoryIO`; remove `SpatialSemanticPair` |
| `high_level/prompts.py` | Add `query_object` tool; extend `SYSTEM_PROMPT` |
| `harness/loop.py` | Multi-turn planner loop; wire `SlamDetectionLoop` |
| `agent_node.py` | Construct and wire new components (replaces `main.py`) |
| `interaction/ros_bridge.py` | Add `pixel_to_pose` stub |
| `perception/__init__.py` | New (empty) |
| `perception/slam_detection_loop.py` | New — `SlamDetectionLoop` |
