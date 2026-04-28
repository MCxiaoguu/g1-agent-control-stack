"""Tests for Memory and MemoryIO."""

import json
import pytest
from pathlib import Path

from g1_agent.high_level.memory import (
    Memory, MemoryIO, SlamSnapshot, SpatialSemanticPair,
)
from g1_agent.high_level.task import Subtask


TEST_MEMORY_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "memory" / "for_test"


@pytest.fixture
def memory_dir():
    return TEST_MEMORY_DIR


@pytest.fixture
def io(memory_dir):
    return MemoryIO(root=memory_dir)


@pytest.fixture
def mem():
    return Memory()


@pytest.fixture
def mem_with_io(io):
    return Memory(io=io)


# --- Memory in-memory behavior ---

class TestMemoryUpdate:
    def test_update_objective(self, mem):
        mem.update("objective", "Go to kitchen")
        assert mem.get("objective") == "Go to kitchen"

    def test_update_context(self, mem):
        mem.update("context", "Saw a chair near the door")
        assert mem.get("context") == "Saw a chair near the door"

    def test_update_status(self, mem):
        mem.update("status", "walking")
        assert mem.get("status") == "walking"

    def test_update_action_appends(self, mem):
        mem.update("action", ("walk", "success"))
        mem.update("action", ("rotate_left", "failed"))
        history = mem.get("action_history")
        assert len(history) == 2
        assert history[0].motion == "walk"
        assert history[1].outcome == "failed"

    def test_update_action_grows(self, mem):
        for i in range(25):
            mem.update("action", (f"walk_{i}", "success"))
        assert len(mem.get("action_history")) == 25

    def test_update_slam(self, mem):
        snap = SlamSnapshot(x=1.0, y=2.0, yaw=90.0, map_summary="hallway")
        mem.update("slam", snap)
        assert mem.get("slam").x == 1.0

    def test_update_spatial_semantic(self, mem):
        mem.update("spatial_semantic", SpatialSemanticPair(x=1.0, y=2.0, label="chair", detail="wooden"))
        mem.update("spatial_semantic", SpatialSemanticPair(x=3.0, y=4.0, label="door", detail="open"))
        pairs = mem.get("spatial_semantic")
        assert len(pairs) == 2
        assert pairs[0].label == "chair"
        assert pairs[1].detail == "open"


class TestMemoryGet:
    def test_defaults(self, mem):
        assert mem.get("objective") == "Await instruction"
        assert mem.get("context") == ""
        assert mem.get("status") == "idle"
        assert mem.get("action_history") == []
        assert mem.get("slam") is None
        assert mem.get("spatial_semantic") == []

    def test_unknown_part(self, mem):
        assert mem.get("nonexistent") is None


class TestMemoryClear:
    def test_clear_resets(self, mem):
        mem.update("objective", "Go somewhere")
        mem.update("context", "stuff")
        mem.update("status", "walking")
        mem.update("action", ("walk", "success"))
        mem.update("slam", SlamSnapshot(1, 2, 3, "map"))
        mem.update("spatial_semantic", SpatialSemanticPair(1, 2, "table"))
        mem.clear()
        assert mem.get("objective") == "Await instruction"
        assert mem.get("context") == ""
        assert mem.get("status") == "idle"
        assert mem.get("action_history") == []
        assert mem.get("slam") is None
        assert mem.get("spatial_semantic") == []


class TestPromptText:
    def test_includes_all_parts(self, mem):
        mem.update("objective", "Find the exit")
        mem.update("status", "walking")
        mem.update("context", "Entered a long corridor")
        mem.update("action", ("walk", "success"))
        mem.update("slam", SlamSnapshot(1.5, -2.3, 180.0, "corridor"))
        mem.update("spatial_semantic", SpatialSemanticPair(0.0, 0.0, "start", "spawn point"))

        text = mem.to_prompt_text()
        assert "[OBJECTIVE] Find the exit" in text
        assert "[STATUS] walking" in text
        assert "[CONTEXT] Entered a long corridor" in text
        assert "[ACTION HISTORY]" in text
        assert "walk -> success" in text
        assert "[POSITION] x=1.50 y=-2.30 yaw=180.0 | corridor" in text
        assert "[SPATIAL MAP]" in text
        assert "(0.00, 0.00) start — spawn point" in text


# --- MemoryIO file tests (files persist after test run) ---

class TestMemoryIOSaveLoad:
    def test_save_creates_all_md_files(self, io, memory_dir):
        mem = Memory()
        mem.update("objective", "Find the door")
        mem.update("status", "walking")
        mem.update("context", "Started in the hallway")
        mem.update("action", ("walk", "success"))
        mem.update("action", ("rotate_left", "failed"))
        mem.update("slam", SlamSnapshot(x=3.5, y=-1.2, yaw=45.0, map_summary="narrow corridor"))
        mem.update("spatial_semantic", SpatialSemanticPair(
            x=1.0, y=2.0, label="kitchen chair", detail="wooden, near table", timestamp=100.0,
        ))
        mem.update("spatial_semantic", SpatialSemanticPair(
            x=5.5, y=-0.3, label="doorway", detail="open, leads to hallway", timestamp=105.0,
        ))

        io.save(mem)

        assert (memory_dir / "state.md").exists()
        assert (memory_dir / "action_history.md").exists()
        assert (memory_dir / "spatial_semantic.md").exists()
        assert (memory_dir / "slam.md").exists()

        state_text = (memory_dir / "state.md").read_text()
        assert "Find the door" in state_text
        assert "walking" in state_text
        assert "Started in the hallway" in state_text

        spatial_text = (memory_dir / "spatial_semantic.md").read_text()
        assert "kitchen chair" in spatial_text
        assert "doorway" in spatial_text

    def test_roundtrip(self, io, memory_dir):
        mem = Memory()
        mem.update("objective", "Patrol the lab")
        mem.update("status", "speaking")
        mem.update("context", "User said hello")
        mem.update("action", ("walk", "success"))
        mem.update("action", ("stop", "success"))
        mem.update("slam", SlamSnapshot(x=10.0, y=20.0, yaw=270.0, map_summary="lab room"))
        mem.update("spatial_semantic", SpatialSemanticPair(
            x=2.0, y=3.0, label="desk", detail="has monitor", timestamp=200.0,
        ))
        io.save(mem)

        mem2 = Memory()
        io.load(mem2)
        assert mem2.get("objective") == "Patrol the lab"
        assert mem2.get("status") == "speaking"
        assert mem2.get("context") == "User said hello"
        assert len(mem2.get("action_history")) == 2
        assert mem2.get("action_history")[0].motion == "walk"
        assert mem2.get("action_history")[1].motion == "stop"
        assert mem2.get("slam").x == 10.0
        assert mem2.get("slam").map_summary == "lab room"
        pairs = mem2.get("spatial_semantic")
        assert len(pairs) == 1
        assert pairs[0].label == "desk"
        assert pairs[0].detail == "has monitor"

    def test_load_from_empty_dir_keeps_defaults(self, memory_dir):
        empty_dir = memory_dir / "empty_subdir"
        empty_dir.mkdir(parents=True, exist_ok=True)
        io = MemoryIO(root=empty_dir)
        mem = Memory()
        io.load(mem)
        assert mem.get("objective") == "Await instruction"
        assert mem.get("status") == "idle"
        assert mem.get("spatial_semantic") == []


class TestMemoryIOSavePart:
    def test_save_part_writes_only_that_file(self, io, memory_dir):
        mem = Memory()
        mem.update("objective", "Partial save test")
        io.save_part(mem, "objective")
        assert (memory_dir / "state.md").exists()
        assert "Partial save test" in (memory_dir / "state.md").read_text()

    def test_save_part_spatial_semantic(self, io, memory_dir):
        mem = Memory()
        mem.update("spatial_semantic", SpatialSemanticPair(
            x=9.0, y=8.0, label="window", detail="facing east", timestamp=300.0,
        ))
        io.save_part(mem, "spatial_semantic")
        text = (memory_dir / "spatial_semantic.md").read_text()
        assert "window" in text
        assert "facing east" in text

    def test_save_part_always_writes_memory_md(self, io, memory_dir):
        mem = Memory()
        mem.update("objective", "Check MEMORY.md")
        io.save_part(mem, "objective")
        assert (memory_dir / "MEMORY.md").exists()
        text = (memory_dir / "MEMORY.md").read_text()
        assert "Check MEMORY.md" in text


class TestMemoryAutosave:
    def test_update_triggers_save(self, mem_with_io, memory_dir):
        mem_with_io.update("objective", "Autosaved objective")
        assert "Autosaved objective" in (memory_dir / "state.md").read_text()

    def test_status_update_saves_state(self, mem_with_io, memory_dir):
        mem_with_io.update("status", "navigating")
        assert "navigating" in (memory_dir / "state.md").read_text()

    def test_action_update_saves_history(self, mem_with_io, memory_dir):
        mem_with_io.update("action", ("walk", "success"))
        text = (memory_dir / "action_history.md").read_text()
        assert "walk" in text
        assert "success" in text

    def test_spatial_semantic_update_saves(self, mem_with_io, memory_dir):
        mem_with_io.update("spatial_semantic", SpatialSemanticPair(
            x=4.0, y=5.0, label="couch", detail="blue fabric", timestamp=400.0,
        ))
        text = (memory_dir / "spatial_semantic.md").read_text()
        assert "couch" in text

    def test_no_io_no_crash(self, mem):
        mem.update("objective", "No IO attached")
        assert mem.get("objective") == "No IO attached"


class TestPromptFromMemoryMD:
    def test_to_prompt_text_reads_memory_md(self, mem_with_io, memory_dir):
        """When IO is attached, to_prompt_text() returns MEMORY.md content."""
        mem_with_io.update("objective", "Query test")
        mem_with_io.update("status", "idle")
        mem_with_io.update("context", "Testing the query path")
        mem_with_io.update("action", ("walk", "success"))
        mem_with_io.update("slam", SlamSnapshot(1.0, 2.0, 90.0, "test room"))
        mem_with_io.update("spatial_semantic", SpatialSemanticPair(
            x=3.0, y=4.0, label="table", detail="round, wooden", timestamp=500.0,
        ))

        text = mem_with_io.to_prompt_text()
        file_text = (memory_dir / "MEMORY.md").read_text()
        assert text == file_text

        assert "Query test" in text
        assert "idle" in text
        assert "Testing the query path" in text
        assert "walk" in text
        assert "1.00" in text
        assert "table" in text

    def test_to_prompt_text_fallback_without_io(self, mem):
        """Without IO, to_prompt_text() renders from in-memory state."""
        mem.update("objective", "Fallback test")
        text = mem.to_prompt_text()
        assert "[OBJECTIVE] Fallback test" in text

    def test_memory_md_has_all_sections(self, io, memory_dir):
        """MEMORY.md after full save contains all sections."""
        mem = Memory()
        mem.update("objective", "Full MEMORY.md test")
        mem.update("status", "walking")
        mem.update("context", "Exploring the building")
        mem.update("action", ("walk", "success"))
        mem.update("action", ("rotate_left", "failed"))
        mem.update("slam", SlamSnapshot(5.0, 10.0, 45.0, "main hall"))
        mem.update("spatial_semantic", SpatialSemanticPair(1.0, 1.0, "pillar", "concrete"))
        mem.update("spatial_semantic", SpatialSemanticPair(2.0, 3.0, "bench", "metal"))
        io.save(mem)

        text = (memory_dir / "MEMORY.md").read_text()
        assert "# Memory" in text
        assert "**Objective:** Full MEMORY.md test" in text
        assert "**Status:** walking" in text
        assert "## Context" in text
        assert "Exploring the building" in text
        assert "## Position" in text
        assert "x=5.00, y=10.00, yaw=45.0 | main hall" in text
        assert "## Action History" in text
        assert "walk" in text
        assert "rotate_left" in text
        assert "## Spatial Map" in text
        assert "pillar" in text
        assert "bench" in text


# --- Large-scale tests (files persist for inspection) ---

LANDMARKS = [
    ("entrance", "glass double doors, motion sensor above"),
    ("reception_desk", "wooden desk, has a bell and sign-in sheet"),
    ("elevator_A", "out of order, yellow tape across doors"),
    ("elevator_B", "working, goes to floors 1-5"),
    ("hallway_east", "long corridor, fluorescent lights, fire extinguisher on wall"),
    ("hallway_west", "short corridor, leads to stairwell"),
    ("lab_101", "robotics lab, 4 workbenches, soldering stations"),
    ("lab_102", "ML lab, rack of GPUs, whiteboard with diagrams"),
    ("kitchen", "shared kitchen, coffee machine, microwave, fridge"),
    ("meeting_room_A", "6 chairs, projector, whiteboard"),
    ("meeting_room_B", "small, 4 chairs, TV screen on wall"),
    ("bathroom", "single occupancy, near kitchen"),
    ("stairwell", "emergency exit, goes to floors 1-3"),
    ("server_room", "locked, keycard required, loud fans"),
    ("storage_closet", "cleaning supplies, spare chairs"),
    ("fire_exit_north", "push bar door, alarm will sound"),
    ("fire_exit_south", "push bar door, leads to parking lot"),
    ("water_fountain", "between lab 101 and lab 102"),
    ("notice_board", "pinned memos, fire drill schedule"),
    ("charging_station", "robot charging dock, 2 slots, 1 occupied"),
]

PATROL_ACTIONS = [
    ("walk", "success"),
    ("walk", "success"),
    ("rotate_left", "success"),
    ("walk", "success"),
    ("stop", "success"),
    ("walk", "failed"),
    ("rotate_right", "success"),
    ("walk", "success"),
    ("walk", "success"),
    ("rotate_left", "success"),
    ("walk", "failed"),
    ("stop", "success"),
    ("rotate_right", "success"),
    ("rotate_right", "success"),
    ("walk", "success"),
    ("walk", "success"),
    ("walk", "success"),
    ("stop", "success"),
    ("rotate_left", "success"),
    ("walk", "success"),
    ("walk", "failed"),
    ("rotate_left", "success"),
    ("walk", "success"),
    ("walk", "success"),
    ("stop", "success"),
]


class TestLargeScale:
    """Simulate a full patrol session: many landmarks, long action history,
    evolving state. Files persist under artifacts/memory/for_test/ for inspection."""

    def _build_patrol_memory(self) -> Memory:
        mem = Memory()
        mem.update("objective", "Patrol floor 2, map all rooms and report anomalies")
        mem.update("status", "executing_subtask")
        mem.update("context",
            "Shift started at 07:00. User asked to do a full sweep of floor 2. "
            "Elevator A is broken, using elevator B. Noticed server room door was "
            "ajar on first pass — flagged for security. Kitchen coffee machine is "
            "out of beans. Lab 102 whiteboard has next week's sprint goals."
        )

        mem.update("conversation", {"role": "user", "text": "Go patrol floor 2 and check all the rooms"})
        mem.update("conversation", {"role": "model", "text": "Got it, heading to elevator B to get to floor 2."})
        mem.update("conversation", {"role": "user", "text": "The east hallway might be blocked, be careful"})
        mem.update("conversation", {"role": "model", "text": "Thanks for the heads up, I will try an alternate route if needed."})

        mem.update("plan", [
            Subtask(description="Walk to elevator B", completion_hint="Elevator doors visible"),
            Subtask(description="Ride elevator to floor 2", completion_hint="Floor 2 hallway visible"),
            Subtask(description="Navigate to hallway east", completion_hint="East end of hallway"),
            Subtask(description="Reroute via hallway west to reach lab 101", completion_hint="Lab 101 door visible"),
            Subtask(description="Check lab 101 for anomalies", completion_hint="Lab fully scanned"),
        ])
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "done")
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "done")
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "failed")
        mem.update("subtask_start", None)

        for i, (label, detail) in enumerate(LANDMARKS):
            x = (i % 5) * 3.0 + 0.5
            y = (i // 5) * 4.0 - 2.0
            mem.update("spatial_semantic", SpatialSemanticPair(
                x=x, y=y, label=label, detail=detail, timestamp=1000.0 + i * 12.0,
            ))

        for motion, outcome in PATROL_ACTIONS:
            mem.update("action", (motion, outcome))

        mem.update("slam", SlamSnapshot(
            x=12.5, y=6.0, yaw=135.0,
            map_summary="floor 2, near charging station, 80% mapped",
        ))
        return mem

    def test_large_memory_prompt_text(self, mem):
        """Verify prompt text renders correctly with many entries."""
        patrol = self._build_patrol_memory()
        text = patrol.to_prompt_text()

        assert "[OBJECTIVE] Patrol floor 2" in text
        assert "[STATUS] executing_subtask" in text
        assert "[SUBTASKS]" in text
        assert "[done] Walk to elevator B" in text
        assert "[failed] Navigate to hallway east" in text
        assert ">>> [active] Reroute via hallway west" in text
        assert "[pending] Check lab 101" in text
        assert "[CONTEXT]" in text
        assert "sprint goals" in text
        assert "[ACTION HISTORY]" in text
        lines = [l for l in text.splitlines() if l.strip().startswith("walk") or l.strip().startswith("stop") or l.strip().startswith("rotate")]
        assert len(lines) == 19
        assert "[POSITION] x=12.50 y=6.00 yaw=135.0" in text
        assert "[SPATIAL MAP]" in text
        assert "charging_station" in text
        assert "entrance" in text

    def test_large_memory_action_count(self):
        """25 actions inserted, 19 unique consecutive stored after dedup."""
        patrol = self._build_patrol_memory()
        history = patrol.get("action_history")
        assert len(history) == 19

    def test_large_memory_all_landmarks(self):
        """All 20 landmarks stored."""
        patrol = self._build_patrol_memory()
        pairs = patrol.get("spatial_semantic")
        assert len(pairs) == 20
        labels = {p.label for p in pairs}
        for label, _ in LANDMARKS:
            assert label in labels

    def test_large_io_roundtrip(self, io, memory_dir):
        """Save and reload a full patrol memory, verify all data survives."""
        patrol = self._build_patrol_memory()
        io.save(patrol)

        loaded = Memory()
        io.load(loaded)

        assert loaded.get("objective") == patrol.get("objective")
        assert loaded.get("status") == patrol.get("status")
        assert loaded.get("context") == patrol.get("context")

        orig_hist = patrol.get("action_history")
        load_hist = loaded.get("action_history")
        assert len(load_hist) == len(orig_hist)
        for a, b in zip(orig_hist, load_hist):
            assert a.motion == b.motion
            assert a.outcome == b.outcome

        orig_pairs = patrol.get("spatial_semantic")
        load_pairs = loaded.get("spatial_semantic")
        assert len(load_pairs) == len(orig_pairs)
        for a, b in zip(orig_pairs, load_pairs):
            assert a.label == b.label
            assert a.detail == b.detail
            assert abs(a.x - b.x) < 0.01
            assert abs(a.y - b.y) < 0.01

        assert loaded.get("slam").x == 12.5
        assert loaded.get("slam").map_summary == "floor 2, near charging station, 80% mapped"

    def test_large_files_readable(self, io, memory_dir):
        """Save, then verify file contents are human-readable at scale."""
        patrol = self._build_patrol_memory()
        io.save(patrol)

        state_text = (memory_dir / "state.md").read_text()
        assert "Patrol floor 2" in state_text
        assert "sprint goals" in state_text

        hist_text = (memory_dir / "action_history.md").read_text()
        hist_rows = [l for l in hist_text.splitlines() if l.startswith("| ") and not l.startswith("| #") and not l.startswith("|--")]
        assert len(hist_rows) == 19

        spatial_text = (memory_dir / "spatial_semantic.md").read_text()
        spatial_rows = [l for l in spatial_text.splitlines() if l.startswith("| ") and not l.startswith("| X") and not l.startswith("|--")]
        assert len(spatial_rows) == 20
        assert "charging_station" in spatial_text
        assert "glass double doors" in spatial_text

        slam_text = (memory_dir / "slam.md").read_text()
        assert "12.50" in slam_text
        assert "80% mapped" in slam_text

    def test_large_memory_md_combined(self, io, memory_dir):
        """MEMORY.md contains everything the planner needs at scale."""
        patrol = self._build_patrol_memory()
        io.save(patrol)

        text = (memory_dir / "MEMORY.md").read_text()
        assert "# Memory" in text
        assert "Patrol floor 2" in text
        assert "executing_subtask" in text
        assert "## Subtasks" in text
        assert "Walk to elevator B" in text
        assert "Navigate to hallway east" in text
        assert "Reroute via hallway west" in text
        assert "active" in text
        assert "pending" in text
        assert "sprint goals" in text
        assert "## Position" in text
        assert "80% mapped" in text
        assert "## Action History" in text
        assert "## Spatial Map" in text
        assert "entrance" in text
        assert "charging_station" in text
        # conversation NOT in MEMORY.md
        assert "Go patrol floor 2" not in text
        # all 20 landmarks in spatial map
        spatial_section = text.split("## Spatial Map")[1]
        spatial_rows = [l for l in spatial_section.splitlines() if l.startswith("|") and not l.startswith("| X") and not l.startswith("|--")]
        assert len(spatial_rows) == 20

    def test_large_conversation_file(self, io, memory_dir):
        """conversation.md is separate and has all turns."""
        patrol = self._build_patrol_memory()
        io.save(patrol)

        text = (memory_dir / "conversation.md").read_text()
        assert "Go patrol floor 2" in text
        assert "Got it, heading to elevator B" in text
        assert "east hallway might be blocked" in text
        assert "alternate route" in text


# --- Subtask and Conversation tests ---

class TestSubtaskMemory:
    def test_plan_sets_subtasks(self, mem):
        mem.update("plan", [
            Subtask(description="Go to door", completion_hint="Door visible"),
            Subtask(description="Open door", completion_hint="Door open"),
        ])
        subtasks = mem.get("subtasks")
        assert len(subtasks) == 2
        assert subtasks[0].status == "pending"
        assert subtasks[1].description == "Open door"

    def test_start_activates_first_pending(self, mem):
        mem.update("plan", [
            Subtask(description="A"),
            Subtask(description="B"),
        ])
        mem.update("subtask_start", None)
        subtasks = mem.get("subtasks")
        assert subtasks[0].status == "active"
        assert subtasks[1].status == "pending"
        assert mem.get("active_subtask").description == "A"

    def test_finish_marks_active(self, mem):
        mem.update("plan", [Subtask(description="A"), Subtask(description="B")])
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "done")
        subtasks = mem.get("subtasks")
        assert subtasks[0].status == "done"
        assert mem.get("active_subtask") is None

    def test_full_lifecycle(self, mem):
        mem.update("plan", [
            Subtask(description="Step 1"),
            Subtask(description="Step 2"),
            Subtask(description="Step 3"),
        ])
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "done")
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "failed")
        mem.update("subtask_start", None)
        subtasks = mem.get("subtasks")
        assert subtasks[0].status == "done"
        assert subtasks[1].status == "failed"
        assert subtasks[2].status == "active"

    def test_prompt_text_shows_all_statuses(self, mem):
        mem.update("plan", [
            Subtask(description="Past task"),
            Subtask(description="Current task"),
            Subtask(description="Future task"),
        ])
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "done")
        mem.update("subtask_start", None)
        text = mem.to_prompt_text()
        assert "[SUBTASKS]" in text
        assert "[done] Past task" in text
        assert ">>> [active] Current task" in text
        assert "[pending] Future task" in text

    def test_clear_resets_subtasks_not_conversation(self, mem):
        mem.update("plan", [Subtask(description="test")])
        mem.update("conversation", {"role": "user", "text": "hello"})
        mem.clear()
        assert mem.get("subtasks") == []
        assert len(mem.get("conversation")) == 1


class TestConversationMemory:
    def test_append_turns(self, mem):
        mem.update("conversation", {"role": "user", "text": "Go to the kitchen"})
        mem.update("conversation", {"role": "model", "text": "Got it, heading there"})
        conv = mem.get("conversation")
        assert len(conv) == 2
        assert conv[0]["role"] == "user"
        assert conv[1]["text"] == "Got it, heading there"

    def test_conversation_grows_unbounded(self, mem):
        for i in range(50):
            mem.update("conversation", {"role": "user", "text": f"msg_{i}"})
        assert len(mem.get("conversation")) == 50

    def test_conversation_not_in_memory_md(self, mem_with_io, memory_dir):
        mem_with_io.update("conversation", {"role": "user", "text": "secret voice command"})
        mem_with_io.update("objective", "Test separation")
        text = (memory_dir / "MEMORY.md").read_text()
        assert "secret voice command" not in text

    def test_conversation_in_own_file(self, mem_with_io, memory_dir):
        mem_with_io.update("conversation", {"role": "user", "text": "Go to kitchen"})
        mem_with_io.update("conversation", {"role": "model", "text": "On my way"})
        text = (memory_dir / "conversation.md").read_text()
        assert "**user:** Go to kitchen" in text
        assert "**model:** On my way" in text

    def test_conversation_roundtrip(self, io, memory_dir):
        mem = Memory()
        mem.update("conversation", {"role": "user", "text": "Hello robot"})
        mem.update("conversation", {"role": "model", "text": "Hello human"})
        mem.update("conversation", {"role": "user", "text": "Go explore"})
        io.save(mem)

        mem2 = Memory()
        io.load(mem2)
        conv = mem2.get("conversation")
        assert len(conv) == 3
        assert conv[0] == {"role": "user", "text": "Hello robot"}
        assert conv[1] == {"role": "model", "text": "Hello human"}
        assert conv[2] == {"role": "user", "text": "Go explore"}


class TestSubtaskIO:
    def test_subtasks_in_own_file(self, mem_with_io, memory_dir):
        mem_with_io.update("plan", [
            Subtask(description="Navigate to lab", completion_hint="Lab door visible"),
            Subtask(description="Scan lab", completion_hint="Full rotation done"),
        ])
        text = (memory_dir / "subtasks.md").read_text()
        assert "Navigate to lab" in text
        assert "Scan lab" in text
        assert "pending" in text

    def test_subtasks_in_memory_md(self, mem_with_io, memory_dir):
        mem_with_io.update("plan", [
            Subtask(description="Enter building"),
            Subtask(description="Scan the hallway"),
        ])
        mem_with_io.update("subtask_start", None)
        mem_with_io.update("subtask_finish", "done")
        mem_with_io.update("subtask_start", None)
        text = (memory_dir / "MEMORY.md").read_text()
        assert "done" in text
        assert "active" in text
        assert "Enter building" in text
        assert "Scan the hallway" in text

    def test_subtask_roundtrip(self, io, memory_dir):
        mem = Memory()
        mem.update("plan", [
            Subtask(description="First", completion_hint="hint1"),
            Subtask(description="Second", completion_hint="hint2"),
            Subtask(description="Third", completion_hint="hint3"),
        ])
        mem.update("subtask_start", None)
        mem.update("subtask_finish", "done")
        mem.update("subtask_start", None)
        io.save(mem)

        mem2 = Memory()
        io.load(mem2)
        subtasks = mem2.get("subtasks")
        assert len(subtasks) == 3
        assert subtasks[0].status == "done"
        assert subtasks[0].description == "First"
        assert subtasks[0].completion_hint == "hint1"
        assert subtasks[1].status == "active"
        assert subtasks[2].status == "pending"
