import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import rclpy
import tf2_ros

from g1_agent_brain.high_level.task import Subtask

logger = logging.getLogger(__name__)


@dataclass
class ActionRecord:
    motion: str
    outcome: Literal["success", "failed", "cancelled"]
    timestamp: float


@dataclass
class SlamSnapshot:
    x: float
    y: float
    yaw: float
    map_summary: str


@dataclass
class SlamEntry:
    label: str          # primary key, e.g. "lab room door"
    x: float            # 3D map-frame coordinate (from pixel_to_pose ROS node)
    y: float
    z: float
    description: str    # visual detail + user context fused at detection time
    tier: Literal["current_interest", "detail", "coarse"]
    embedding: np.ndarray | None = field(default=None, repr=False)


class SlamMemoryStore:
    """Three-tier spatial semantic store.

    Tiers (eviction-ordered):
      current_interest — pinned by active subtask; eviction-immune.
      detail           — nearby objects; distance-managed.
      coarse           — distant landmarks; distance-managed.

    Deduplication is label-keyed: same label = update in place.
    Distance calculation is a stub (returns 0.0) until TF is wired up.
    """

    EMBEDDING_MERGE_THRESHOLD = 0.75

    def __init__(
        self,
        interest_capacity: int = 3,
        detail_capacity: int = 5,
        coarse_capacity: int = 7,
    ):
        self._interest_cap = interest_capacity
        self._detail_cap = detail_capacity
        self._coarse_cap = coarse_capacity
        self._entries: dict[str, SlamEntry] = {}  # label → SlamEntry
        self._lock = threading.Lock()

    # --- public API ---

    def upsert(
        self,
        label: str,
        x: float,
        y: float,
        z: float,
        description: str,
        pin: bool = False,
        embedding: np.ndarray | None = None,
    ) -> None:
        """Insert or update an entry. pin=True promotes to current_interest.

        If embedding is provided, checks cosine similarity against existing
        entries. A match above EMBEDDING_MERGE_THRESHOLD merges (updates coords
        and keeps the longer label) instead of inserting a new entry.
        """
        with self._lock:
            match = self._find_embedding_match(embedding)
            if match is None and label in self._entries:
                match = self._entries[label]

            if match is not None:
                if len(label) > len(match.label) and label != match.label:
                    del self._entries[match.label]
                    match.label = label
                    self._entries[label] = match
                match.x = x
                match.y = y
                match.z = z
                match.description = description
                match.embedding = embedding
                if pin and match.tier != "current_interest":
                    self._promote_to_interest(match)
                return

            tier: Literal["current_interest", "detail", "coarse"] = (
                "current_interest" if pin else "detail"
            )
            entry = SlamEntry(label=label, x=x, y=y, z=z,
                              description=description, tier=tier,
                              embedding=embedding)
            if pin:
                self._make_room_in("current_interest")
            else:
                self._make_room_in("detail")
            self._entries[label] = entry

    def unpin(self, label: str) -> None:
        """Demote a current_interest entry to detail. Called on subtask change."""
        with self._lock:
            entry = self._entries.get(label)
            if entry and entry.tier == "current_interest":
                self._make_room_in("detail")
                entry.tier = "detail"

    def query(self, label: str, get_pose: bool = False) -> dict | None:
        """Return semantic info (and optionally 3D coords) for a label."""
        with self._lock:
            entry = self._entries.get(label)
            if entry is None:
                return None
            result = {
                "label": entry.label,
                "description": entry.description,
                "tier": entry.tier,
                # TODO: compute from stored coord vs robot pelvis pose via TF
                "spatial_hint": "unknown",
            }
            if get_pose:
                result["x"] = entry.x
                result["y"] = entry.y
                result["z"] = entry.z
            return result

    def get_labels_by_tier(self) -> dict[str, list[str]]:
        """Return a snapshot of labels grouped by tier for [KNOWN OBJECTS] injection."""
        with self._lock:
            result: dict[str, list[str]] = {
                "current_interest": [],
                "detail": [],
                "coarse": [],
            }
            for entry in self._entries.values():
                result[entry.tier].append(entry.label)
            return result

    def get_known_objects_for_prompt(self) -> list[dict]:
        """Return label+coords snapshot for injection into the detection prompt."""
        with self._lock:
            return [
                {"label": e.label, "x": round(e.x, 2), "y": round(e.y, 2), "z": round(e.z, 2)}
                for e in self._entries.values()
            ]

    def _get_entry(self, label: str) -> SlamEntry | None:
        """Direct entry access for tests."""
        with self._lock:
            return self._entries.get(label)

    # --- internal helpers (caller holds lock) ---

    def _find_embedding_match(self, embedding: np.ndarray | None) -> SlamEntry | None:
        """Find the best matching entry by cosine similarity. Returns None if
        no embedding provided or no match above threshold."""
        if embedding is None:
            return None
        best_entry = None
        best_sim = self.EMBEDDING_MERGE_THRESHOLD
        for entry in self._entries.values():
            if entry.embedding is None:
                continue
            sim = float(np.dot(embedding, entry.embedding))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry
        return best_entry

    def _tier_entries(self, tier: str) -> list[SlamEntry]:
        return [e for e in self._entries.values() if e.tier == tier]

    def _tier_capacity(self, tier: str) -> int:
        return {
            "current_interest": self._interest_cap,
            "detail": self._detail_cap,
            "coarse": self._coarse_cap,
        }[tier]

    def _make_room_in(self, tier: str) -> None:
        """Ensure there is one free slot in `tier`. Caller holds lock."""
        entries = self._tier_entries(tier)
        cap = self._tier_capacity(tier)
        if len(entries) < cap:
            return
        # Evict/demote the farthest entry
        farthest = max(entries, key=lambda e: self._distance_to_robot(e))
        if tier == "detail":
            # Demote to coarse, making room there first
            self._make_room_in("coarse")
            farthest.tier = "coarse"
        else:
            # coarse or current_interest overflow: evict entirely
            del self._entries[farthest.label]

    def _promote_to_interest(self, entry: SlamEntry) -> None:
        """Promote an existing entry to current_interest. Caller holds lock."""
        self._make_room_in("current_interest")
        entry.tier = "current_interest"

    def _distance_to_robot(self, entry: SlamEntry) -> float:
        # TODO: use TF transform to get robot pelvis position in world frame,
        # then compute Euclidean distance to entry.{x,y,z}.
        # For now, use stored coordinates directly as a proxy.
        return math.sqrt(entry.x ** 2 + entry.y ** 2 + entry.z ** 2)


class Memory:
    """Unified agent memory composed of named parts.

    State parts (reset on clear):
      objective, context, status, action_history, slam, subtasks

    Session parts (persist across clear):
      conversation — multi-turn history with the user

    Spatial semantic memory is managed by SlamMemoryStore (optional).
    All parts are thread-safe.
    """

    def __init__(
        self,
        node=None,
        io: "MemoryIO | None" = None,
        slam_store: SlamMemoryStore | None = None,
    ):
        self._lock = threading.Lock()
        self._objective: str = "Await instruction"
        self._context: str = ""
        self._status: str = "idle"
        self._action_history: list[ActionRecord] = []
        self._slam: SlamSnapshot | None = None
        self._subtasks: list[Subtask] = []
        self._conversation: list[dict] = []
        self._io = io
        self.slam_store = slam_store

        if node is not None:
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)
            node.create_timer(1.0, self._update_robot_pose)

    def update(self, part: str, data) -> None:
        save_key = part
        with self._lock:
            if part == "objective":
                self._objective = str(data)
            elif part == "context":
                self._context = str(data)
            elif part == "status":
                self._status = str(data)
            elif part == "action":
                motion, outcome = data
                if self._action_history and self._action_history[-1].motion == motion and self._action_history[-1].outcome == outcome:
                    return
                self._action_history.append(
                    ActionRecord(motion=motion, outcome=outcome, timestamp=time.monotonic())
                )
                save_key = "action_history"
            elif part == "slam":
                self._slam = data
            elif part == "plan":
                self._subtasks = list(data)
                save_key = "subtasks"
            elif part == "subtask_start":
                for st in self._subtasks:
                    if st.status == "pending":
                        st.status = "active"
                        break
                save_key = "subtasks"
            elif part == "subtask_finish":
                outcome = str(data)
                for st in self._subtasks:
                    if st.status == "active":
                        st.status = outcome
                        break
                save_key = "subtasks"
            elif part == "conversation":
                if self._conversation and self._conversation[-1] == data:
                    return
                self._conversation.append(data)
            else:
                logger.warning("Unknown memory part: %s", part)
                return
        if self._io:
            self._io.save_part(self, save_key)

    def get(self, part: str):
        """Read a named part. Returns None for unset parts."""
        with self._lock:
            if part == "objective":
                return self._objective
            elif part == "context":
                return self._context
            elif part == "status":
                return self._status
            elif part == "action_history":
                return list(self._action_history)
            elif part == "slam":
                return self._slam
            elif part == "subtasks":
                return list(self._subtasks)
            elif part == "active_subtask":
                return next((st for st in self._subtasks if st.status == "active"), None)
            elif part == "conversation":
                return list(self._conversation)
            else:
                logger.warning("Unknown memory part: %s", part)
                return None

    def to_prompt_text(self) -> str:
        """Return the combined memory text for the planner prompt.

        When IO is attached, reads from MEMORY.md (always kept in sync).
        Otherwise renders from in-memory state.
        """
        if self._io:
            path = self._io._root / "MEMORY.md"
            if path.exists():
                return path.read_text()
        return self._render()

    def _render(self) -> str:
        """Render all parts from in-memory state (fallback when no IO)."""
        with self._lock:
            sections = []

            sections.append(f"[OBJECTIVE] {self._objective}")
            sections.append(f"[STATUS] {self._status}")

            if self._context:
                sections.append(f"[CONTEXT] {self._context}")

            if self._subtasks:
                lines = []
                for st in self._subtasks:
                    marker = ">>>" if st.status == "active" else "   "
                    lines.append(f"  {marker} [{st.status}] {st.description}")
                sections.append("[SUBTASKS]\n" + "\n".join(lines))

            if self._action_history:
                lines = [f"  {r.motion} -> {r.outcome}" for r in self._action_history]
                sections.append("[ACTION HISTORY]\n" + "\n".join(lines))

            if self.slam_store is not None:
                tiers = self.slam_store.get_labels_by_tier()
                parts = []
                for tier in ("current_interest", "detail", "coarse"):
                    labels = tiers[tier]
                    if labels:
                        parts.append(f"  {tier}: {', '.join(labels)}")
                if parts:
                    sections.append("[KNOWN OBJECTS]\n" + "\n".join(parts))

            return "\n".join(sections)

    def apply_plan_result(self, result) -> None:
        """Apply high-level planner result to memory state."""
        if result.user_said:
            self.update("conversation", {"role": "user", "text": result.user_said})
        if result.objective and result.objective.strip():
            self.update("objective", result.objective.strip())
        if result.speech and result.speech.strip():
            self.update("conversation", {"role": "model", "text": result.speech})
        if result.subtask is not None:
            # TODO: accept a list of subtasks from planner and auto-advance
            #  through the pool instead of replacing with a single subtask.
            self.preempt_active_subtask()
            self.update("plan", [result.subtask])
            self.update("subtask_start", None)
            self.update("status", "executing_subtask")

    def preempt_active_subtask(self) -> bool:
        """Mark active subtask as preempted. Returns True if one was active."""
        active = self.get("active_subtask")
        if active:
            self.update("subtask_finish", "preempted")
            return True
        return False

    def notify_slam_store_updated(self) -> None:
        """Flush MEMORY.md after an external change to slam_store (e.g. detection loop upsert)."""
        if self._io:
            self._io.save_part(self, "slam_store")

    def record_user_input(self, text: str) -> None:
        self.update("conversation", {"role": "user", "text": text})

    def clear(self) -> None:
        with self._lock:
            self._objective = "Await instruction"
            self._context = ""
            self._status = "idle"
            self._action_history.clear()
            self._slam = None
            self._subtasks.clear()
            # conversation intentionally NOT cleared — it's session-level

    def _update_robot_pose(self) -> None:
        try:
            t = self._tf_buffer.lookup_transform("map", "pelvis", rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return
        pos = t.transform.translation
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.update("slam", SlamSnapshot(
            x=pos.x, y=pos.y, yaw=math.degrees(yaw), map_summary="",
        ))


class MemoryIO:
    """Read/write memory parts to markdown files under artifacts/memory/.

    Layout:
      state.md             — objective, status, context
      action_history.md    — table of recent actions
      slam.md              — current position snapshot
      subtasks.md          — subtask list
      conversation.md      — conversation history
      MEMORY.md            — combined snapshot for the planner
    """

    def __init__(self, root: str | Path = "artifacts/memory"):
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    def save(self, memory: Memory) -> None:
        with memory._lock:
            self._write_state(memory)
            self._write_subtasks(memory)
            self._write_action_history(memory)
            self._write_slam(memory)
            self._write_conversation(memory)
            self._write_memory_md(memory)

    def load(self, memory: Memory) -> None:
        with memory._lock:
            self._read_state(memory)
            self._read_subtasks(memory)
            self._read_action_history(memory)
            self._read_slam(memory)
            self._read_conversation(memory)

    def save_part(self, memory: Memory, part: str) -> None:
        with memory._lock:
            if part in ("objective", "context", "status"):
                self._write_state(memory)
            elif part == "subtasks":
                self._write_subtasks(memory)
            elif part == "action_history":
                self._write_action_history(memory)
            elif part in ("slam", "slam_store"):
                self._write_slam(memory)
            elif part == "conversation":
                self._write_conversation(memory)
            self._write_memory_md(memory)

    # --- writers (caller holds memory._lock) ---

    def _write_state(self, memory: Memory) -> None:
        lines = [
            "# State",
            "",
            f"**Objective:** {memory._objective}",
            "",
            f"**Status:** {memory._status}",
            "",
            "## Context",
            "",
            memory._context or "(empty)",
            "",
        ]
        (self._root / "state.md").write_text("\n".join(lines))

    def _write_subtasks(self, memory: Memory) -> None:
        lines = [
            "# Subtasks",
            "",
            "| # | Status | Description | Completion Hint |",
            "|---|--------|-------------|-----------------|",
        ]
        for i, st in enumerate(memory._subtasks, 1):
            lines.append(f"| {i} | {st.status} | {st.description} | {st.completion_hint} |")
        lines.append("")
        (self._root / "subtasks.md").write_text("\n".join(lines))

    def _write_action_history(self, memory: Memory) -> None:
        lines = [
            "# Action History",
            "",
            "| # | Motion | Outcome | Timestamp |",
            "|---|--------|---------|-----------|",
        ]
        for i, rec in enumerate(memory._action_history, 1):
            lines.append(f"| {i} | {rec.motion} | {rec.outcome} | {rec.timestamp:.2f} |")
        lines.append("")
        (self._root / "action_history.md").write_text("\n".join(lines))

    def _write_memory_md(self, memory: Memory) -> None:
        """Write combined MEMORY.md — state snapshot for the planner.

        Conversation history is NOT included here — it's passed as
        real Content objects to the API for proper KV cache utilization.
        """
        lines = [
            "# Memory",
            "",
            f"**Objective:** {memory._objective}",
            "",
            f"**Status:** {memory._status}",
            "",
        ]

        if memory._subtasks:
            lines += [
                "## Subtasks",
                "",
                "| # | Status | Description |",
                "|---|--------|-------------|",
            ]
            for i, st in enumerate(memory._subtasks, 1):
                lines.append(f"| {i} | {st.status} | {st.description} |")
            lines.append("")

        if memory._context:
            lines += ["## Context", "", memory._context, ""]

        if memory._action_history:
            lines += [
                "## Action History",
                "",
                "| Motion | Outcome |",
                "|--------|---------|",
            ]
            for r in memory._action_history:
                lines.append(f"| {r.motion} | {r.outcome} |")
            lines.append("")

        if memory.slam_store is not None:
            tiers = memory.slam_store.get_labels_by_tier()
            tier_lines = []
            for tier in ("current_interest", "detail", "coarse"):
                labels = tiers[tier]
                if labels:
                    tier_lines.append(f"  {tier}: {', '.join(labels)}")
            if tier_lines:
                lines += ["## Known Objects", ""]
                lines += tier_lines
                lines.append("")

        (self._root / "MEMORY.md").write_text("\n".join(lines))

    def _write_slam(self, memory: Memory) -> None:
        lines = ["# SLAM"]

        if memory._slam:
            s = memory._slam
            lines += [
                "",
                "## Robot Pose",
                "",
                f"- **x:** {s.x:.2f}",
                f"- **y:** {s.y:.2f}",
                f"- **yaw:** {s.yaw:.1f}",
                f"- **map:** {s.map_summary}",
            ]

        if memory.slam_store is not None:
            entries = memory.slam_store.get_known_objects_for_prompt()
            if entries:
                lines += [
                    "",
                    "## Objects",
                    "",
                    "| Label | x | y | z |",
                    "|-------|---|---|---|",
                ]
                for e in entries:
                    lines.append(f"| {e['label']} | {e['x']:.2f} | {e['y']:.2f} | {e['z']:.2f} |")

        lines.append("")
        (self._root / "slam.md").write_text("\n".join(lines))

    def _write_conversation(self, memory: Memory) -> None:
        lines = ["# Conversation History", ""]
        for turn in memory._conversation:
            role = turn.get("role", "?")
            text = turn.get("text", "")
            lines.append(f"**{role}:** {text}")
            lines.append("")
        (self._root / "conversation.md").write_text("\n".join(lines))

    # --- readers (caller holds memory._lock) ---

    def _read_conversation(self, memory: Memory) -> None:
        path = self._root / "conversation.md"
        if not path.exists():
            return
        memory._conversation = []
        for line in path.read_text().splitlines():
            if line.startswith("**user:**"):
                memory._conversation.append({"role": "user", "text": line.split("**user:**", 1)[1].strip()})
            elif line.startswith("**model:**"):
                memory._conversation.append({"role": "model", "text": line.split("**model:**", 1)[1].strip()})

    def _read_subtasks(self, memory: Memory) -> None:
        path = self._root / "subtasks.md"
        if not path.exists():
            return
        memory._subtasks = []
        for line in path.read_text().splitlines():
            if not line.startswith("|") or line.startswith("| #") or line.startswith("|--"):
                continue
            parts = [c.strip() for c in line.split("|")[1:-1]]
            if len(parts) >= 4:
                memory._subtasks.append(Subtask(
                    description=parts[2],
                    completion_hint=parts[3],
                    status=parts[1],
                ))

    def _read_state(self, memory: Memory) -> None:
        path = self._root / "state.md"
        if not path.exists():
            return
        text = path.read_text()
        for line in text.splitlines():
            if line.startswith("**Objective:**"):
                memory._objective = line.split("**Objective:**", 1)[1].strip() or "Await instruction"
            elif line.startswith("**Status:**"):
                memory._status = line.split("**Status:**", 1)[1].strip() or "idle"

        ctx_marker = "## Context"
        if ctx_marker in text:
            after = text.split(ctx_marker, 1)[1].strip()
            memory._context = "" if after == "(empty)" else after

    def _read_action_history(self, memory: Memory) -> None:
        path = self._root / "action_history.md"
        if not path.exists():
            return
        memory._action_history = []
        for line in path.read_text().splitlines():
            if not line.startswith("|") or line.startswith("| #") or line.startswith("|--"):
                continue
            parts = [c.strip() for c in line.split("|")[1:-1]]
            if len(parts) >= 4:
                memory._action_history.append(
                    ActionRecord(motion=parts[1], outcome=parts[2], timestamp=float(parts[3]))
                )

    def _read_slam(self, memory: Memory) -> None:
        path = self._root / "slam.md"
        if not path.exists():
            return
        vals = {}
        for line in path.read_text().splitlines():
            if line.startswith("- **") and ":**" in line:
                key = line.split("**")[1].rstrip(":")
                val = line.split(":**", 1)[1].strip()
                vals[key] = val
        if "x" in vals and "y" in vals and "yaw" in vals:
            memory._slam = SlamSnapshot(
                x=float(vals["x"]), y=float(vals["y"]),
                yaw=float(vals["yaw"]), map_summary=vals.get("map", ""),
            )
