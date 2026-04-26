import json
import logging
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal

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
class SpatialSemanticPair:
    """A location tagged with what was observed there."""
    x: float
    y: float
    label: str
    detail: str = ""
    timestamp: float = 0.0


class Memory:
    """Unified agent memory composed of named parts.

    Parts:
      - objective: current goal string
      - context: compacted narrative (future: maintained by memory agent)
      - status: current robot status (idle, walking, speaking, etc.)
      - action_history: rolling window of recent (motion, outcome) records
      - slam: latest spatial snapshot from ROS bridge
      - spatial_semantic: list of (location, label) pairs — the semantic map

    All parts are thread-safe. The planner reads the whole memory
    as prompt text via to_prompt_text().
    """

    def __init__(self, io: "MemoryIO | None" = None):
        self._lock = threading.Lock()
        self._objective: str = "Await instruction"
        self._context: str = ""
        self._status: str = "idle"
        self._action_history: list[ActionRecord] = []
        self._slam: SlamSnapshot | None = None
        self._spatial_semantic: list[SpatialSemanticPair] = []
        self._io = io

    def update(self, part: str, data) -> None:
        """Update a named part of memory.

        part: "objective" (str), "context" (str), "status" (str),
              "action" (tuple of motion, outcome), "slam" (SlamSnapshot),
              "spatial_semantic" (SpatialSemanticPair to append)
        """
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
                self._action_history.append(
                    ActionRecord(motion=motion, outcome=outcome, timestamp=time.monotonic())
                )
                if len(self._action_history) > 20:
                    self._action_history = self._action_history[-20:]
                save_key = "action_history"
            elif part == "slam":
                self._slam = data
            elif part == "spatial_semantic":
                self._spatial_semantic.append(data)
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
            elif part == "spatial_semantic":
                return list(self._spatial_semantic)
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

            if self._action_history:
                recent = self._action_history[-5:]
                lines = [f"  {r.motion} -> {r.outcome}" for r in recent]
                sections.append("[ACTION HISTORY]\n" + "\n".join(lines))

            if self._slam:
                s = self._slam
                sections.append(
                    f"[POSITION] x={s.x:.2f} y={s.y:.2f} yaw={s.yaw:.1f} | {s.map_summary}"
                )

            if self._spatial_semantic:
                lines = []
                for p in self._spatial_semantic:
                    entry = f"  ({p.x:.2f}, {p.y:.2f}) {p.label}"
                    if p.detail:
                        entry += f" — {p.detail}"
                    lines.append(entry)
                sections.append("[SPATIAL MAP]\n" + "\n".join(lines))

            return "\n".join(sections)

    def clear(self) -> None:
        with self._lock:
            self._objective = "Await instruction"
            self._context = ""
            self._status = "idle"
            self._action_history.clear()
            self._slam = None
            self._spatial_semantic.clear()

class MemoryIO:
    """Read/write memory parts to markdown files under artifacts/memory/.

    Layout:
      state.md             — objective, status, context
      action_history.md    — table of recent actions
      spatial_semantic.md  — table of location-label pairs
      slam.md              — current position snapshot
    """

    def __init__(self, root: str | Path = "artifacts/memory"):
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    def save(self, memory: Memory) -> None:
        with memory._lock:
            self._write_state(memory)
            self._write_action_history(memory)
            self._write_spatial_semantic(memory)
            self._write_slam(memory)
            self._write_memory_md(memory)

    def load(self, memory: Memory) -> None:
        with memory._lock:
            self._read_state(memory)
            self._read_action_history(memory)
            self._read_spatial_semantic(memory)
            self._read_slam(memory)

    def save_part(self, memory: Memory, part: str) -> None:
        with memory._lock:
            if part in ("objective", "context", "status"):
                self._write_state(memory)
            elif part == "action_history":
                self._write_action_history(memory)
            elif part == "spatial_semantic":
                self._write_spatial_semantic(memory)
            elif part == "slam":
                self._write_slam(memory)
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

    def _write_spatial_semantic(self, memory: Memory) -> None:
        lines = [
            "# Spatial Semantic Map",
            "",
            "| X | Y | Label | Detail | Timestamp |",
            "|---|---|-------|--------|-----------|",
        ]
        for p in memory._spatial_semantic:
            lines.append(f"| {p.x:.2f} | {p.y:.2f} | {p.label} | {p.detail} | {p.timestamp:.2f} |")
        lines.append("")
        (self._root / "spatial_semantic.md").write_text("\n".join(lines))

    def _write_memory_md(self, memory: Memory) -> None:
        """Write combined MEMORY.md — the single file passed to the planner."""
        lines = [
            "# Memory",
            "",
            f"**Objective:** {memory._objective}",
            "",
            f"**Status:** {memory._status}",
            "",
        ]

        if memory._context:
            lines += ["## Context", "", memory._context, ""]

        if memory._slam:
            s = memory._slam
            lines += [
                "## Position",
                "",
                f"x={s.x:.2f}, y={s.y:.2f}, yaw={s.yaw:.1f} | {s.map_summary}",
                "",
            ]

        if memory._action_history:
            recent = memory._action_history[-5:]
            lines += [
                "## Recent Actions",
                "",
                "| Motion | Outcome |",
                "|--------|---------|",
            ]
            for r in recent:
                lines.append(f"| {r.motion} | {r.outcome} |")
            lines.append("")

        if memory._spatial_semantic:
            lines += [
                "## Spatial Map",
                "",
                "| X | Y | Label | Detail |",
                "|---|---|-------|--------|",
            ]
            for p in memory._spatial_semantic:
                lines.append(f"| {p.x:.2f} | {p.y:.2f} | {p.label} | {p.detail} |")
            lines.append("")

        (self._root / "MEMORY.md").write_text("\n".join(lines))

    def _write_slam(self, memory: Memory) -> None:
        if memory._slam:
            s = memory._slam
            lines = [
                "# SLAM Position",
                "",
                f"- **x:** {s.x:.2f}",
                f"- **y:** {s.y:.2f}",
                f"- **yaw:** {s.yaw:.1f}",
                f"- **map:** {s.map_summary}",
                "",
            ]
            (self._root / "slam.md").write_text("\n".join(lines))

    # --- readers (caller holds memory._lock) ---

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

    def _read_spatial_semantic(self, memory: Memory) -> None:
        path = self._root / "spatial_semantic.md"
        if not path.exists():
            return
        memory._spatial_semantic = []
        for line in path.read_text().splitlines():
            if not line.startswith("|") or line.startswith("| X") or line.startswith("|--"):
                continue
            parts = [c.strip() for c in line.split("|")[1:-1]]
            if len(parts) >= 5:
                memory._spatial_semantic.append(
                    SpatialSemanticPair(
                        x=float(parts[0]), y=float(parts[1]),
                        label=parts[2], detail=parts[3],
                        timestamp=float(parts[4]),
                    )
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

