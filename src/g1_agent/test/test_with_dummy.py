"""Run the full agent loop with real Gemini + real AgentLoop, dummy hardware.

Human observation tool — watch the terminal to verify the concurrent
two-thread planner+executor pipeline end-to-end.

Modes:
  Default     : scripted voice interrupts via OpenAI TTS
  --real-voice: use laptop microphone (local) to talk to the dummy robot
  --mic-server URL: use remote mic server to talk to the dummy robot

Usage:
    GEMINI_API_KEY=<key> OPENAI_API_KEY=<key> \
        conda run -n g1-agent --cwd /home/engram/workareas/agent_design \
        python -m agent.test.test_with_dummy

    # Talk to the dummy robot with your laptop mic:
    GEMINI_API_KEY=<key> \
        conda run -n g1-agent --cwd /home/engram/workareas/agent_design \
        python -m agent.test.test_with_dummy --real-voice

    # Or via remote mic server:
    GEMINI_API_KEY=<key> \
        conda run -n g1-agent --cwd /home/engram/workareas/agent_design \
        python -m agent.test.test_with_dummy --mic-server http://laptop:8089
"""

import argparse
import logging
import math
import os
import signal
import struct
import sys
import threading
import time

import cv2
import numpy as np

from g1_agent.harness.loop import AgentLoop
from g1_agent.high_level.memory import Memory, MemoryIO, SlamSnapshot, SpatialSemanticPair
from g1_agent.high_level.planner import HighLevelPlanner
from g1_agent.high_level.task import PlanResult, Subtask
from g1_agent.low_level.executor import ActionExecutor
from g1_agent.low_level.low_level_agent import LowLevelAgent
from g1_agent.low_level.monitor import ActionStatus, Monitor, RobotState

# ---------------------------------------------------------------------------
# ANSI colors
# ---------------------------------------------------------------------------

class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    USER    = "\033[38;5;214m"   # orange
    PLANNER = "\033[38;5;117m"   # light blue
    SUBTASK = "\033[38;5;183m"   # lavender
    LL      = "\033[38;5;114m"   # green
    SPEAK   = "\033[38;5;229m"   # pale yellow
    VOICE   = "\033[38;5;203m"   # red-orange
    LANDMARK= "\033[38;5;109m"   # teal
    CYCLE   = "\033[38;5;250m"   # light gray
    SUMMARY = "\033[38;5;147m"   # light purple


logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
for name in ["httpx", "google", "urllib3", "httpcore", "openai",
             "agent.harness.loop", "agent.low_level.executor",
             "agent.low_level.monitor", "agent.high_level.planner",
             "agent.low_level.low_level_agent"]:
    logging.getLogger(name).setLevel(logging.WARNING)

logger = logging.getLogger("dummy_test")

POSITION_STEP = 0.05
YAW_STEP = 2.0

# ---------------------------------------------------------------------------
# Environment layout
# ---------------------------------------------------------------------------

LANDMARKS = [
    # (y_min, y_max, x, y, label, detail)
    (0.0,  0.3, 0.0,  0.15, "charging_station",   "wall-mounted charging dock, green LED on"),
    (0.0,  0.5, 0.8,  0.25, "coat_rack",           "wooden coat rack with two jackets"),
    (0.2,  0.8, -0.5, 0.50, "shoe_shelf",           "metal shelf, three pairs of shoes"),
    (0.4,  1.0, 0.0,  0.70, "hallway_painting",     "framed landscape painting on left wall"),
    (0.6,  1.2, 0.6,  0.90, "side_table",           "small round table with a vase"),
    (0.8,  1.5, 0.0,  1.20, "hallway_door_frame",   "open wooden doorway to kitchen"),
    (1.2,  1.8, -0.4, 1.50, "fire_extinguisher",    "red extinguisher mounted on wall"),
    (1.4,  2.0, 0.3,  1.70, "kitchen_entrance_mat", "rubber floor mat, 'Welcome' text"),
    (1.6,  2.4, -0.6, 2.00, "refrigerator",         "stainless steel fridge, magnets on door"),
    (1.8,  2.6, 0.0,  2.20, "kitchen_counter",      "granite counter, red ball sitting on it"),
    (2.0,  2.8, 0.7,  2.40, "sink",                 "double basin sink, faucet dripping"),
    (2.2,  3.0, -0.3, 2.60, "stove",                "gas stove, 4 burners, all off"),
    (2.4,  3.2, 0.4,  2.80, "kitchen_window",       "window above sink, garden view outside"),
    (2.0,  3.0, -0.8, 2.50, "trash_can",            "stainless steel pedal bin, lid closed"),
    (1.8,  2.5, 0.5,  2.10, "dish_rack",            "plastic dish rack with plates drying"),
]

VISIBILITY_RADIUS = 0.6

MAP_SUMMARY = (
    "2 rooms mapped: hallway (0.0-1.3m) and kitchen (1.3-3.0m). "
    "Doorway at y~1.2m. Hallway width ~2m. Kitchen ~2m x 1.7m. "
    "15 landmarks detected. Occupancy: 78% explored."
)

# ---------------------------------------------------------------------------
# Scripted voice schedule (used when NOT in --real-voice mode)
# ---------------------------------------------------------------------------

VOICE_SCHEDULE: list[tuple[float, str]] = [
    # benign — should not disrupt, may trigger speak+continue-subtask
    (15.0, "how's it going? tell me what you see while you keep walking"),
    # react to world event (cat appeared at t=20) — should speak about it + decide action
    (25.0, "wait, is that a cat? tell me about it but keep going"),
    # obstacle appeared at t=45 — navigate around it while reporting
    (50.0, "there's a package blocking the doorway, go around it"),
    # ball moved at t=60 — correction mid-task, needs to speak + change plan
    (65.0, "the ball isn't on the counter anymore, someone moved it"),
    # ball reappeared at t=70 — new info, should speak + redirect
    (75.0, "check the side table, I think the ball ended up there"),
    # give up — should speak acknowledgment + stop/return
    (95.0, "forget it, just come back to where you started"),
]

# ---------------------------------------------------------------------------
# TTS — synthesize real audio from text via OpenAI
# ---------------------------------------------------------------------------

_tts_client = None


def _init_tts(api_key: str) -> None:
    global _tts_client
    from openai import OpenAI
    _tts_client = OpenAI(api_key=api_key)


def _text_to_wav(text: str) -> bytes:
    response = _tts_client.audio.speech.create(
        model="tts-1", voice="nova", input=text, response_format="pcm",
    )
    pcm_24k = response.read()
    samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
    n_out = int(len(samples) * 16000 / 24000)
    if n_out == 0:
        return b""
    indices = np.linspace(0, len(samples) - 1, n_out)
    resampled = np.interp(indices, np.arange(len(samples)), samples)
    pcm_16k = resampled.astype(np.int16).tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm_16k), b"WAVE", b"fmt ", 16,
        1, 1, 16000, 16000 * 2, 2, 16, b"data", len(pcm_16k),
    )
    return header + pcm_16k


# ---------------------------------------------------------------------------
# World events — timed mutations to the environment
#
# Each entry: (delay_seconds, event_type, data)
#   "add_landmark": adds a new landmark tuple to the active set
#   "remove_landmark": removes a landmark by label
#   "move_landmark": changes a landmark's detail text (e.g. ball moved)
# ---------------------------------------------------------------------------

WORLD_EVENTS: list[tuple[float, str, tuple | str]] = [
    # t=20s: a cat wanders into the hallway — agent hasn't seen this before
    (20.0, "add_landmark",
     (0.0, 1.0, 0.2, 0.60, "cat", "orange tabby cat sitting in the middle of the hallway")),

    # t=45s: someone left a package at the doorway — new object mid-task
    (45.0, "add_landmark",
     (0.8, 1.5, -0.2, 1.15, "package", "brown cardboard box blocking part of the doorway")),

    # t=60s: the ball on the counter is gone — someone moved it
    (60.0, "move_landmark", ("kitchen_counter",
     "granite counter, the red ball is no longer here — counter is empty")),

    # t=70s: ball reappears on the side table in the hallway
    (70.0, "add_landmark",
     (0.4, 1.0, 0.6, 0.90, "ball_on_side_table",
      "red ball sitting on the side table in the hallway")),

    # t=85s: cat leaves
    (85.0, "remove_landmark", "cat"),
]


# ---------------------------------------------------------------------------
# Shared simulated world
# ---------------------------------------------------------------------------

class WorldState:
    def __init__(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.speech_log: list[str] = []
        self.locomotion_log: list[tuple[float, float, float, float]] = []
        self.active_landmarks: list[tuple] = list(LANDMARKS)
        self.lock = threading.Lock()


# ---------------------------------------------------------------------------
# Scene rendering
# ---------------------------------------------------------------------------

def _room_name(y: float) -> str:
    return "HALLWAY" if y < 1.3 else "KITCHEN"

def _scene_label(world: WorldState) -> str:
    with world.lock:
        y, yaw = world.y, world.yaw
        landmarks = list(world.active_landmarks)
    room = _room_name(y)
    visible = [(lm[4], lm[5]) for lm in landmarks if lm[0] <= y <= lm[1]]
    if abs(yaw) > 90:
        direction = "facing back toward hallway" if y > 1.3 else "facing starting position"
    elif y < 1.3:
        direction = "facing toward kitchen doorway"
    else:
        direction = "inside kitchen"
    parts = [f"{room} - {direction}"]
    if visible:
        nearby = ", ".join(lm[0].replace("_", " ") for lm in visible[:4])
        parts.append(f"Visible: {nearby}")
        for lm_label, lm_detail in visible[:4]:
            parts.append(f"  {lm_label.replace('_', ' ')}: {lm_detail}")
    return "\n".join(parts)

def _render_frame(text: str) -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (40, 40, 40)
    y_off = 50
    for line in text.split("\n"):
        scale = 0.9 if line.startswith("  ") else 1.1
        color = (180, 180, 180) if line.startswith("  ") else (220, 220, 220)
        cv2.putText(frame, line.strip(), (20, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
        y_off += int(40 * scale)
    return frame

def _nearby_landmarks(world: WorldState) -> list[SpatialSemanticPair]:
    with world.lock:
        x, y = world.x, world.y
        landmarks = list(world.active_landmarks)
    result = []
    for lm in landmarks:
        lx, ly = lm[2], lm[3]
        dist = math.hypot(x - lx, y - ly)
        if dist <= VISIBILITY_RADIUS:
            result.append(SpatialSemanticPair(
                x=lx, y=ly, label=lm[4], detail=lm[5], timestamp=time.monotonic(),
            ))
    return result


# ---------------------------------------------------------------------------
# Dummy replacements
# ---------------------------------------------------------------------------

class DummyRobotInterface:
    def __init__(self, world: WorldState, memory: Memory,
                 speaker_url: str | None = None, local_speaker: bool = False):
        self._world = world
        self._memory = memory
        self._seen_landmarks: set[str] = set()
        self._speaker_url = speaker_url
        self._local_speaker = local_speaker
        self.dryrun = False
        self._connected = True

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False

    def get_camera_frame(self) -> np.ndarray:
        scene = _scene_label(self._world)
        self._detect_landmarks()
        return _render_frame(scene)

    def _detect_landmarks(self) -> None:
        for pair in _nearby_landmarks(self._world):
            if pair.label not in self._seen_landmarks:
                self._seen_landmarks.add(pair.label)
                self._memory.update("spatial_semantic", pair)
                logger.info("    %s[LANDMARK]%s %s at (%.2f, %.2f) — %s",
                            C.LANDMARK, C.RESET,
                            pair.label, pair.x, pair.y, pair.detail)

    def send_locomotion_command(self, lx: float, ly: float, rx: float, ry: float) -> None:
        with self._world.lock:
            self._world.locomotion_log.append((lx, ly, rx, ry))
            self._world.y += POSITION_STEP * ly
            self._world.x += POSITION_STEP * lx
            self._world.yaw += YAW_STEP * rx

    def speak(self, text: str) -> float:
        with self._world.lock:
            self._world.speech_log.append(text)
        logger.info("  %s[SPEAK]%s %s", C.SPEAK, C.RESET, text)

        if not (self._speaker_url or self._local_speaker):
            return 0.1

        try:
            wav = _text_to_wav(text)
        except Exception:
            logger.warning("  %sTTS failed%s", C.DIM, C.RESET)
            return 0.1

        if self._speaker_url:
            try:
                import urllib.request
                req = urllib.request.Request(
                    f"{self._speaker_url}/speak",
                    data=wav,
                    headers={"Content-Type": "audio/wav"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    import json
                    data = json.loads(resp.read())
                    return data.get("duration", 0.1)
            except Exception:
                logger.warning("  %sFailed to send to bridge%s", C.DIM, C.RESET)
                return 0.1

        if self._local_speaker:
            try:
                import sounddevice as _sd
                pcm = wav[44:]
                samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                duration = len(samples) / 16000
                _sd.play(samples, samplerate=16000)
                _sd.wait()
                return duration
            except Exception:
                logger.warning("  %sLocal playback failed%s", C.DIM, C.RESET)

        return 0.1

    @property
    def is_connected(self) -> bool:
        return self._connected


class DummyRosBridge:
    def __init__(self, world: WorldState):
        self._world = world

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_pose(self) -> dict:
        with self._world.lock:
            return {"x": self._world.x, "y": self._world.y, "yaw": self._world.yaw}

    def get_map_summary(self) -> str:
        return MAP_SUMMARY

    def get_robot_state(self) -> RobotState:
        with self._world.lock:
            x, y, yaw = self._world.x, self._world.y, self._world.yaw
            landmarks = list(self._world.active_landmarks)
        obstacle_dist = float("inf")
        obstacle_angle = 0.0
        for lm in landmarks:
            lx, ly = lm[2], lm[3]
            dist = math.hypot(x - lx, y - ly)
            if dist < obstacle_dist:
                obstacle_dist = dist
                obstacle_angle = math.degrees(math.atan2(lx - x, ly - y))
        return RobotState(
            x=x, y=y, yaw=yaw,
            nearest_obstacle_distance=max(obstacle_dist, 0.3),
            nearest_obstacle_angle=obstacle_angle,
        )


class DummyVoiceListener:
    """Queues TTS-synthesized WAV for scheduled voice interrupts."""
    def __init__(self, memory: Memory):
        self._memory = memory
        self._pending_wav: bytes = b""
        self._lock = threading.Lock()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def inject(self, text: str) -> None:
        logger.info("")
        logger.info("  %s┌── VOICE INTERRUPT ──────────────────────────────────────┐%s",
                    C.VOICE, C.RESET)
        logger.info("  %s│%s %s", C.VOICE, C.RESET, text)
        logger.info("  %s└──────────────────────────────────────────────────────────┘%s",
                    C.VOICE, C.RESET)
        wav = _text_to_wav(text)
        self._memory.update("conversation", {"role": "user", "text": text})
        with self._lock:
            self._pending_wav = wav
        logger.info("  %sTTS: %.1f KB%s", C.DIM, len(wav) / 1024, C.RESET)

    def flush_audio(self) -> bytes:
        with self._lock:
            wav = self._pending_wav
            self._pending_wav = b""
            return wav

    def mute(self, seconds: float) -> None:
        pass


class DummyDashboard:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def update_state(self, motion: str, objective: str | None = None,
                     memory: str | None = None, speech: str | None = None) -> None:
        pass


# ---------------------------------------------------------------------------
# Logging wrappers
# ---------------------------------------------------------------------------

class LoggingPlanner:
    def __init__(self, inner: HighLevelPlanner):
        self._inner = inner

    def initialize(self) -> None:
        self._inner.initialize()

    def get_plan(self, memory_text: str, audio_bytes: bytes,
                 conversation: list[dict],
                 frame: np.ndarray | None = None) -> PlanResult:
        has_audio = bool(audio_bytes and len(audio_bytes) > 44)
        logger.info("  %s[PLANNER]%s called  audio=%s  frame=%s  conv=%d",
                    C.DIM, C.RESET, has_audio, frame is not None, len(conversation))
        result = self._inner.get_plan(memory_text, audio_bytes, conversation, frame=frame)
        if result.speech:
            logger.info("  %s[PLANNER -> SPEECH]%s %s",
                        C.PLANNER, C.RESET, result.speech)
        elif result.subtask:
            logger.info("  %s[PLANNER -> SUBTASK]%s %s  %s(hint: %s)%s",
                        C.SUBTASK, C.RESET,
                        result.subtask.description,
                        C.DIM, result.subtask.completion_hint, C.RESET)
        if result.objective:
            logger.info("  %s[PLANNER -> OBJECTIVE]%s %s",
                        C.PLANNER, C.RESET, result.objective)
        if result.user_said:
            logger.info("  %s[PLANNER heard]%s %s",
                        C.USER, C.RESET, result.user_said)
        return result


class LoggingLowLevel:
    def __init__(self, inner: LowLevelAgent, world: WorldState):
        self._inner = inner
        self._world = world

    def initialize(self) -> None:
        self._inner.initialize()

    def get_action(self, subtask: str, frame: np.ndarray | None,
                   memory_text: str) -> dict:
        result = self._inner.get_action(subtask, frame, memory_text)
        with self._world.lock:
            pos = f"({self._world.x:.2f}, {self._world.y:.2f}, {self._world.yaw:.1f}°)"
        done_str = f"{C.BOLD}DONE{C.RESET}" if result["done"] else "..."
        logger.info("    %s[LL]%s %-14s %s  │ pos=%s",
                    C.LL, C.RESET, result["motion"], done_str, pos)
        return result


# ---------------------------------------------------------------------------
# Voice injection scheduler (scripted mode only)
# ---------------------------------------------------------------------------

def _voice_scheduler(schedule, listener, start_time, stop_event):
    remaining = list(schedule)
    while remaining and not stop_event.is_set():
        delay, text = remaining[0]
        wait = delay - (time.monotonic() - start_time)
        if wait > 0:
            stop_event.wait(wait)
            if stop_event.is_set():
                break
        remaining.pop(0)
        listener.inject(text)


def _world_event_scheduler(events, world, start_time, stop_event):
    """Mutates the simulated environment on a timer."""
    remaining = list(events)
    while remaining and not stop_event.is_set():
        delay, event_type, data = remaining[0]
        wait = delay - (time.monotonic() - start_time)
        if wait > 0:
            stop_event.wait(wait)
            if stop_event.is_set():
                break
        remaining.pop(0)

        with world.lock:
            if event_type == "add_landmark":
                world.active_landmarks.append(data)
                logger.info("")
                logger.info("  %s┌── WORLD EVENT ─────────────────────────────────────────┐%s",
                            C.LANDMARK, C.RESET)
                logger.info("  %s│%s appeared: %s — %s",
                            C.LANDMARK, C.RESET, data[4], data[5])
                logger.info("  %s└────────────────────────────────────────────────────────┘%s",
                            C.LANDMARK, C.RESET)

            elif event_type == "remove_landmark":
                label = data
                before = len(world.active_landmarks)
                world.active_landmarks = [
                    lm for lm in world.active_landmarks if lm[4] != label
                ]
                logger.info("")
                logger.info("  %s┌── WORLD EVENT ─────────────────────────────────────────┐%s",
                            C.LANDMARK, C.RESET)
                logger.info("  %s│%s removed: %s",
                            C.LANDMARK, C.RESET, label)
                logger.info("  %s└────────────────────────────────────────────────────────┘%s",
                            C.LANDMARK, C.RESET)

            elif event_type == "move_landmark":
                label, new_detail = data
                for i, lm in enumerate(world.active_landmarks):
                    if lm[4] == label:
                        world.active_landmarks[i] = (
                            lm[0], lm[1], lm[2], lm[3], lm[4], new_detail
                        )
                        break
                logger.info("")
                logger.info("  %s┌── WORLD EVENT ─────────────────────────────────────────┐%s",
                            C.LANDMARK, C.RESET)
                logger.info("  %s│%s changed: %s → %s",
                            C.LANDMARK, C.RESET, label, new_detail[:60])
                logger.info("  %s└────────────────────────────────────────────────────────┘%s",
                            C.LANDMARK, C.RESET)


# ---------------------------------------------------------------------------
# Status monitor — periodic snapshots for the async loop
# ---------------------------------------------------------------------------

def _status_monitor(world, memory, start_time, stop_event):
    prev_actions = 0
    prev_speech = 0
    prev_subtask = None
    prev_objective = None

    while not stop_event.is_set():
        stop_event.wait(3.0)
        if stop_event.is_set():
            break

        elapsed = time.monotonic() - start_time
        with world.lock:
            x, y, yaw = world.x, world.y, world.yaw
        obj = memory.get("objective")
        status = memory.get("status")
        active = memory.get("active_subtask")
        active_desc = active.description[:60] if active else "—"
        n_actions = len(memory.get("action_history"))
        n_speech = len(world.speech_log)

        changed = []
        if n_actions != prev_actions:
            changed.append(f"act:{prev_actions}->{n_actions}")
            prev_actions = n_actions
        if n_speech != prev_speech:
            changed.append(f"spk:{prev_speech}->{n_speech}")
            prev_speech = n_speech
        if active_desc != prev_subtask:
            changed.append("subtask changed")
            prev_subtask = active_desc
        if obj != prev_objective:
            changed.append("obj changed")
            prev_objective = obj

        change_str = "  ".join(changed) if changed else "no change"

        logger.info("")
        logger.info("%s%s%s", C.CYCLE,
                    "─" * 70, C.RESET)
        logger.info("%s[%5.0fs]%s  %s (%.2f, %.2f, %.0f°)  │  %s%s%s  │  %s",
                    C.BOLD, elapsed, C.RESET,
                    _room_name(y), x, y, yaw,
                    C.DIM, status, C.RESET,
                    change_str)
        logger.info("  %sobjective:%s %s", C.DIM, C.RESET, obj)
        logger.info("  %ssubtask:%s   %s", C.DIM, C.RESET, active_desc)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

_SEP = "─" * 70

def _print_summary(world, memory, elapsed):
    S, R = C.SUMMARY, C.RESET

    logger.info("")
    logger.info("%s══════════════════════════════════════════════════════════════════════%s", S, R)
    logger.info("%sSUMMARY  (%.1fs elapsed)%s", S, elapsed, R)
    logger.info("%s══════════════════════════════════════════════════════════════════════%s", S, R)

    logger.info("")
    logger.info("%s─ Final state ─%s", S, R)
    logger.info("  Objective : %s", memory.get("objective"))
    logger.info("  Position  : (%.2f, %.2f, %.1f°)", world.x, world.y, world.yaw)
    logger.info("  Room      : %s", _room_name(world.y))

    logger.info("")
    logger.info("%s─ Speech (%d) ─%s", C.SPEAK, len(world.speech_log), R)
    for i, s in enumerate(world.speech_log):
        logger.info("  %s%2d. %s%s", C.SPEAK, i + 1, s, R)

    history = memory.get("action_history")
    logger.info("")
    logger.info("%s─ Actions (%d) ─%s", C.LL, len(history), R)
    for i, a in enumerate(history):
        logger.info("  %s%2d. %-14s %s%s", C.LL, i + 1, a.motion, a.outcome, R)

    subtasks = memory.get("subtasks")
    if subtasks:
        logger.info("")
        logger.info("%s─ Subtasks (%d) ─%s", C.SUBTASK, len(subtasks), R)
        for i, st in enumerate(subtasks):
            logger.info("  %s%2d. [%-10s] %s%s", C.SUBTASK, i + 1, st.status, st.description, R)

    spatial = memory.get("spatial_semantic")
    logger.info("")
    logger.info("%s─ Landmarks (%d / %d) ─%s", C.LANDMARK, len(spatial), len(LANDMARKS), R)
    for p in spatial:
        logger.info("  %s(%.2f, %.2f) %-22s %s%s", C.LANDMARK, p.x, p.y, p.label, p.detail, R)

    logger.info("")
    logger.info("%s─ Locomotion commands: %d ─%s", C.DIM, len(world.locomotion_log), R)

    conversation = memory.get("conversation")
    logger.info("")
    logger.info("%s─ Conversation (%d turns) ─%s", S, len(conversation), R)
    for turn in conversation:
        if turn["role"] == "user":
            logger.info("  %s[USER]  %s%s", C.USER, turn["text"][:120], R)
        else:
            logger.info("  %s[ROBOT] %s%s", C.SPEAK, turn["text"][:120], R)

    logger.info("")
    logger.info("%s─ Memory ─%s", C.DIM, R)
    for line in memory.to_prompt_text().split("\n"):
        logger.info("  %s%s%s", C.DIM, line, R)
    logger.info("%s══════════════════════════════════════════════════════════════════════%s", S, R)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Dummy robot integration test")
    parser.add_argument("--real-voice", action="store_true",
                        help="Use laptop microphone instead of scripted TTS interrupts")
    parser.add_argument("--mic-server", type=str, default=None,
                        help="URL of remote mic server (e.g. http://laptop:8089)")
    parser.add_argument("--max-time", type=float, default=120.0)
    parser.add_argument("--replan-interval", type=float, default=3.0)
    args = parser.parse_args()

    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        sys.exit("Error: set GEMINI_API_KEY environment variable")

    use_real_voice = args.real_voice or args.mic_server is not None
    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        sys.exit("Error: set OPENAI_API_KEY (needed for TTS)")

    _init_tts(openai_key)

    # --- Build components ---
    world = WorldState(x=0.0, y=0.0, yaw=0.0)
    memory_io = MemoryIO(root="artifacts/memory/dummy_test")
    memory = Memory(io=memory_io)
    robot = DummyRobotInterface(
        world, memory,
        speaker_url=args.mic_server,
        local_speaker=args.real_voice,
    )
    monitor = Monitor()

    def dummy_execute_motion(action: str, parameters_json: str) -> tuple[bool, str]:
        if action == "walk":
            robot.send_locomotion_command(0.0, 0.3, 0.0, 0.0)
        elif action == "rotate_left":
            robot.send_locomotion_command(0.0, 0.0, -0.4, 0.0)
        elif action == "rotate_right":
            robot.send_locomotion_command(0.0, 0.0, 0.4, 0.0)
        elif action == "stop":
            robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)
        return (True, "")

    executor = ActionExecutor(service_call_fn=dummy_execute_motion, monitor=monitor)
    dashboard = DummyDashboard()

    # --- Voice: real mic or scripted TTS ---
    if args.mic_server:
        from g1_agent.harness.voice import RemoteVoiceListener
        listener = RemoteVoiceListener(server_url=args.mic_server)
        voice_mode = f"remote mic ({args.mic_server})"
    elif args.real_voice:
        from g1_agent.harness.voice import VoiceListener
        listener = VoiceListener()
        voice_mode = "local microphone"
    else:
        listener = DummyVoiceListener(memory)
        voice_mode = "scripted TTS interrupts"

    inner_planner = HighLevelPlanner(gemini_api_key=gemini_key, model="gemini-robotics-er-1.6-preview")
    inner_planner.initialize()
    planner = LoggingPlanner(inner_planner)

    inner_low_level = LowLevelAgent(gemini_api_key=gemini_key, model="gemini-robotics-er-1.6-preview")
    inner_low_level.initialize()
    low_level = LoggingLowLevel(inner_low_level, world)

    loop = AgentLoop(
        planner=planner,
        low_level=low_level,
        executor=executor,
        get_camera_frame_fn=robot.get_camera_frame,
        speak_fn=robot.speak,
        listener=listener,
        memory=memory,
        dashboard=dashboard,
        replan_interval=args.replan_interval,
        voice_poll_interval=0.1,
    )

    # --- Seed initial command ---
    if not use_real_voice:
        memory.update("conversation", {
            "role": "user",
            "text": "Go to the kitchen and bring back the ball.",
        })
        logger.info("%sSynthesizing initial command via TTS...%s", C.DIM, C.RESET)
        initial_wav = _text_to_wav("Go to the kitchen and bring back the ball.")
        logger.info("  %sWAV: %.1f KB%s", C.DIM, len(initial_wav) / 1024, C.RESET)
        listener._pending_wav = initial_wav

    stop_event = threading.Event()

    def _handle_sigint(*_):
        logger.info("\n%sCtrl+C — shutting down...%s", C.VOICE, C.RESET)
        stop_event.set()
        loop.stop()

    signal.signal(signal.SIGINT, _handle_sigint)
    start = time.monotonic()

    # --- Banner ---
    logger.info("")
    logger.info("%s══════════════════════════════════════════════════════════════════════%s",
                C.BOLD, C.RESET)
    logger.info("%sDUMMY TEST%s — AgentLoop (concurrent) + Gemini", C.BOLD, C.RESET)
    logger.info("  Voice      : %s%s%s", C.VOICE, voice_mode, C.RESET)
    logger.info("  Max time   : %.0fs", args.max_time)
    logger.info("  Replan     : %.1fs", args.replan_interval)
    if not use_real_voice:
        logger.info("  %sVoice schedule:%s", C.VOICE, C.RESET)
        for delay, text in VOICE_SCHEDULE:
            logger.info("    %st=%.0fs:%s %s", C.VOICE, delay, C.RESET, text[:60])
        logger.info("  %sCommand:%s %s'Go to the kitchen and bring back the ball.'%s",
                    C.USER, C.RESET, C.USER, C.RESET)
    else:
        logger.info("  %sSpeak into your mic to give commands.%s", C.USER, C.RESET)
    logger.info("  %sWorld events:%s", C.LANDMARK, C.RESET)
    for delay, etype, data in WORLD_EVENTS:
        label = data[4] if etype == "add_landmark" else (data if isinstance(data, str) else data[0])
        logger.info("    %st=%.0fs:%s %s %s", C.LANDMARK, delay, C.RESET, etype, label)
    logger.info("%s══════════════════════════════════════════════════════════════════════%s",
                C.BOLD, C.RESET)

    # --- Start real voice listener if needed ---
    if use_real_voice:
        listener.start()

    # --- Background threads ---
    if not use_real_voice:
        threading.Thread(
            target=_voice_scheduler,
            args=(VOICE_SCHEDULE, listener, start, stop_event),
            daemon=True, name="voice-scheduler",
        ).start()

    threading.Thread(
        target=_world_event_scheduler,
        args=(WORLD_EVENTS, world, start, stop_event),
        daemon=True, name="world-events",
    ).start()

    threading.Thread(
        target=_status_monitor,
        args=(world, memory, start, stop_event),
        daemon=True, name="status-monitor",
    ).start()

    def _timeout():
        stop_event.wait(args.max_time)
        if not stop_event.is_set():
            logger.info("%s[TIMEOUT] %.0fs reached%s", C.VOICE, args.max_time, C.RESET)
            stop_event.set()
            loop.stop()

    threading.Thread(target=_timeout, daemon=True, name="timeout").start()

    # --- Run ---
    loop.run()
    try:
        stop_event.wait()
    except KeyboardInterrupt:
        pass
    stop_event.set()
    loop.stop()
    elapsed = time.monotonic() - start
    _print_summary(world, memory, elapsed)


if __name__ == "__main__":
    main()
