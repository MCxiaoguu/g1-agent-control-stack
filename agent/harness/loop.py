"""Concurrent two-thread coordinator.

High-level thread: monitors voice, queries planner on schedule or immediately
on voice interrupt. Planner calls run in a background thread so voice detection
is never blocked by an in-flight LLM call — stale results are discarded.

Low-level thread: polls memory for active subtask each cycle. If present,
gets action from LLM → executes motion → writes outcome. If subtask changes
underneath it, picks up the new one on next tick.

Memory is the shared coordination surface. Both threads read/write it
via the thread-safe Memory API.
"""

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from agent.high_level.memory import Memory, SlamSnapshot
from agent.high_level.planner import HighLevelPlanner
from agent.high_level.task import PlanResult, Subtask
from agent.interaction.robot_interface import RobotInterface
from agent.interaction.ros_bridge import RosBridge
from agent.low_level.executor import ActionExecutor
from agent.low_level.low_level_agent import LowLevelAgent
from agent.low_level.monitor import ActionStatus
from agent.logger import DashboardServer

logger = logging.getLogger(__name__)


class AgentLoop:

    def __init__(
        self,
        planner: HighLevelPlanner,
        low_level: LowLevelAgent,
        executor: ActionExecutor,
        robot: RobotInterface,
        listener,
        memory: Memory,
        ros_bridge: RosBridge,
        dashboard: DashboardServer,
        replan_interval: float = 5.0,
        action_duration: float = 15.0,
        voice_poll_interval: float = 0.1,
    ):
        self._planner = planner
        self._low_level = low_level
        self._executor = executor
        self._robot = robot
        self._listener = listener
        self._memory = memory
        self._ros_bridge = ros_bridge
        self._dashboard = dashboard
        self._replan_interval = replan_interval
        self._action_duration = action_duration
        self._voice_poll_interval = voice_poll_interval
        self._shutdown = False
        self._replan_now = threading.Event()
        self._planner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._generation = 0
        self._gen_lock = threading.Lock()

    def run(self) -> None:
        logger.info("AgentLoop starting (high-level + low-level threads)")
        threading.Thread(target=self._low_level_loop, daemon=True, name="low-level").start()
        threading.Thread(target=self._high_level_loop, daemon=True, name="high-level").start()

    def stop(self) -> None:
        self._shutdown = True
        self._replan_now.set()
        self._executor.stop()
        self._planner_pool.shutdown(wait=False)

    # --- high-level thread ---

    def _high_level_loop(self) -> None:
        while not self._shutdown:
            try:
                self._high_level_tick()
            except Exception:
                logger.exception("High-level tick failed, retrying")
                time.sleep(1.0)

    def _high_level_tick(self) -> None:
        if self._shutdown:
            return
        self._replan_now.clear()

        self._refresh_slam()
        self._consume_typed_input()
        audio_bytes = self._listener.flush_audio()
        frame = self._robot.get_camera_frame()
        future = self._submit_planner_call(audio_bytes, frame)

        while not future.done() and not self._shutdown:
            time.sleep(self._voice_poll_interval)
            self._consume_typed_input()
            new_audio = self._listener.flush_audio()
            if new_audio is not None and len(new_audio) > 44:
                logger.info("Voice detected during planner call, discarding stale result")
                self._invalidate_generation()
                self._preempt_active_subtask()
                self._refresh_slam()
                future = self._submit_planner_call(new_audio, self._robot.get_camera_frame())

        if self._shutdown:
            return

        result, gen = future.result()
        if not self._is_current_generation(gen):
            return

        self._apply_plan_result(result)

        deadline = time.monotonic() + self._replan_interval
        while time.monotonic() < deadline and not self._replan_now.is_set() and not self._shutdown:
            self._consume_typed_input()
            new_audio = self._listener.flush_audio()
            if new_audio is not None and len(new_audio) > 44:
                logger.info("Voice detected, triggering immediate replan")
                self._preempt_active_subtask()
                self._refresh_slam()
                future = self._submit_planner_call(new_audio, self._robot.get_camera_frame())
                while not future.done() and not self._shutdown:
                    time.sleep(self._voice_poll_interval)
                    newer_audio = self._listener.flush_audio()
                    if newer_audio is not None and len(newer_audio) > 44:
                        logger.info("Another voice during planner call, restarting")
                        self._invalidate_generation()
                        self._preempt_active_subtask()
                        self._refresh_slam()
                        future = self._submit_planner_call(newer_audio, self._robot.get_camera_frame())
                if not self._shutdown:
                    result, gen = future.result()
                    if self._is_current_generation(gen):
                        self._apply_plan_result(result)
                break
            time.sleep(self._voice_poll_interval)

    def _submit_planner_call(self, audio_bytes: bytes, frame=None) -> Future:
        memory_text = self._memory.to_prompt_text()
        conversation = self._memory.get("conversation")
        has_audio = audio_bytes is not None and len(audio_bytes) > 44
        has_frame = frame is not None
        logger.info("[PLANNER] called  audio=%s  frame=%s  conv=%d",
                    has_audio, has_frame, len(conversation))
        with self._gen_lock:
            self._generation += 1
            gen = self._generation
        def call():
            result = self._planner.get_plan(
                memory_text=memory_text,
                audio_bytes=audio_bytes,
                conversation=conversation,
                frame=frame,
            )
            logger.info("[PLANNER] result  subtask=%s  speech=%s  user_said=%s",
                        result.subtask.description if result.subtask else None,
                        repr(result.speech[:60]) if result.speech else None,
                        repr(result.user_said[:60]) if result.user_said else None)
            return result, gen
        return self._planner_pool.submit(call)

    def _invalidate_generation(self) -> None:
        with self._gen_lock:
            self._generation += 1

    def _is_current_generation(self, gen: int) -> bool:
        with self._gen_lock:
            return gen == self._generation

    def _apply_plan_result(self, result: PlanResult) -> None:
        if result.user_said:
            self._memory.update("conversation", {"role": "user", "text": result.user_said})
        if result.objective and result.objective.strip():
            self._memory.update("objective", result.objective.strip())

        has_speech = result.speech and result.speech.strip()
        has_subtask = result.subtask is not None

        if has_speech:
            self._memory.update("conversation", {"role": "model", "text": result.speech})
            if has_subtask:
                threading.Thread(target=self._do_speak, args=(result.speech,), daemon=True, name="tts").start()
            else:
                self._do_speak(result.speech)

        if has_subtask:
            self._preempt_active_subtask()
            self._memory.update("plan", [result.subtask])
            self._memory.update("subtask_start", None)
            self._memory.update("status", "executing_subtask")

        self._push_dashboard(
            motion="stop",
            speech=result.speech if has_speech else None,
        )

    def _consume_typed_input(self) -> None:
        if hasattr(self._listener, "get_typed_text"):
            text = self._listener.get_typed_text()
            if text:
                logger.info("Typed command: %s", text)
                self._memory.update("conversation", {"role": "user", "text": text})
                self._preempt_active_subtask()

    def _preempt_active_subtask(self) -> None:
        active = self._memory.get("active_subtask")
        if active:
            self._memory.update("subtask_finish", "preempted")

    # --- low-level thread ---

    def _low_level_loop(self) -> None:
        while not self._shutdown:
            try:
                self._low_level_tick()
            except Exception:
                logger.exception("Low-level tick failed, retrying")
                self._executor.stop()
                time.sleep(1.0)

    def _low_level_tick(self) -> None:
        if self._shutdown:
            return
        subtask = self._memory.get("active_subtask")
        if subtask is None:
            time.sleep(self._voice_poll_interval)
            return

        self._refresh_slam()
        frame = self._robot.get_camera_frame()
        memory_text = self._memory.to_prompt_text()

        result = self._low_level.get_action(
            subtask=subtask.description,
            frame=frame,
            memory_text=memory_text,
        )

        if self._shutdown:
            return

        if self._memory.get("active_subtask") is None:
            return

        if result.get("done"):
            self._memory.update("subtask_finish", "done")
            self._memory.update("status", "idle")
            self._replan_now.set()
            return

        motion = result["motion"]
        outcome = self._do_action(motion)
        self._memory.update("action", (motion, outcome))
        self._push_dashboard(motion=motion, speech=None)

        if outcome == "failed":
            self._memory.update("subtask_finish", "failed")
            self._memory.update("status", "idle")
            self._replan_now.set()

    # --- shared helpers ---

    def _do_action(self, motion: str) -> str:
        handle = self._executor.submit_motion(motion, duration=self._action_duration)
        finished = handle.done.wait(timeout=self._replan_interval)

        if not finished:
            return "success"

        if handle.status == ActionStatus.FAILED:
            logger.warning("Low-level reports FAILED")
            return "failed"

        return "success"

    def _do_speak(self, text: str) -> None:
        self._robot.speak(text)

    def _refresh_slam(self) -> None:
        pose = self._ros_bridge.get_pose()
        map_summary = self._ros_bridge.get_map_summary()
        self._memory.update("slam", SlamSnapshot(
            x=pose["x"], y=pose["y"], yaw=pose["yaw"],
            map_summary=map_summary,
        ))

    def _push_dashboard(self, motion: str, speech: str | None) -> None:
        self._dashboard.update_state(
            motion=motion,
            objective=self._memory.get("objective"),
            memory=self._memory.get("context"),
            speech=speech,
        )
