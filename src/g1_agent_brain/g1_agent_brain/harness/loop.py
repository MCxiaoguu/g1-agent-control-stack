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

import json
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

from google.genai import types

from g1_agent_brain.high_level.memory import Memory
from g1_agent_brain.high_level.planner import HighLevelPlanner
from g1_agent_brain.high_level.task import PlanResult, Subtask
from g1_agent_brain.low_level.executor import ActionExecutor
from g1_agent_brain.low_level.low_level_agent import LowLevelAgent
from g1_agent_brain.logger import DashboardServer

logger = logging.getLogger(__name__)

_MAX_QUERY_TURNS = 5


class AgentLoop:

    def __init__(
        self,
        planner: HighLevelPlanner,
        low_level: LowLevelAgent,
        executor: ActionExecutor,
        get_camera_frame_fn: Callable,
        speak_fn: Callable,
        listener,
        memory: Memory,
        dashboard: DashboardServer,
        slam_detection,
        replan_interval: float = 5.0,
        voice_poll_interval: float = 0.1,
    ):
        self._planner = planner
        self._low_level = low_level
        self._executor = executor
        self._get_camera_frame = get_camera_frame_fn
        self._speak = speak_fn
        self._listener = listener
        self._memory = memory
        self._dashboard = dashboard
        self._slam_detection = slam_detection
        self._replan_interval = replan_interval
        self._voice_poll_interval = voice_poll_interval
        self._shutdown = False
        self._replan_now = threading.Event()
        self._planner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._generation = 0
        self._gen_lock = threading.Lock()

    def run(self) -> None:
        logger.info("AgentLoop starting (high-level + low-level threads)")
        if self._slam_detection is not None:
            self._slam_detection.start()
        threading.Thread(target=self._low_level_loop, daemon=True, name="low-level").start()
        threading.Thread(target=self._high_level_loop, daemon=True, name="high-level").start()

    def stop(self) -> None:
        self._shutdown = True
        self._replan_now.set()
        self._executor.stop()
        self._planner_pool.shutdown(wait=False)
        if self._slam_detection is not None:
            self._slam_detection.stop()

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

        self._consume_typed_input()
        audio_bytes = self._listener.flush_audio()
        frame = self._get_camera_frame()
        future = self._submit_planner_call(audio_bytes, frame)

        while not future.done() and not self._shutdown:
            time.sleep(self._voice_poll_interval)
            self._consume_typed_input()
            new_audio = self._listener.flush_audio()
            if new_audio is not None and len(new_audio) > 44:
                logger.info("Voice detected during planner call, discarding stale result")
                self._invalidate_generation()
                self._memory.preempt_active_subtask()
                future = self._submit_planner_call(new_audio, self._get_camera_frame())

        if self._shutdown:
            return

        result, gen = future.result()
        if result is None or not self._is_current_generation(gen):
            return

        self._apply_plan_result(result)

        deadline = time.monotonic() + self._replan_interval
        while time.monotonic() < deadline and not self._replan_now.is_set() and not self._shutdown:
            self._consume_typed_input()
            new_audio = self._listener.flush_audio()
            if new_audio is not None and len(new_audio) > 44:
                logger.info("Voice detected, triggering immediate replan")
                self._memory.preempt_active_subtask()
                future = self._submit_planner_call(new_audio, self._get_camera_frame())
                while not future.done() and not self._shutdown:
                    time.sleep(self._voice_poll_interval)
                    newer_audio = self._listener.flush_audio()
                    if newer_audio is not None and len(newer_audio) > 44:
                        logger.info("Another voice during planner call, restarting")
                        self._invalidate_generation()
                        self._memory.preempt_active_subtask()
                        future = self._submit_planner_call(newer_audio, self._get_camera_frame())
                if not self._shutdown:
                    result, gen = future.result()
                    if result is not None and self._is_current_generation(gen):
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
            return self._run_planner_turns(
                memory_text=memory_text,
                audio_bytes=audio_bytes,
                conversation=conversation,
                frame=frame,
                gen=gen,
            ), gen

        return self._planner_pool.submit(call)

    def _run_planner_turns(
        self,
        memory_text: str,
        audio_bytes: bytes,
        conversation: list[dict],
        frame,
        gen: int,
    ) -> PlanResult | None:
        """Multi-turn loop: resolve query_object calls, then accept plan call."""
        extra_contents: list[types.Content] = []

        for turn in range(_MAX_QUERY_TURNS):
            if not self._is_current_generation(gen):
                logger.info("[PLANNER] generation invalidated at turn %d, aborting", turn)
                return None

            fn_name, args = self._planner.get_plan(
                memory_text=memory_text,
                audio_bytes=audio_bytes,
                conversation=conversation,
                frame=frame,
                extra_contents=extra_contents if extra_contents else None,
            )

            if fn_name == "query_object":
                label = args.get("label", "")
                get_pose = bool(args.get("get_pose", False))
                result = self._resolve_query_object(label, get_pose)
                logger.info("[PLANNER] query_object('%s', get_pose=%s) → %s",
                            label, get_pose, result)

                # Append model's function call and our function response
                extra_contents.append(types.Content(
                    role="model",
                    parts=[types.Part(function_call=types.FunctionCall(
                        name="query_object", args=args
                    ))],
                ))
                extra_contents.append(types.Content(
                    role="user",
                    parts=[types.Part(function_response=types.FunctionResponse(
                        name="query_object",
                        response={"result": result},
                    ))],
                ))
                continue

            if fn_name == "plan":
                subtask = None
                if args.get("subtask"):
                    st = args["subtask"]
                    subtask = Subtask(
                        description=st.get("description", ""),
                        completion_hint=st.get("completion_hint", ""),
                    )
                result = PlanResult(
                    subtask=subtask,
                    speech=args.get("speech"),
                    objective=args.get("objective"),
                    user_said=args.get("user_said"),
                )
                logger.info("[PLANNER] result  subtask=%s  speech=%s  user_said=%s",
                            result.subtask.description if result.subtask else None,
                            repr(result.speech[:60]) if result.speech else None,
                            repr(result.user_said[:60]) if result.user_said else None)
                return result

            logger.warning("[PLANNER] unexpected function call: %s", fn_name)
            break

        raise ValueError(f"Planner did not call plan() within {_MAX_QUERY_TURNS} turns")

    def _resolve_query_object(self, label: str, get_pose: bool) -> dict | None:
        """Look up label in SlamMemoryStore. Returns None if not found."""
        if self._memory.slam_store is None:
            return None
        return self._memory.slam_store.query(label, get_pose=get_pose)

    def _invalidate_generation(self) -> None:
        with self._gen_lock:
            self._generation += 1

    def _is_current_generation(self, gen: int) -> bool:
        with self._gen_lock:
            return gen == self._generation

    def _apply_plan_result(self, result: PlanResult) -> None:
        self._memory.apply_plan_result(result)

        has_speech = result.speech and result.speech.strip()
        has_subtask = result.subtask is not None

        if has_speech:
            if has_subtask:
                threading.Thread(target=self._speak, args=(result.speech,), daemon=True, name="tts").start()
            else:
                self._speak(result.speech)

        self._push_dashboard(
            motion="stop",
            speech=result.speech if has_speech else None,
        )

    def _consume_typed_input(self) -> None:
        if hasattr(self._listener, "get_typed_text"):
            text = self._listener.get_typed_text()
            if text:
                logger.info("Typed command: %s", text)
                self._memory.record_user_input(text)
                self._invalidate_generation()
                self._memory.preempt_active_subtask()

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

        frame = self._get_camera_frame()
        memory_text = self._memory.to_prompt_text()

        result = self._low_level.get_action(
            subtask=subtask.description,
            frame=frame,
            memory_text=memory_text,
        )

        if self._shutdown:
            return

        current = self._memory.get("active_subtask")
        if current is None or current is not subtask:
            return

        if result.get("done"):
            self._executor.submit_motion("no_op")
            self._memory.update("action", ("done", "success"))
            self._memory.update("subtask_finish", "done")
            self._memory.update("status", "idle")
            self._push_dashboard(motion="done", speech=None)
            self._replan_now.set()
            return

        mode = result["mode"]
        params = result.get("params", {})
        self._executor.submit_motion(mode, params)
        active = self._executor.get_active_motion()
        self._memory.update("action", (active, "success"))
        self._push_dashboard(motion=active, speech=None)

    # --- shared helpers ---

    def _push_dashboard(self, motion: str, speech: str | None) -> None:
        self._dashboard.update_state(
            motion=motion,
            objective=self._memory.get("objective"),
            memory=self._memory.get("context"),
            speech=speech,
        )
