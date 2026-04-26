"""Two-level coordinator: high-level planner decomposes into subtasks,
low-level agent executes each with atomic motions.

High-level: queries the planner, which returns EITHER a subtask OR speech.
  - Subtask: handed to execute_subtask(), which runs the low-level agent loop.
  - Speech: played synchronously, then back to the top of the plan loop.

Low-level: given a subtask, picks motions (walk/rotate/stop) each cycle.
  Signals done when subtask is complete, or returns failed/preempted.
"""

import logging
import time

from agent.high_level.memory import Memory, SlamSnapshot
from agent.high_level.planner import HighLevelPlanner
from agent.high_level.task import Subtask
from agent.interaction.robot_interface import RobotInterface
from agent.interaction.ros_bridge import RosBridge
from agent.low_level.executor import ActionExecutor
from agent.low_level.low_level_agent import LowLevelAgent
from agent.low_level.monitor import ActionStatus
from agent.logger import DashboardServer

logger = logging.getLogger(__name__)


class ReplanLoop:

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
        subtask_timeout: float = 60.0,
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
        self._subtask_timeout = subtask_timeout
        self._shutdown = False

    def run(self) -> None:
        logger.info("ReplanLoop starting")
        try:
            while not self._shutdown:
                self._plan_cycle()
        except KeyboardInterrupt:
            pass

    def stop(self) -> None:
        self._shutdown = True
        self._executor.stop()
        self._listener.stop()
        self._ros_bridge.stop()

    # --- high-level: subtask XOR speech ---

    def _plan_cycle(self) -> None:
        self._refresh_slam()
        audio_bytes = self._listener.flush_audio()
        memory_text = self._memory.to_prompt_text()
        conversation = self._memory.get("conversation")

        result = self._planner.get_plan(
            memory_text=memory_text,
            audio_bytes=audio_bytes,
            conversation=conversation,
        )

        if result.objective and result.objective.strip():
            self._memory.update("objective", result.objective.strip()[:500])

        if result.speech and result.speech.strip():
            self._memory.update("conversation", {"role": "model", "text": result.speech})
            self._do_speak(result.speech)
            self._push_dashboard(motion="stop", speech=result.speech)
        elif result.subtask:
            outcome = self._execute_subtask(result.subtask)
            self._memory.update("subtask_outcome", (result.subtask.description, outcome))
            self._push_dashboard(motion="stop", speech=None)

    # --- low-level: motion + done flag ---

    def _execute_subtask(self, subtask: Subtask) -> str:
        self._memory.update("current_subtask", subtask)
        self._memory.update("status", "executing_subtask")
        deadline = time.monotonic() + self._subtask_timeout

        while not self._shutdown and time.monotonic() < deadline:
            self._refresh_slam()
            frame = self._robot.get_camera_frame()
            memory_text = self._memory.to_prompt_text()

            result = self._low_level.get_action(
                subtask=subtask.description,
                frame=frame,
                memory_text=memory_text,
            )

            if result.get("done"):
                self._memory.update("status", "idle")
                return "done"

            motion = result.get("motion", "stop")
            outcome = self._do_action(motion)
            self._memory.update("action", (motion, outcome))
            self._push_dashboard(motion=motion, speech=None)

            if outcome == "failed":
                self._memory.update("status", "idle")
                return "failed"

        self._memory.update("status", "idle")
        logger.warning("Subtask timed out: %s", subtask.description)
        return "timeout"

    # --- shared helpers (unchanged from original) ---

    def _do_action(self, motion: str) -> str:
        handle = self._executor.submit_motion(motion, duration=self._action_duration)
        finished = handle.done.wait(timeout=self._replan_interval)

        if not finished:
            return "success"

        if handle.status == ActionStatus.FAILED:
            logger.warning("Low-level reports FAILED, returning to planner")
            return "failed"

        return "success"

    def _do_speak(self, text: str) -> None:
        self._listener.mute(10.0)
        duration = self._robot.speak(text)
        if duration > 0:
            self._listener.mute(duration + 1.0)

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
