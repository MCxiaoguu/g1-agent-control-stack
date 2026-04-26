"""Two-speed coordinator: slow high-level planner, fast low-level executor+monitor.

High-level: queries the planner, which returns EITHER a motion OR speech (never both).
  - Motion: submitted to executor, high-level blocks until done/failed/timeout.
    On failure, control returns to planner immediately (which may then choose to speak).
  - Speech: played synchronously, then back to the top of the loop.

Low-level: runs at ~50ms inside the executor thread. Executes the action while
    the monitor polls robot state. Signals back via a per-submission ActionHandle.
"""

import logging
import time

from agent.high_level.memory import Memory, SlamSnapshot
from agent.high_level.planner import GeminiAgent
from agent.interaction.robot_interface import RobotInterface
from agent.interaction.ros_bridge import RosBridge
from agent.low_level.executor import ActionExecutor
from agent.low_level.monitor import ActionStatus
from agent.logger import DashboardServer

logger = logging.getLogger(__name__)


class ReplanLoop:

    def __init__(
        self,
        agent: GeminiAgent,
        executor: ActionExecutor,
        robot: RobotInterface,
        listener,
        memory: Memory,
        ros_bridge: RosBridge,
        dashboard: DashboardServer,
        replan_interval: float = 5.0,
        action_duration: float = 15.0,
    ):
        self._agent = agent
        self._executor = executor
        self._robot = robot
        self._listener = listener
        self._memory = memory
        self._ros_bridge = ros_bridge
        self._dashboard = dashboard
        self._replan_interval = replan_interval
        self._action_duration = action_duration
        self._shutdown = False

    def run(self) -> None:
        logger.info("ReplanLoop starting (high-level every %.1fs, low-level ~50ms)",
                    self._replan_interval)
        try:
            while not self._shutdown:
                self.high_level_cycle()
        except KeyboardInterrupt:
            pass

    def stop(self) -> None:
        self._shutdown = True
        self._executor.stop()
        self._listener.stop()
        self._ros_bridge.stop()

    def high_level_cycle(self) -> None:
        # 0. Refresh SLAM in memory from ROS bridge
        pose = self._ros_bridge.get_pose()
        map_summary = self._ros_bridge.get_map_summary()
        self._memory.update("slam", SlamSnapshot(
            x=pose["x"], y=pose["y"], yaw=pose["yaw"],
            map_summary=map_summary,
        ))

        # 1. Observe
        frame = self._robot.get_camera_frame()
        audio_bytes = self._listener.flush_audio()
        memory_text = self._memory.to_prompt_text()

        # 2. Decide — planner returns EITHER motion OR speech, not both
        try:
            result = self._agent.get_action(
                frame=frame,
                audio_bytes=audio_bytes,
                memory_text=memory_text,
            )
        except Exception:
            logger.exception("get_action failed, defaulting to stop")
            #TODO: probably speak back as well. e.g. "Oops somethign went wrong, I'll stop here for now."
            result = {"motion": "stop", "speech": None, "objective": None}

        # 3. Update objective if planner changed it
        if result.get("objective") and result["objective"].strip():
            self._memory.update("objective", result["objective"].strip()[:500])

        # 4. Dispatch — either act or speak
        if result.get("speech") and result["speech"].strip():
            self._do_speak(result["speech"])
            self._push_dashboard(motion="stop", speech=result["speech"])
        else:
            motion = result.get("motion", "stop")
            outcome = self._do_action(motion)
            self._memory.update("action", (motion, outcome)) #TODO: whether to explicit mention the failed outcome.
            self._push_dashboard(motion=motion, speech=None)
            if outcome == "failed": #force to start the next loop. 
                #this might get confusing, since the return here actually forces this loop to stop and continue to the next, not stopping the entire loop.
                return 

    def _do_action(self, motion: str) -> str:
        """Submit motion to executor, block until done/failed/timeout. Returns outcome."""
        handle = self._executor.submit_motion(motion, duration=self._action_duration)
        finished = handle.done.wait(timeout=self._replan_interval)

        if not finished:
            logger.debug("Replan timer expired, action still running")
            return "success"

        if handle.status == ActionStatus.FAILED:
            logger.warning("Low-level reports FAILED, returning to planner")
            return "failed"

        return "success"

    def _do_speak(self, text: str) -> None:
        """Speak synchronously — mutes listener, plays TTS, unmutes."""
        self._listener.mute(10.0) #TODO: better way to handle this? e.g. if TTS is still playing after 10s, we might cut it off.
        duration = self._robot.speak(text)
        if duration > 0:
            self._listener.mute(duration + 1.0)

    def _push_dashboard(self, motion: str, speech: str | None) -> None:
        self._dashboard.update_state(
            motion=motion,
            objective=self._memory.get("objective"),
            memory=self._memory.get("context"),
            speech=speech,
        )
