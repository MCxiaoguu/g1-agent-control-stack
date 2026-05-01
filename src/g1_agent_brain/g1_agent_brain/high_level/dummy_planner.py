import logging
from typing import Callable

from g1_agent_brain.high_level.bridge import BridgeClient
from g1_agent_brain.high_level.memory import Memory
from g1_agent_brain.high_level.task import PlanResult, Subtask
from g1_agent_brain.dashboard_server import DashboardServer

logger = logging.getLogger(__name__)


class DummyPlanner:
    """Pass-through planner for testing motion modes directly.

    Text input becomes a subtask verbatim. Audio input is ignored.
    When the low-level agent completes a subtask, speaks a templated
    announcement. Same interface as HighLevelPlanner.
    """

    def __init__(
        self,
        memory: Memory,
        bridge_host: str,
        bridge_port: int,
        dashboard: DashboardServer,
        **kwargs,
    ):
        self._memory = memory
        self._bridge = BridgeClient(bridge_host, bridge_port)
        self._dashboard = dashboard
        self._last_conversation_len = 0
        self._completion_announced = False

    def initialize(self) -> None:
        try:
            self._bridge.connect()
            self._bridge.call({"cmd": "ping"})
            logger.info("DummyPlanner bridge connected")
        except ConnectionRefusedError:
            logger.error("Bridge not running — start lerobot_bridge.py first")
        logger.info("DummyPlanner initialized")

    def run_planning_cycle(
        self,
        audio_bytes: bytes = b"",
        cancel_check: Callable[[], bool] | None = None,
    ) -> PlanResult | None:
        if cancel_check is not None and cancel_check():
            return None

        conversation = self._memory.get("conversation")
        new_user_text = self._extract_new_user_text(conversation)

        prev_status = self._memory.get("status")
        just_completed = (
            prev_status == "idle"
            and self._memory.get("active_subtask") is None
            and not self._completion_announced
        )

        if new_user_text:
            self._completion_announced = False
            result = PlanResult(
                subtask=Subtask(description=new_user_text),
                speech=None,
                objective=new_user_text,
                user_said=new_user_text,
            )
            self._memory.apply_plan_result(result)
            self._push_dashboard(motion="stop")
            logger.info("[DUMMY] subtask set: %s", new_user_text)
            return result

        if just_completed:
            self._completion_announced = True
            action_history = self._memory.get("action_history")
            last_action = action_history[-1].motion if action_history else "unknown"
            speech = "Done. Completed %s." % last_action
            self._speak(speech)
            self._push_dashboard(motion="done", speech=speech)
            logger.info("[DUMMY] announced completion")
            return PlanResult(speech=speech)

        return None

    def _extract_new_user_text(self, conversation: list[dict]) -> str | None:
        if len(conversation) > self._last_conversation_len:
            for turn in reversed(conversation[self._last_conversation_len:]):
                if turn.get("role") == "user":
                    self._last_conversation_len = len(conversation)
                    return turn.get("text")
        self._last_conversation_len = len(conversation)
        return None

    def _speak(self, text: str) -> float:
        pass
        # try:
        #     resp = self._bridge.call({"cmd": "speak", "text": text})
        #     return resp.get("duration", 0.0)
        # except Exception:
        #     logger.warning("Bridge speak failed", exc_info=True)
        #     return 0.0

    def _push_dashboard(self, motion: str, speech: str | None = None) -> None:
        self._dashboard.update_state(
            motion=motion,
            objective=self._memory.get("objective"),
            memory=self._memory.get("context"),
            speech=speech,
        )
