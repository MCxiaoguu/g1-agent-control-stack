"""Base class for motion modes and the built-in NoOp mode."""


NOOP_ACTION = {
    "navigate_cmd": [0.0, 0.0, 0.0],
    "base_height_command": 0.78,
}


class MotionModeBase:

    name: str = ""
    description: str = ""
    parameter_schema: dict = {}
    tool_spec: dict = {}

    def __init__(self, node, config: dict):
        self._node = node
        self._config = config

    def is_available(self) -> bool:
        return False

    def activate(self, params: dict) -> bool:
        return False

    def deactivate(self) -> None:
        pass

    def tick(self) -> dict | None:
        return None

    def is_finished(self) -> bool:
        return True


class NoOpMode(MotionModeBase):

    name = "no_op"
    description = "Safe stop — holds position with zero velocity."

    def __init__(self):
        super().__init__(node=None, config={})

    def is_available(self) -> bool:
        return True

    def activate(self, params: dict) -> bool:
        return True

    def tick(self) -> dict:
        return NOOP_ACTION.copy()

    def is_finished(self) -> bool:
        return True
