import logging

logger = logging.getLogger(__name__)


class Memory:
    """Persistent agent state updated each high-level cycle."""

    def __init__(self):
        pass

    def update(self, memory_text: str, objective_text: str) -> None:
        """Overwrite stored memory and objective with new values from the planner."""
        pass

    def get(self) -> tuple[str, str]:
        """Return current (memory, objective) to feed into the next planner cycle."""
        pass

    def clear(self) -> None:
        pass

