"""Workflow contracts for the control loop, without hardware or UI dependencies."""
from typing import Protocol


class StepControl(Protocol):
    """Optional ownership of physics stepping and capture-driven rendering.

    The owner supplies its own before-step actions. Without this capability,
    the loop advances the task/runtime with the teleop session's before_step.
    """

    def advance(self, *, render: bool = False, timings: dict | None = None) -> object: ...
    def needs_render(self) -> bool: ...


class Workflow(Protocol):
    """Required lifecycle hooks; optional stepping is explicitly selected by control."""

    @property
    def owns_task_end(self) -> bool: ...

    @property
    def complete(self) -> bool: ...

    @property
    def control(self) -> StepControl | None: ...

    def process_requests(self) -> None: ...
    def after_step(self, rendered: bool = False) -> None: ...
    def update(self) -> None: ...
