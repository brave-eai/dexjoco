"""Public policy interface and offline benchmark tools."""

from .sdk import ActionChunk, Observation, Policy

__all__ = ["ActionChunk", "Observation", "Policy", "serve"]


def serve(backend):
    """Start one policy factory on the evaluator's stdio connection."""
    from .service import serve as start
    start(backend)
