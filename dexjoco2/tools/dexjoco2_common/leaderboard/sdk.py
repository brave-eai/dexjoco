"""Optional NumPy policy adapter. The transport and offline CLI remain standard-library only."""

from collections.abc import Iterator
from dataclasses import dataclass
import os

from .bundle import PROTOCOL
from .protocol import ASYNC


@dataclass(frozen=True)
class Observation:
    step: int
    instruction: str
    sides: tuple
    images: dict
    state: object
    finger_wrench: object
    deform_map: object
    sample_ticks: dict
    sample_valid: dict
    fresh: dict

    @classmethod
    def decode(cls, episode, header, buffers):
        import numpy as np
        arrays = {s["name"]: np.frombuffer(buffers[s["name"]], dtype=s["dtype"]).reshape(s["shape"])
                  for s in header["buffers"]}
        return cls(header["step"], episode["instruction"], tuple(episode["sides"]),
                   {k: arrays[k] for k in episode["cameras"]}, arrays["proprioception"].reshape(-1),
                   arrays.get("finger_wrench"), arrays.get("deform_map"),
                   header["sample_ticks"], header["sample_valid"],
                   {k: arrays[k + "_fresh"].view(bool) for k in header["sample_ticks"]})


@dataclass(frozen=True)
class ActionChunk:
    actions: object
    target_step: int | None = None
    revision: int = 0


class Policy:
    """Implement predict, optionally reset and configure. Return a vector, chunk or Async iterator."""

    feedback = False
    device = os.environ.get("DEXJOCO_POLICY_DEVICE", "cpu")
    episode: dict

    def reset(self, episode):
        pass

    def predict(self, observation):
        raise NotImplementedError

    def act(self, header, buffers):
        import numpy as np
        obs = Observation.decode(self.episode, header, buffers)

        def message(value):
            chunk = value if isinstance(value, ActionChunk) else ActionChunk(value)
            actions = np.asarray(chunk.actions)
            if actions.ndim == 1:
                actions = actions[None]
            if (actions.ndim != 2 or not len(actions) or actions.shape[1] != len(obs.state)
                    or actions.dtype.kind not in "iuf" or not np.isfinite(actions).all()):
                raise ValueError(f"Expected finite actions with shape (N, {len(obs.state)})")
            target = chunk.target_step
            if self.episode["mode"] != ASYNC and target is None:
                target = obs.step
            return dict(protocol=PROTOCOL, type="action", session=header["session"], observation_step=obs.step,
                        target_step=target, revision=chunk.revision, actions=actions.tolist())

        result = self.predict(obs)
        if isinstance(result, Iterator):
            if self.episode["mode"] != ASYNC:
                raise ValueError("Streaming actions require real_time_async")
            return (message(item) for item in result)
        return message(result)
