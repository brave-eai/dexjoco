"""Passive door catch: strong at closure, free beyond the release angle."""
import math

from .config import MicrowaveCookConfig


def door_detent_torque(angle_rad: float, config: MicrowaveCookConfig) -> float:
    """Closing torque in N m; the authored hinge opens towards negative angles.

    Unlike velocity damping, the catch resists even a slow pull. Its smooth
    falloff forms a short potential well and catches again on closing, without
    teleporting the door or carrying hidden latch state across reset/replay.
    The native hinge drive supplies the small damping outside this well.
    """
    if not math.isfinite(angle_rad):
        raise ValueError('Microwave door angle must be finite')
    opening = max(0., -angle_rad)
    fraction = min(1., opening / math.radians(config.door_detent_release_degrees))
    return config.door_detent_torque_nm * (1. - fraction * fraction * (3. - 2. * fraction))
