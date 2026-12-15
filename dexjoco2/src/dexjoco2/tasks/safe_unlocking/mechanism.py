"""Safe keypad sensing and physical latch actuation."""

import numpy as np
from .config import CONSTRAINT_LIMITS, KEYPAD_KEYS
from .geometry import checked_pose, rotation


HANDLE_RESISTANCE_PROFILE = dict(travel_degrees=90., edge_width_degrees=15.,
                                running_mid_nm=1., running_edge_nm=1.8,
                                static_extra_nm=.2, static_speed_rad_s=.08)


def handle_resistance_profile(config=None):
    from .config import SafeUnlockingConfig
    config = config or SafeUnlockingConfig()
    return dict(HANDLE_RESISTANCE_PROFILE, running_mid_nm=config.running_mid_nm,
                running_edge_nm=config.running_edge_nm, static_extra_nm=config.static_extra_nm)


def handle_brake_torque_limit(angle_degrees, angular_speed, config=None):
    """Passive brake cap: smooth end resistance plus a low-speed friction peak.

    The zero-speed force drive supplies the actual opposing torque. We never
    apply a forward torque, set a handle pose, or use this curve as an end stop.
    """
    p = handle_resistance_profile(config)
    if not np.isfinite([angle_degrees, angular_speed]).all():
        raise ValueError('Handle angle and speed must be finite')
    def smooth(value):
        value = float(np.clip(value, 0., 1.))
        return value*value*(3.-2.*value)
    start = smooth(1.-angle_degrees/p['edge_width_degrees'])
    end = smooth((angle_degrees-(p['travel_degrees']-p['edge_width_degrees']))/p['edge_width_degrees'])
    running = p['running_mid_nm']+(p['running_edge_nm']-p['running_mid_nm'])*(start+end)
    static = p['static_extra_nm']*np.exp(-(angular_speed/p['static_speed_rad_s'])**2)
    return float(running+static)


def read_buttons(door, poses, anchors, pressed, config):
    door = checked_pose(door)
    poses, anchors = np.asarray(poses, dtype=float), np.asarray(anchors, dtype=float)
    if (poses.shape != (12, 7) or anchors.shape != (12, 3) or not isinstance(pressed, np.ndarray)
            or pressed.shape != (12,) or pressed.dtype != np.bool_
            or not np.isfinite(anchors).all()):
        raise ValueError('Expected twelve button poses, finite anchors and boolean latch states')
    poses = np.stack([checked_pose(pose) for pose in poses])
    relative = rotation(door).inv().apply(poses[:, :3]-door[:3])-anchors
    depths = relative[:, 1]
    errors = dict(button_lateral_m=float(np.linalg.norm(relative[:, [0, 2]], axis=1).max()),
                  button_overtravel_m=float(np.maximum(np.maximum(-depths, depths-.003), 0).max()),
                  button_rotation_degrees=max(float(np.degrees((rotation(door).inv()*rotation(p)).magnitude()))
                                              for p in poses))
    # A displaced or detached key is an integrity failure, never an input.
    if any(errors[name] > CONSTRAINT_LIMITS[name] for name in errors):
        return depths, [], errors
    # One input per physical down edge; a held or bouncing key cannot repeat.
    down = depths >= config.button_press_depth_m
    rising = np.flatnonzero(down & ~pressed)
    pressed |= down
    pressed[depths <= config.button_release_depth_m] = False
    # Simultaneous presses are ambiguous and do not invent an ordering.
    return depths, ([KEYPAD_KEYS[int(rising[0])]] if len(rising) == 1 else []), errors


def set_lock(stage, latch, unlocked):
    from pxr import Usd
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        latch.GetJointEnabledAttr().Set(not unlocked)
