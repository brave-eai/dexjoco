"""Optional live input smoothing; replay uses recorded targets.

Independent implementation of Casiez et al., CHI 2012, One Euro filter:
https://gery.casiez.net/1euro/
The speed estimate uses error against the previous filtered value, as in the
authors' Python implementation. Rotations use world-frame log/exp and shortest
arcs, not Euler angles or component-wise quaternion filtering.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class InputFilterConfig:
    mode: str = 'none'
    min_cutoff: float = 1.5
    position_beta: float = 8.
    rotation_beta: float = 1.5
    hand_beta: float = .5
    derivative_cutoff: float = 1.

    def __post_init__(self):
        if self.mode not in ('none', 'one-euro'):
            raise ValueError('Unknown input filter mode')
        for name in ('min_cutoff', 'derivative_cutoff', 'position_beta', 'rotation_beta', 'hand_beta'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0 or (name.endswith('cutoff') and value == 0):
                raise ValueError(f'Invalid filter {name}: {value}')


def add_input_filter_arguments(parser):
    parser.add_argument('--input-filter', choices=('none', 'one-euro'), default='none',
                        help='Optional live wrist/hand smoothing before IK; recorded actions include filtering.')
    parser.add_argument('--filter-min-cutoff', type=float, default=1.5, help='Stationary cutoff in Hz; lower is smoother but slower.')
    parser.add_argument('--filter-position-beta', type=float, default=8., help='Wrist position speed response, in 1/m.')
    parser.add_argument('--filter-rotation-beta', type=float, default=1.5, help='Wrist rotation speed response, in 1/rad.')
    parser.add_argument('--filter-hand-beta', type=float, default=.5, help='Finger joint speed response, in 1/rad.')


def config_from_args(args):
    return InputFilterConfig(args.input_filter, args.filter_min_cutoff,
                             args.filter_position_beta, args.filter_rotation_beta, args.filter_hand_beta)


class OneEuro:
    """Filter one vector or wxyz rotation using monotonic receive timestamps.

    Duplicate/out-of-order packets hold the output without advancing history.
    The caller resets at Enable, Hold, input loss and scene Reset.
    """
    def __init__(self, config, beta, *, rotation=False, isotropic=False):
        self.config, self.beta = config, beta
        self.rotation, self.isotropic = rotation, isotropic
        self.value = self.stamp = self.velocity = None

    @staticmethod
    def alpha(cutoff, dt):
        scaled = 2 * np.pi * cutoff * dt
        return scaled / (1 + scaled)

    def update(self, value, stamp):
        value = np.asarray(value, dtype=np.float64)
        if value.ndim != 1 or not np.isfinite(value).all() or not np.isfinite(stamp):
            raise ValueError('Filter requires a finite vector and timestamp')
        if self.rotation and (value.shape != (4,) or not np.isclose(np.linalg.norm(value), 1, atol=1e-6)):
            raise ValueError('Expected a unit wxyz quaternion')
        if self.value is None:
            self.value, self.stamp = value.copy(), stamp
            self.velocity = np.zeros(3 if self.rotation else value.shape)
            return self.value.copy()
        if value.shape != self.value.shape:
            raise ValueError('Filter input shape changed')
        if stamp <= self.stamp:
            return self.value.copy()
        dt = stamp - self.stamp
        if self.rotation:
            previous = Rotation.from_quat(self.value[[1, 2, 3, 0]])
            incoming = Rotation.from_quat(value[[1, 2, 3, 0]])
            error = (incoming * previous.inv()).as_rotvec()
        else:
            error = value - self.value
        derivative_alpha = self.alpha(self.config.derivative_cutoff, dt)
        self.velocity += derivative_alpha * (error / dt - self.velocity)
        speed = np.linalg.norm(self.velocity) if self.rotation or self.isotropic else np.abs(self.velocity)
        alpha = self.alpha(self.config.min_cutoff + self.beta * speed, dt)
        if self.rotation:
            result = (Rotation.from_rotvec(alpha * error) * previous).as_quat()[[3, 0, 1, 2]]
            if np.dot(result, self.value) < 0:
                result = -result
            self.value = result
        else:
            self.value += alpha * error
        self.stamp = stamp
        return self.value.copy()


class TeleopInputFilter:
    def __init__(self, config=None):
        self.config = config or InputFilterConfig()
        self.reset()

    def reset(self):
        self.filters = {}

    def reset_pose(self):
        """Relatch tracker origins without interrupting hand smoothing."""
        self.filters = {key: value for key, value in self.filters.items() if key[1] == 'hand'}

    def _update(self, key, value, stamp, beta, **kwargs):
        if self.config.mode == 'none':
            return np.array(value, dtype=np.float64, copy=True)
        if key not in self.filters:
            self.filters[key] = OneEuro(self.config, beta, **kwargs)
        return self.filters[key].update(value, stamp)

    def hand(self, side, value, stamp):
        return self._update((side, 'hand'), value, stamp, self.config.hand_beta)

    def pose(self, side, position, quaternion, stamp):
        return (self._update((side, 'position'), position, stamp, self.config.position_beta, isotropic=True),
                self._update((side, 'rotation'), quaternion, stamp, self.config.rotation_beta, rotation=True))

    def metadata(self):
        return dict(asdict(self.config), implementation='teleop_one_euro_v1',
                    clock='accepted packet local monotonic receive time',
                    stage='live targets before IK/blend; enabled mode clips hand limits before filtering',
                    pose_frame='canonical Sharpa wrist, world coordinates',
                    replay='execute recorded filtered actions/prelude directly; do not filter again')
