"""Task geometry and pose calculations."""

import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation


def checked_pose(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (7,) or not np.isfinite(value).all()
            or not np.isclose(np.linalg.norm(value[3:]), 1, atol=1e-5, rtol=0)):
        raise ValueError('Expected a finite pose with a normalized wxyz quaternion')
    return value.copy()


def rotation_wxyz(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('Expected a finite nonzero wxyz quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def card_below_worktop(card_pose, half_size, height, margin):
    """Fail only once the entire oriented card is below the support surface.

    Holding the card beyond the edge while above the counter is allowed, as
    are overhangs and resting contacts. A below-counter card cannot rest on it.
    """
    pose = checked_pose(card_pose)
    half = np.asarray(half_size, dtype=float)
    if (half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0)
            or not np.isfinite([height, margin]).all() or margin < 0):
        raise ValueError('Invalid worktop drop geometry')
    highest = pose[2] + np.abs(rotation_wxyz(pose[3:])[2]) @ half
    return bool(highest < height - margin)


@dataclass
class SwipeGeometry:
    """Detector geometry in the POS/card frames, in metres."""
    gates: np.ndarray                # A, B centres in POS frame
    gate_half: np.ndarray
    markers: np.ndarray              # C end, D midpoint (E is not used)
    marker_half: np.ndarray

    def __post_init__(self):
        for name in ('gates', 'gate_half', 'markers', 'marker_half'):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (2, 3) or not np.isfinite(value).all():
                raise ValueError(f'{name} must contain two finite 3D detector vectors')
            if name.endswith('half') and np.any(value < 0):
                raise ValueError('Detector half sizes must be nonnegative')
            setattr(self, name, value.copy())
        if np.linalg.norm(self.gates[1] - self.gates[0]) < 1e-12:
            raise ValueError('Swipe gates must define a nonzero A-to-B direction')

    @property
    def direction(self):
        # The authored slot arrows run from A to B (POS-local -Y).
        axis = self.gates[1] - self.gates[0]
        return axis / np.linalg.norm(axis)

    def metadata(self):
        return {name: getattr(self, name).tolist()
                for name in ('gates', 'gate_half', 'markers', 'marker_half')}

    @staticmethod
    def validate_sample(sample):
        for name in ('points', 'half'):
            value = np.asarray(sample[name])
            if value.shape != (2, 3) or not np.isfinite(value).all():
                raise ValueError(f'Invalid swipe detector sample: {name}')
        if np.any(sample['half'] < 0):
            raise ValueError('Detector half sizes must be nonnegative')

    def sample(self, card_pose, pos_pose):
        card_pose, pos_pose = checked_pose(card_pose), checked_pose(pos_pose)
        rc, rp = rotation_wxyz(card_pose[3:]), rotation_wxyz(pos_pose[3:])
        relative = rp.T @ rc
        centre = rp.T @ (card_pose[:3] - pos_pose[:3])
        points = centre + self.markers @ relative.T
        half = self.marker_half @ np.abs(relative).T
        return dict(points=points, half=half)

    def overlaps(self, sample):
        self.validate_sample(sample)
        delta = np.abs(sample['points'][None, :, :] - self.gates[:, None, :])
        half = sample['half'][None, :, :] + self.gate_half[:, None, :]
        return np.all(delta <= half + 1e-12, axis=2)

    def crossings(self, previous, current):
        """Swept overlaps of marker AABBs with gates, sorted within the step.

        Interpolated bounds avoid missing thin zones at 120/240 Hz. These are
        geometric trigger contacts, not physical force contacts with solid boxes.
        """
        self.validate_sample(previous)
        self.validate_sample(current)
        events = []
        for gate in range(2):
            for marker in range(len(self.markers)):
                start, end = previous['points'][marker], current['points'][marker]
                h0, h1 = previous['half'][marker], current['half'][marker]
                lo, hi = self.gates[gate]-self.gate_half[gate], self.gates[gate]+self.gate_half[gate]
                enter, leave = 0., 1.
                # Linear inequalities: moving upper >= gate lower, lower <= upper.
                for value, delta in zip(np.r_[start+h0-lo, hi-start+h0],
                                        np.r_[end-start+h1-h0, start-end+h1-h0]):
                    if abs(delta) < 1e-12:
                        if value < 0:
                            leave = -1
                            break
                    elif delta > 0:
                        enter = max(enter, -value/delta)
                    else:
                        leave = min(leave, -value/delta)
                if enter <= leave+1e-10 and 0 <= enter <= 1:
                    events.append((float(enter), gate, marker))
        return sorted(events)


def rotation(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])


def clip_polygon(points, normal, boundary):
    """Clip the actual card mid-plane, not its inflated world AABB."""
    result = []
    for start, end in zip(points, np.roll(points, -1, axis=0)):
        a, b = np.dot(start, normal)-boundary, np.dot(end, normal)-boundary
        if a >= 0:
            result.append(start)
        if (a >= 0) != (b >= 0):
            result.append(start + a/(a-b)*(end-start))
    return np.asarray(result).reshape(-1, 3)


class SlotGeometry:
    def __init__(self, bounds, capture_half_length, half_size, orientation,
                 opening=(.0453, .04475, .0479, .03115), contact_slop=.00015):
        self.bounds = np.asarray(bounds, dtype=float).reshape(2, 3)
        self.capture_half_length = float(capture_half_length)
        self.half_size = np.asarray(half_size, dtype=float)
        self.opening = np.asarray(opening, dtype=float)
        self.contact_slop = float(contact_slop)
        if (self.half_size.shape != (3,) or self.opening.shape != (4,)
                or not np.isfinite(np.r_[self.bounds.ravel(), self.half_size, self.opening,
                                        self.capture_half_length, self.contact_slop]).all()
                or np.any(self.bounds[1] <= self.bounds[0]) or np.any(self.half_size <= 0)
                or not 0 < self.capture_half_length < self.bounds[1, 1] or self.contact_slop < 0):
            raise ValueError('Invalid slot or card dimensions')
        base = rotation(orientation)
        self.orientations = [base * Rotation.from_euler('xyz', angles, degrees=True)
                             for angles in ((0, 0, 0), (180, 0, 0), (0, 180, 0), (0, 0, 180))]

    def sample(self, card_pose, pos_pose, orientation_index=None):
        card_pose, pos_pose = checked_pose(card_pose), checked_pose(pos_pose)
        pos_rotation, card_rotation = rotation(pos_pose[3:]), rotation(card_pose[3:])
        relative = pos_rotation.inv() * card_rotation
        centre = pos_rotation.inv().apply(np.asarray(card_pose[:3])-pos_pose[:3])
        angles = [np.rad2deg((r.inv()*relative).magnitude()) for r in self.orientations]
        index = int(np.argmin(angles)) if orientation_index is None else orientation_index
        hx, hy, hz = self.half_size
        rectangle = relative.apply([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]]) + centre
        extent = np.abs(relative.as_matrix()) @ self.half_size
        low, high = centre-extent, centre+extent
        lo, hi = self.bounds
        inner, mouth_inner, mouth_outer, mouth_top = self.opening
        straight, end = self.capture_half_length, hi[1]
        normal = relative.as_matrix()[:, 2]
        patches = []
        lowest_inside = hi[2]
        # Split at the magnetic head and include the two tapered entrances.
        # Each region is bounded by x >= a+b*y, x <= c+d*y, z <= e+f*y.
        regions = [(-straight, -.00275, inner, 0., hi[0], 0., hi[2], 0.),
                   (-.00275, .00275, lo[0], 0., hi[0], 0., hi[2], 0.),
                   (.00275, straight, inner, 0., hi[0], 0., hi[2], 0.)]
        for sign in (-1, 1):
            di = (mouth_inner-inner)/(end-straight)
            do = (mouth_outer-hi[0])/(end-straight)
            dz = (mouth_top-hi[2])/(end-straight)
            regions.append(((-end if sign < 0 else straight), (-straight if sign < 0 else end),
                            inner-di*straight, sign*di, hi[0]-do*straight, sign*do,
                            hi[2]-dz*straight, sign*dz))
        for ymin, ymax, a, b, c, d, e, f in regions:
            polygon = rectangle
            # Side planes are eroded by the card's thickness and expanded only
            # by a bounded contact tolerance; an exterior-wall touch is not entry.
            side_lo, side_hi = np.array([1., -b, 0.]), np.array([-1., d, 0.])
            planes = [([0., 1., 0.], ymin), ([0., -1., 0.], -ymax),
                      ([0., 0., 1.], lo[2]), ([0., f, -1.], -e),
                      (side_lo, a+hz*abs(np.dot(side_lo, normal))-self.contact_slop),
                      (side_hi, -c+hz*abs(np.dot(side_hi, normal))-self.contact_slop)]
            for plane, boundary in planes:
                polygon = clip_polygon(polygon, plane, boundary)
            if len(polygon) >= 3:
                edges = polygon-polygon[0]
                area = .5*np.linalg.norm(np.cross(edges, np.roll(edges, -1, axis=0)).sum(axis=0))
                if area >= 2.5e-7:  # Reject a point/line grazing the opening.
                    lowest_inside = min(lowest_inside, polygon[:, 2].min())
                    patches.append((float(np.ptp(polygon[:, 1])), float(np.max(e+f*polygon[:, 1]-polygon[:, 2]))))
        # Small floor corrections are possible through free Z motion and the
        # original floor collision; never capture a card substantially below it.
        target_bottom = centre[2] - hy
        # Both the part inside the slot and the edge after the joint aligns the
        # card must reach the floor. A low corner outside the slot cannot seat it.
        lock_floor_error = max(lowest_inside-lo[2], abs(target_bottom-lo[2]))
        return dict(lateral_error=float(centre[0]-(lo[0]+hi[0])/2),
                    depth=max((p[1] for p in patches), default=0.),
                    overlap=max((p[0] for p in patches), default=0.),
                    patches=patches, angle=float(angles[index]), orientation_index=index,
                    fits=bool(patches), floor_lift=max(0., float(lo[2]-target_bottom)),
                    lock_floor_error=float(lock_floor_error),
                    past_end=bool(low[1] > hi[1]+.0002 or high[1] < lo[1]-.0002),
                    outside=bool(low[1] > hi[1]+.0002 or high[1] < lo[1]-.0002
                                 or low[2] > hi[2]+.0018 or high[2] < lo[2]-.002))
