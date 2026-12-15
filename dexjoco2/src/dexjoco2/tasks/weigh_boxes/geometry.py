"""Task geometry in object-relative coordinates."""
import numpy as np


def checked_pose(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all() or (not np.isclose(np.linalg.norm(a[3:]), 1, rtol=0, atol=1e-05)):
        raise ValueError('Expected finite xyz + normalized wxyz pose')
    return a.copy()

def rotation_wxyz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_in_bin(pose, vertices, bin_pose, outline, floor_and_rim):
    """Test every extreme point against the cavity floor, rim and vertical walls."""
    world = vertices @ rotation_wxyz(checked_pose(pose)[3:]).T + pose[:3]
    local = (world - bin_pose[:3]) @ rotation_wxyz(bin_pose[3:])
    # Allow half a millimetre of native contact penetration at the floor or walls.
    if local[:, 2].min() < floor_and_rim[0] - .0005 or local[:, 2].max() > floor_and_rim[1]:
        return False
    edges = np.roll(outline, -1, axis=0) - outline
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    limits = np.sum(normals * outline, axis=1) + .0005 * np.linalg.norm(normals, axis=1)
    return bool(np.all(local[:, :2] @ normals.T <= limits))
