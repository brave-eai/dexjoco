"""Task geometry and pose calculations."""

import numpy as np


def checked_pose(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (7,) or not np.isfinite(value).all()
            or not np.isclose(np.linalg.norm(value[3:]), 1, atol=1e-5, rtol=0)):
        raise ValueError('Expected a finite pose with a normalized wxyz quaternion')
    return value.copy()


def visibility_samples(vertices, count=128):
    """Deterministic surface coverage, including the silhouette in 26 directions.

    Work in normalized object coordinates so the corn's long axis does not
    crowd out its narrow sides. These are visibility samples, not colliders.
    """
    from itertools import product
    vertices = np.asarray(vertices, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or not np.isfinite(vertices).all() or type(count) is not int or count < 32):
        raise ValueError('Expected finite visibility surface vertices and at least 32 samples')
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    if np.any(high - low <= 0):
        raise ValueError('Visibility surface must span three dimensions')
    normalized = (vertices - (low + high) / 2) / (high - low)
    directions = np.array([d for d in product((-1., 0., 1.), repeat=3) if any(d)])
    extremes = np.unique(np.argmax(normalized @ directions.T, axis=0))
    # Bound the setup cost for the detailed corn, retaining its exact extrema.
    indices = np.unique(np.r_[extremes, np.linspace(0, len(vertices)-1, min(8192, len(vertices)), dtype=int)])
    candidates = normalized[indices]
    selected = list(np.searchsorted(indices, extremes))
    distances = np.full(len(indices), np.inf)
    for index in selected:
        distances = np.minimum(distances, np.sum((candidates-candidates[index])**2, axis=1))
    while len(selected) < min(count, len(indices)):
        index = int(np.argmax(distances))
        selected.append(index)
        distances = np.minimum(distances, np.sum((candidates-candidates[index])**2, axis=1))
    return vertices[indices[selected]].copy()
