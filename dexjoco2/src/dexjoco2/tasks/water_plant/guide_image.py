"""Depth-tested viewport pixels for the watering cylinder and finite nozzle axis."""
import numpy as np


def _cylinder_pixels(depth, projection, ends, radius, near, far):
    """Intersect camera rays with a finite cylinder, in metres of image-plane depth."""
    height, width = depth.shape
    # Restrict work to a conservative projected box. If it crosses the eye,
    # only the render product's clip planes can safely bound the image.
    lower, upper = ends.min(axis=0) - radius, ends.max(axis=0) + radius
    if -lower[2] < near or -upper[2] > far:
        return None
    x0, x1, y0, y1 = 0, width, 0, height
    if -upper[2] > near:
        corners = np.array([[x, y, z, 1.] for x in (lower[0], upper[0])
                            for y in (lower[1], upper[1]) for z in (lower[2], upper[2])])
        clip = corners @ projection
        ndc = clip[:, :2] / clip[:, 3:4]
        pixels = (ndc * [.5, -.5] + .5) * [width, height]
        x0, y0 = np.maximum(0, np.floor(pixels.min(axis=0)).astype(int))
        x1, y1 = np.minimum([width, height], np.ceil(pixels.max(axis=0)).astype(int))
    if x0 >= x1 or y0 >= y1:
        return None

    # Camera rays use axial depth t as their parameter (camera z = -t).
    # Keep the row and column terms separate until an image-sized result is needed.
    u = (np.arange(x0, x1, dtype=np.float32) + .5) * (2 / width) - 1
    v = 1 - (np.arange(y0, y1, dtype=np.float32)[:, None] + .5) * (2 / height)
    p = projection
    ox = (u * p[3, 3] - p[3, 0]) / p[0, 0] - ends[0, 0]
    oy = (v * p[3, 3] - p[3, 1]) / p[1, 1] - ends[0, 1]
    oz = -ends[0, 2]
    dx = (p[2, 0] - u * p[2, 3]) / p[0, 0]
    dy = (p[2, 1] - v * p[2, 3]) / p[1, 1]
    axis = ends[1] - ends[0]
    length = np.linalg.norm(axis)
    axis /= length
    # Resolve along the cylinder and in its circular cross section.
    tangent = np.cross(axis, [1, 0, 0] if abs(axis[0]) < .9 else [0, 1, 0]).astype(np.float32)
    tangent /= np.linalg.norm(tangent)
    def components(basis):
        return (ox*basis[0] + oy*basis[1] + oz*basis[2],
                dx*basis[0] + dy*basis[1] - basis[2])
    along, slope = components(axis)
    rx, vx = components(tangent)
    ry, vy = components(np.cross(axis, tangent))
    a = vx*vx + vy*vy
    b = rx*vx + ry*vy
    c = rx*rx + ry*ry - radius**2
    disc = b*b - a*c
    # Parallel rays inside a slab have an unbounded interval on that axis.
    with np.errstate(divide='ignore', invalid='ignore'):
        root = np.sqrt(np.maximum(disc, 0.))
        side0 = np.where(a > 1e-12, (-b - root) / a, -np.inf)
        side1 = np.where(a > 1e-12, (-b + root) / a, np.inf)
        bottom, top = -along / slope, (length - along) / slope
        cap0 = np.where(abs(slope) > 1e-8, np.minimum(bottom, top), -np.inf)
        cap1 = np.where(abs(slope) > 1e-8, np.maximum(bottom, top), np.inf)
    front, back = np.maximum(side0, cap0), np.minimum(side1, cap1)
    radial_hit = np.where(a > 1e-12, disc >= 0, c <= 0)
    intersects = radial_hit & (front <= back)
    intersects &= (abs(slope) > 1e-8) | ((along >= 0) & (along <= length))
    region = np.s_[y0:y1, x0:x1]
    limit = np.minimum(depth[region], far)
    # Both rings can be seen through the transparent shell. Test each surface
    # separately so that a leaf between the two rings hides only the rear one.
    def surface(t):
        visible = intersects & (t >= near) & (t <= limit)
        t = np.where(visible, t, 0.)
        axial = along + t*slope
        radial_sq = (rx + t*vx)**2 + (ry + t*vy)**2
        rim = (np.minimum(abs(axial), abs(length - axial)) < .0018) & (radial_sq >= max(0., radius - .0018)**2)
        return np.where(visible, t, np.inf), rim
    return region, surface(front), surface(back)


def guide_image(depth, camera, plant_ends, plant_radius, nozzle, aligned):
    """Return an RGBA overlay in the pixel coordinates of this render product."""
    view = np.asarray(camera['cameraViewTransform']).reshape(4, 4)
    proj = np.asarray(camera['cameraProjection'], dtype=np.float32).reshape(4, 4)
    near, far = camera['cameraNearFar']

    def project(ends, radius):
        eye = (ends @ view[:3, :3] + view[3, :3]).astype(np.float32)
        return _cylinder_pixels(depth, proj, eye, radius, near, far)

    out = np.zeros((*depth.shape, 4), dtype=np.uint8)
    ray_depth = np.full(depth.shape, np.inf, dtype=np.float32)
    ray = project(nozzle, .0016)
    if ray is not None:
        region, (front, _), (back, _) = ray
        ray_depth[region] = np.minimum(front, back)
        out[region][np.isfinite(ray_depth[region])] = [75, 230, 118, 255] if aligned else [255, 167, 72, 255]
    shell = project(plant_ends, plant_radius)
    if shell is not None:
        region, (front, front_rim), (back, back_rim) = shell
        in_front = front < ray_depth[region]
        behind = back < ray_depth[region]
        alpha = np.where((front_rim & in_front) | (back_rim & behind), 174, 27)
        visible = in_front | behind
        tile = out[region]
        color = np.array([85, 214, 255], dtype=np.uint8)
        bare = visible & (tile[..., 3] == 0)
        overlap = visible & ~bare
        tile[bare, :3] = color
        tile[bare, 3] = alpha[bare]
        opacity = alpha[overlap, None] / 255.
        tile[overlap, :3] = tile[overlap, :3] * (1. - opacity) + color * opacity
    return out
