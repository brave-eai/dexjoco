"""Render short-lived droplet packets without adding simulated rigid bodies."""
import numpy as np

from .config import MIST_PACKET_COUNT
from .geometry import rotation_wxyz


class MistSpray:
    """Each row stores age (s), world origin (m), unit direction, pattern and travel (rad).

    An all-zero row is unused. Droplet variation comes from the pattern and can
    be reconstructed without replaying previous frames or advancing simulation.
    """
    lifetime = .12
    emission_interval = 1 / 120

    def __init__(self, stage, bottle_path):
        from pxr import Gf, Usd, UsdGeom, UsdShade
        self.stage = stage
        self.layer = stage.GetSessionLayer()
        body = stage.GetPrimAtPath(bottle_path + '/Body')
        cone = UsdGeom.Mesh(stage.GetPrimAtPath(bottle_path + '/Body/Mist'))
        cache = UsdGeom.XformCache()
        local = np.asarray(cache.GetLocalToWorldTransform(cone.GetPrim()) *
                           cache.GetLocalToWorldTransform(body).GetInverse())
        points = np.asarray(cone.GetPointsAttr().Get()) @ local[:3, :3] + local[3, :3]
        with Usd.EditContext(stage, self.layer):
            self.cloud = UsdGeom.PointInstancer.Define(stage, '/WaterPlantMist')
            bead = UsdGeom.Sphere.Define(stage, '/WaterPlantMist/Drop')
            bead.CreateRadiusAttr(1.)
            material = UsdShade.Material.Get(stage, bottle_path + '/Looks/WaterMist')
            UsdShade.MaterialBindingAPI.Apply(bead.GetPrim()).Bind(material)
            self.cloud.CreatePrototypesRel().SetTargets([bead.GetPath()])
            self.cloud.CreatePositionsAttr([])
            self.cloud.CreateProtoIndicesAttr([])
            self.cloud.CreateScalesAttr([])
            self.cloud.CreateExtentAttr([Gf.Vec3f(0), Gf.Vec3f(0)])
        # Fixed patterns let a recorded emitter packet reproduce its exact drops.
        rng = np.random.default_rng(3741)
        shape = (128, 96)
        azimuth = rng.uniform(0., 2 * np.pi, shape)
        spread = np.sqrt(rng.random(shape))
        self._lateral = spread * np.cos(azimuth)
        self._vertical = spread * np.sin(azimuth)
        self._speed = rng.uniform(.68, 1., shape)
        self.radius = rng.uniform(.00024, .00067, shape)
        self.delay = rng.uniform(0., self.emission_interval, shape)
        self.bounds = np.stack([points.min(0), points.max(0)])
        self.reset()

    @property
    def bounds(self):
        return self._bounds

    @bounds.setter
    def bounds(self, value):
        # The asset is a circular cone along bottle-local +Y. Use the same
        # nozzle frame and reach for judging aim, rendering and replay.
        bounds = np.asarray(value, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
            raise ValueError('Invalid spray envelope')
        self._bounds = bounds.copy()
        self.nozzle = bounds.mean(axis=0)
        self.nozzle[1] = bounds[0, 1]
        width, self.length, _ = bounds[1] - bounds[0]
        spread = .5 * width / self.length
        self.lateral = spread * self._lateral
        self.vertical = spread * self._vertical
        self.speed = (self.length / self.lifetime) * self._speed

    def reset(self):
        self.packets = np.zeros((MIST_PACKET_COUNT, 9), dtype=np.float32)
        self.pending_time = 0.
        self.pending_travel = 0.
        self.pattern = 0
        self.visible = None
        self.display(self.packets)

    def update(self, dt, travel, pose):
        live = np.any(self.packets[:, 4:7], axis=1)
        self.packets[live, 0] += dt
        self.packets[self.packets[:, 0] >= self.lifetime] = 0
        if travel:
            self.pending_time += dt
            self.pending_travel += travel
            intervals = int((self.pending_time + 1e-9) / self.emission_interval)
            count = min(intervals, int(self.lifetime / self.emission_interval), MIST_PACKET_COUNT)
            if count:
                self.packets = np.roll(self.packets, count, axis=0)
                new = self.packets[:count]
                rotation = rotation_wxyz(pose[3:])
                new[:, 0] = (np.arange(count) + 1) * self.emission_interval
                new[:, 1:4] = pose[:3] + rotation @ self.nozzle
                new[:, 4:7] = rotation[:, 1]
                new[:, 7] = (self.pattern + np.arange(count)) % len(self.radius)
                new[:, 8] = self.pending_travel / intervals
                self.pattern = (self.pattern + count) % len(self.radius)
                self.pending_time = max(0., self.pending_time - intervals * self.emission_interval)
                self.pending_travel = 0.
        else:
            self.pending_time = self.pending_travel = 0.
        self.display(self.packets)

    def display(self, packets):
        """Publish one snapshot, including drops still airborne after release."""
        from pxr import Usd, Vt
        packets = np.asarray(packets)
        if packets.shape != (MIST_PACKET_COUNT, 9) or not np.isfinite(packets).all():
            raise ValueError('Invalid mist packet snapshot')
        rows = packets[np.any(packets[:, 4:7], axis=1)]
        visible = len(rows) > 0
        if not visible and self.visible is False:
            return
        with Usd.EditContext(self.stage, self.layer):
            if visible != self.visible:
                self.cloud.GetVisibilityAttr().Set('inherited' if visible else 'invisible')
                self.visible = visible
            if not visible:
                return
            age = rows[:, 0, None]
            axis = rows[:, 4:7]
            pattern = rows[:, 7].astype(int)
            if (np.any(age < 0) or np.any(age > self.lifetime) or np.any(rows[:, 7] != pattern)
                    or np.any(rows[:, 8] <= 0) or np.any(pattern < 0) or np.any(pattern >= len(self.radius))
                    or not np.allclose(np.linalg.norm(axis, axis=1), 1, atol=1e-5)):
                raise ValueError('Invalid mist packet age, direction or pattern')
            side = np.cross(axis, [0., 0., 1.])
            vertical = np.linalg.norm(side, axis=1) < .001
            side[vertical] = np.cross(axis[vertical], [1., 0., 0.])
            side /= np.linalg.norm(side, axis=1, keepdims=True)
            up = np.cross(side, axis)
            direction = (axis[:, None] + self.lateral[pattern, :, None] * side[:, None]
                         + self.vertical[pattern, :, None] * up[:, None])
            drop_age = np.maximum(0., age - self.delay[pattern])
            positions = rows[:, None, 1:4] + direction * (drop_age * self.speed[pattern])[:, :, None]
            positions[:, :, 2] -= 0.5 * drop_age ** 2  # mild settling of fine mist
            radius = self.radius[pattern] * np.sqrt(np.maximum(0, 1 - drop_age / self.lifetime))
            # Slower strokes release fewer visible drops per unit time.
            count = np.ceil(np.rad2deg(rows[:, 8]) * 430)
            keep = np.arange(self.radius.shape[1]) < count[:, None]
            positions = positions[keep].astype(np.float32)
            scales = np.repeat(radius[keep, None], 3, axis=1).astype(np.float32)
            self.cloud.GetProtoIndicesAttr().Set(Vt.IntArray(len(positions), 0))
            self.cloud.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(positions))
            self.cloud.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))
            bounds = np.stack([(positions - scales).min(axis=0), (positions + scales).max(axis=0)])
            self.cloud.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
