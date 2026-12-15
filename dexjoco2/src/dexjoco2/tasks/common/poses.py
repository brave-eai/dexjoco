"""Episode-start frames from authored USD and the recorded scene layout.

Do not infer reset recipes from post-warm-up physics transforms: contact settling
can move bodies before an environment's first observation.
"""
import numpy as np


def initial_poses(runtime, paths):
    from pxr import Gf, Usd, UsdGeom

    source = Usd.Stage.Open(runtime.stage.GetRootLayer())
    cache = UsdGeom.XformCache()
    layout = vars(runtime).get('layout')
    transforms = {}
    if layout is not None and layout.current is not None:
        transforms = layout.work_surface.root_transforms(layout.current['work_surface']['offset_m'])
        transforms.update({p: np.asarray(m) for p, m in layout.current['root_transforms'].items()})
    result = {}
    for path in paths:
        prim = source.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f'Missing initial pose prim: {path}')
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim)).T.copy()
        ancestors = [p for p in transforms if path == p or path.startswith(p + '/')]
        if ancestors:
            root = max(ancestors, key=len)
            matrix = transforms[root] @ np.linalg.inv(layout.moved_base[root]) @ matrix
        rotation = Gf.Matrix4d(matrix.T.tolist()).ExtractRotationQuat().GetNormalized()
        result[path] = np.r_[matrix[:3, 3], rotation.GetReal(), rotation.GetImaginary()]
    return result
