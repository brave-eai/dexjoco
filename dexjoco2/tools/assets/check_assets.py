"""Check current USD dependencies and scene contracts for every registered task.

Run directly with the Isaac Python environment; this does not launch Kit/PhysX.
"""
import argparse
from pathlib import Path

from dexjoco2.paths import resource_root
from dexjoco2.tasks import TASK_MAPPING
from tools.assets.common.usd import activate_usd


def audit_environment_texture_copies(root=None):
    """Environment copies share payloads; core objects remain self-contained."""
    import hashlib
    root = Path(root) if root is not None else resource_root()
    shared = {}
    sizes = set()
    for path in (root / 'assets/environment/shared/textures').glob('*'):
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest not in shared, ('Duplicate shared texture', path, shared.get(digest))
        shared[digest] = path
        sizes.add(path.stat().st_size)
    for path in (root / 'assets/tasks').glob('*/environment/**/*'):
        if (not path.is_file() or path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.exr', '.tif', '.tiff')
                or path.stat().st_size not in sizes):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest not in shared, ('Duplicate environment texture', path, shared.get(digest))
    return len(shared)


def audit(task):
    from pxr import Ar, Sdf, Usd, UsdGeom, UsdPhysics

    root = resource_root()
    scene = root / 'src/dexjoco2/tasks' / task / 'scene.usda'
    assets = root / 'assets/tasks' / task
    paths = [scene, *sorted(p for p in assets.rglob('*')
                           if p.suffix in ('.usd', '.usda', '.usdc'))]
    from dexjoco2.simulation.assets import environment_dependencies
    shared_files = {p.resolve() for p in environment_dependencies(task)}
    used_shared = set()
    for path in paths:
        layer = Sdf.Layer.FindOrOpen(str(path))
        assert layer, ('Invalid USD', path)
        dependencies = set(layer.GetCompositionAssetDependencies())

        def collect(spec_path):
            spec = layer.GetObjectAtPath(spec_path)
            if isinstance(spec, Sdf.AttributeSpec) and spec.default is not None:
                if spec.typeName == Sdf.ValueTypeNames.Asset:
                    dependencies.add(spec.default.path)
                elif spec.typeName == Sdf.ValueTypeNames.AssetArray:
                    dependencies.update(value.path for value in spec.default)

        layer.Traverse('/', collect)
        for name in dependencies:
            if not name:
                continue
            assert not Path(name).is_absolute() and '://' not in name, (path, name)
            anchored = Sdf.ComputeAssetPathRelativeToLayer(layer, name)
            resolved = str(Ar.GetResolver().Resolve(anchored)) or str(Ar.GetResolver().Resolve(name))
            assert resolved, ('Missing dependency', path, name)
            # Renderer MDL modules are installed resources; scene assets must be local.
            if not Path(resolved).is_relative_to(root):
                assert name.endswith('.mdl'), ('External asset', path, resolved)
            elif path.is_relative_to(assets / 'core'):
                owner = assets / 'core' / path.relative_to(assets / 'core').parts[0]
                assert Path(resolved).is_relative_to(owner), ('Shared core dependency', path, name)
            if Path(resolved).is_relative_to(root / 'assets/environment/shared'):
                used_shared.add(Path(resolved).resolve())
                assert Path(resolved).resolve() in shared_files, ('Untracked shared dependency', path, name)

    # Texture/source metadata is a declared dependency too, not a USD reference.
    import hashlib
    import json
    for path in shared_files:
        if path.parent.name == 'materials' and path.suffix == '.json':
            material = json.loads(path.read_text())
            for relative in [*material['maps'].values(), *([material['source']] if material['source'] else [])]:
                dependency = (root / 'assets/environment/shared' / relative).resolve()
                assert dependency in shared_files, ('Incomplete material dependencies', path, relative)
        elif path.parent.name in ('textures', 'sources'):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem, ('Shared content hash mismatch', path)
    declared_textures = {p for p in shared_files if p.parent.name == 'textures'}
    assert used_shared == declared_textures, ('Unused or missing texture dependencies', used_shared ^ declared_textures)

    stage = Usd.Stage.Open(str(scene))
    assert stage and stage.GetDefaultPrim()
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert UsdGeom.GetStageUpAxis(stage) == 'Z'
    for path in ('/World/Robot', '/World/Environment', '/World/Objects',
                 '/World/Cameras/ego', '/World/PhysicsScene'):
        assert stage.GetPrimAtPath(path), (task, 'Missing scene root', path)
    assert stage.GetPrimAtPath('/World/Cameras/ego').IsA(UsdGeom.Camera)
    assert stage.GetPrimAtPath('/World/PhysicsScene').IsA(UsdPhysics.Scene)
    has_display = any(prim.GetRelationship('dexjoco2:displayMaterial').GetTargets()
                      for prim in stage.Traverse() if prim.IsA(UsdGeom.Camera))
    assert TASK_MAPPING[task].has_camera_display == has_display, (task, 'Camera display startup flag mismatch')
    bodies = 0
    for prim in stage.Traverse():
        # Editor render products point at cameras created only by Kit. Shared
        # robot assemblies are checked by audit_current_robots below.
        if not prim.GetPath().HasPrefix('/World') or prim.GetPath().HasPrefix('/World/Robot'):
            continue
        assert not prim.GetPrimIndex().localErrors, (task, prim.GetPath(), prim.GetPrimIndex().localErrors)
        bodies += prim.HasAPI(UsdPhysics.RigidBodyAPI)
        for relation in prim.GetRelationships():
            for target in relation.GetTargets():
                assert stage.GetObjectAtPath(target), (task, relation.GetPath(), target)
    assert bodies, (task, 'No rigid bodies')
    if task == 'power_screwdriving':
        audit_screw_interface(stage)
    if task == 'pipette_transfer':
        audit_pipette_surfaces(stage)
    print(f'ASSETS_PASS {task}: {len(paths)} layers, {bodies} rigid bodies', flush=True)


def audit_pipette_surfaces(stage):
    """Compare composed mesh vertices with the task's fixed liquid planes.

    Reading xformOp values alone misses transforms on an untyped USD prim.
    The small rim meniscus is deliberately excluded from the central plane.
    """
    import numpy as np
    from pxr import Sdf, UsdGeom
    from dexjoco2.tasks.pipette_transfer.config import PipetteTransferConfig
    config = PipetteTransferConfig()
    cache = UsdGeom.XformCache()
    for path, height, radius in (
        (config.beaker_path, config.beaker_surface_z, config.beaker_inner_radius),
        (config.beaker_b_path, config.beaker_b_surface_z, config.beaker_b_inner_radius),
    ):
        cup = stage.GetPrimAtPath(path)
        # The free beaker articulations receive single-precision PhysX orientations.
        # An implicit orient op created by the robot view defaults to double.
        orient = cup.GetAttribute('xformOp:orient')
        assert orient and orient.GetTypeName() == Sdf.ValueTypeNames.Quatf, (path, 'Expected quatf orientation')
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path + '/Liquid/Volume'))
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        relative = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim())
                              * cache.GetLocalToWorldTransform(cup).GetInverse())
        local = np.c_[points, np.ones(len(points))] @ relative
        central = local[np.linalg.norm(local[:, :2], axis=1) < .8 * radius]
        assert len(central), (path, 'No central liquid surface vertices')
        np.testing.assert_allclose(central[:, 2].max(), height, rtol=0, atol=1e-8)
        np.testing.assert_allclose(local[:, 2].min(), config.beaker_bottom_z, rtol=0, atol=1e-8)
        depth = height-config.beaker_bottom_z
        np.testing.assert_allclose(cup.GetAttribute('liquid_depth_m').Get(), depth, rtol=1e-6)
        np.testing.assert_allclose(cup.GetAttribute('contained_water_mass_kg').Get(),
                                   np.pi*radius**2*depth*1000., rtol=1e-6)
    body = stage.GetPrimAtPath(config.pipettor_path + '/Body')
    tip = UsdGeom.Mesh(stage.GetPrimAtPath(config.pipettor_path + '/Body/Visuals/DisposableTip'))
    points = np.asarray(tip.GetPointsAttr().Get(), dtype=float)
    relative = np.asarray(cache.GetLocalToWorldTransform(tip.GetPrim())
                          * cache.GetLocalToWorldTransform(body).GetInverse())
    local = np.c_[points, np.ones(len(points))] @ relative
    np.testing.assert_allclose([local[:, 2].min(), local[:, 2].max()],
                               [0., config.tip_length_m], rtol=0, atol=1e-8)


def audit_screw_interface(stage):
    """The authored screw must agree with the task's kinematic feed and socket."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from dexjoco2.tasks.power_screwdriving.config import BOARD, DRILL
    from dexjoco2.tasks.power_screwdriving.mechanism import socket_geometry_from_stage

    board = stage.GetPrimAtPath(BOARD)
    assert not any(p.IsA(UsdPhysics.Joint) for p in Usd.PrimRange(board))
    start, floor, travel, pitch = [board.GetAttribute(name).Get() for name in (
        'initial_tip_height_m', 'hole_bottom_height_m',
        'max_additional_insertion_m', 'thread_pitch_m_per_rev')]
    assert np.isfinite([start, floor, travel, pitch]).all() and travel > 0 and pitch > 0
    np.testing.assert_allclose(start - travel, floor, rtol=0, atol=1e-8)
    prim = stage.GetPrimAtPath(BOARD + '/Screw')
    assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
    np.testing.assert_allclose(prim.GetAttribute('xformOp:translate').Get(), [0, 0, start], atol=1e-8, rtol=0)
    head = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(BOARD + '/Screw/HeadCollision')).GetPointsAttr().Get())
    geometry = socket_geometry_from_stage(stage, DRILL)
    np.testing.assert_allclose([geometry.head_bottom, geometry.head_top, geometry.head_across_flats],
                              [head[:, 2].min(), head[:, 2].max(), np.ptp(head[:, 1])], atol=1e-8, rtol=0)
    assert geometry.socket_across_flats > geometry.head_across_flats > 0
    body = stage.GetPrimAtPath(BOARD + '/Board')
    screw = stage.GetPrimAtPath(BOARD + '/Screw')
    assert screw.GetPath() in UsdPhysics.FilteredPairsAPI(body).GetFilteredPairsRel().GetTargets()
    radius = float(board.GetAttribute('hole_diameter_m').Get())/2
    for prim in body.GetChildren():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        radii = np.linalg.norm(points[:, :2], axis=1)
        measured = radii.max() if prim.GetName() == 'HoleFloor' else radii.min()
        np.testing.assert_allclose(measured, radius, atol=1e-8, rtol=0)
    shaft = np.asarray(UsdGeom.Mesh(screw.GetChild('ShaftVisual')).GetPointsAttr().Get())
    thread = np.asarray(UsdGeom.Mesh(screw.GetChild('Thread')).GetPointsAttr().Get())
    assert np.linalg.norm(shaft[:, :2], axis=1).max() < radius < np.linalg.norm(thread[:, :2], axis=1).max()


def audit_current_robots(tasks):
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
    from dexjoco2.robots.panda_sharpa import FINGERS
    root = resource_root()
    references = {}
    for side, name in [('right', 'franka_sharpa_right_with_vention_585'),
                       ('left', 'franka_sharpa_left_with_vention_585')]:
        references[side] = Usd.Stage.Open(str(root/'assets/robots/assemblies'/name/'robot.usda'))
    result = {}
    for task in tasks:
        stage = Usd.Stage.Open(str(root/'src/dexjoco2/tasks'/task/'scene.usda'))
        arms = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)
                and p.GetChild('panda_link0')]
        assert len(arms) == 2, (task, [str(p.GetPath()) for p in arms])
        sides = set(); joints = bodies = 0
        for arm in arms:
            side = 'left' if arm.GetName() == 'FrankaSharpaLeft' else 'right'
            assert side not in sides, (task, side)
            sides.add(side)
            assembly = arm.GetParent()
            expected_stage = references[side]
            expected_root = expected_stage.GetPrimAtPath('/Assembly/'+arm.GetName())
            # Inactive fingertip placeholders can still have composition errors.
            # The rendered contact surfaces live on the elastomer links.
            hand = arm.GetChild('hand')
            for prim in Usd.PrimRange.AllPrims(hand):
                errors = prim.GetPrimIndex().localErrors
                assert not errors, (task, prim.GetPath(), errors)
            for finger in FINGERS:
                pad = hand.GetChild(f'{side}_{finger}_elastomer').GetChild('visuals')
                assert pad and any(p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility() != 'invisible'
                                   for p in Usd.PrimRange(pad, Usd.TraverseInstanceProxies())), (task, side, finger)
            mount = assembly.GetChild('Mount')
            assert mount and mount.GetChild('Pedestal') and mount.GetChild('FrankaPlate'), (task, assembly.GetPath())
            assert not assembly.GetChild('rethink_mount'), (task, assembly.GetPath())
            for name in ('Pedestal', 'FrankaPlate'):
                actual = mount.GetChild(name)
                expected = expected_stage.GetPrimAtPath('/Assembly/Mount/'+name)
                # Same source spec stack guarantees the same CAD and collision asset.
                sources = lambda p: [(spec.layer.realPath, str(spec.path)) for spec in p.GetPrimStack()
                                     if any(part in spec.layer.realPath for part in ('/assets/robots/bases/', '/assets/robots/adapters/'))]
                assert sources(actual) == sources(expected) and sources(actual), (task, name)
                np.testing.assert_allclose(UsdGeom.Xformable(actual).GetLocalTransformation(),
                                           UsdGeom.Xformable(expected).GetLocalTransformation(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(UsdGeom.Xformable(arm).GetLocalTransformation(),
                                       UsdGeom.Xformable(expected_root).GetLocalTransformation(), rtol=0, atol=1e-12)
            for expected in Usd.PrimRange(expected_root):
                path = expected.GetPath().ReplacePrefix(expected_root.GetPath(), arm.GetPath())
                actual = stage.GetPrimAtPath(path)
                assert actual, (task, path)
                if expected.IsA(UsdPhysics.RevoluteJoint):
                    for name in ('dexjoco2:initialPosition', 'dexjoco2:initialVelocity',
                                 'drive:angular:physics:targetPosition', 'drive:angular:physics:targetVelocity'):
                        assert actual.GetAttribute(name).Get() == expected.GetAttribute(name).Get(), (task, path, name)
                    joints += 1
                if expected.HasAPI(UsdPhysics.RigidBodyAPI):
                    np.testing.assert_allclose(UsdGeom.Xformable(actual).GetLocalTransformation(),
                                               UsdGeom.Xformable(expected).GetLocalTransformation(), rtol=0, atol=1e-12)
                    bodies += 1
        assert sides == {'left', 'right'} and joints == 58
        result[task] = dict(arms=len(arms), joints=joints, rigid_bodies=bodies)

    return dict(passed=True, tasks=result)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(TASK_MAPPING), action='append')
    args = parser.parse_args()
    activate_usd()
    tasks = args.task or tuple(TASK_MAPPING)
    print('ENVIRONMENT_TEXTURE_COPIES_PASS', audit_environment_texture_copies(), flush=True)
    for task in tasks:
        audit(task)
    audit_current_robots(tasks)
    print("SHARED_ROBOTS_PASS", len(tasks), flush=True)


if __name__ == '__main__':
    main()
