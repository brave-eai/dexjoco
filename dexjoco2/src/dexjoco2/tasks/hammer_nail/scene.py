"""Validate the task's required nail guide before using depth as progress."""
import math


def read_nail_guide(stage, config):
    from pxr import UsdPhysics
    root = config.nail_path.rsplit('/', 1)[0]
    path, board_path = root + '/NailGuide', root + '/Wood'
    prim, board = stage.GetPrimAtPath(path), stage.GetPrimAtPath(board_path)
    if not prim or not prim.IsA(UsdPhysics.PrismaticJoint):
        raise ValueError(f'Missing nail guide: {path}')
    joint = UsdPhysics.PrismaticJoint(prim)
    if (not joint.GetJointEnabledAttr().Get() or joint.GetCollisionEnabledAttr().Get()
            or joint.GetAxisAttr().Get() != 'Z'
            or list(map(str, joint.GetBody0Rel().GetTargets())) != [board_path]
            or list(map(str, joint.GetBody1Rel().GetTargets())) != [config.nail_path]):
        raise ValueError('Nail guide must connect wood to nail along Z and disable their mutual collision')
    if (not board or not board.HasAPI(UsdPhysics.RigidBodyAPI)
            or not UsdPhysics.RigidBodyAPI(board).GetKinematicEnabledAttr().Get()):
        raise ValueError('Nail guide requires a fixed kinematic wood fixture')
    low, high = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
    if not all(v is not None and math.isfinite(v) for v in (low, high)) or low >= 0 or high != 0:
        raise ValueError('Invalid nail guide travel')
    if config.insertion_depth_threshold > -low:
        raise ValueError('Insertion depth threshold exceeds nail guide travel')
    drive = UsdPhysics.DriveAPI.Get(prim, 'linear')
    if not drive:
        raise ValueError('Nail guide requires a linear resistance drive')
    values = dict(damping=drive.GetDampingAttr().Get(), max_force_n=drive.GetMaxForceAttr().Get(),
                  stiffness=drive.GetStiffnessAttr().Get(), target_position=drive.GetTargetPositionAttr().Get(),
                  target_velocity=drive.GetTargetVelocityAttr().Get())
    if (not all(v is not None and math.isfinite(v) for v in values.values())
            or values['damping'] <= 0 or values['max_force_n'] <= 0
            or any(values[k] != 0 for k in ('stiffness', 'target_position', 'target_velocity'))
            or drive.GetTypeAttr().Get() != 'force'):
        raise ValueError('Nail guide requires a finite capped passive velocity damper')
    return dict(path=path, travel_m=-low, **values)
