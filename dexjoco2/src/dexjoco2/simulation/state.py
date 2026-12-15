"""Physics configuration and diagnostic simulation checkpoints."""
import numpy as np


def simulation_checkpoint(runtime, task=None):
    """Small first-frame checkpoint; not a stream of live object states."""
    robots, objects = {}, {}
    for path, robot in runtime.robots.items():
        applied = robot.get_applied_action()
        robots[path] = dict(names=list(robot.dof_names),
                            position=robot.get_joint_positions().tolist(),
                            velocity=robot.get_joint_velocities().tolist(),
                            target=np.asarray(applied.joint_positions).tolist(),
                            velocity_target=np.asarray(applied.joint_velocities).tolist())
    for obj in runtime.objects:
        positions, orientations = obj.get_world_poses()
        velocities = obj.get_velocities()
        for index, path in enumerate(obj.prim_paths):
            objects[path] = dict(pose=np.concatenate((positions[index], orientations[index])).tolist(),
                                 velocity=velocities[index].tolist())
    checkpoint = dict(robots=robots, objects=objects, sim_time=runtime.world.current_time,
                      physics_step=runtime.world.current_time_step_index)
    if task is not None:
        checkpoint['task'] = task.info()
    return checkpoint


def simulation_configuration(runtime):
    """Effective USD and runtime physics settings; exclude targets and body state."""
    import hashlib
    import carb.settings
    from importlib.metadata import version
    settings = {}
    for prim in runtime.stage.Traverse():
        for attribute in prim.GetAttributes():
            name = attribute.GetName()
            if (name.startswith(('physics:', 'physx', 'drive:', 'limit:'))
                    and name not in ('physics:velocity', 'physics:angularVelocity')
                    and not name.endswith((':targetPosition', ':targetVelocity'))):
                value = attribute.Get()
                if name == 'physics:jointEnabled':
                    initial = prim.GetAttribute('dexjoco2:resetJointEnabled').Get()
                    if initial is not None:
                        value = initial
                if value is not None:
                    settings[str(attribute.GetPath())] = str(value)
    import json
    app_settings = carb.settings.get_settings()
    configuration = dict(physics_dt=runtime.world.get_physics_dt(), device=runtime.world.device,
                         isaacsim_version=version('isaacsim'),
                         cpu_physics_threads=app_settings.get_as_int('/persistent/physics/numThreads'),
                         cpu_physics_dispatcher=app_settings.get_as_bool('/physics/physxDispatcher'),
                         settings_sha256=hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest())
    if getattr(runtime, 'rebuild_physics_on_reset', False):
        # Keep the session edit target stable while restoring authored motion.
        configuration['reset_protocol'] = 'usd_motion_physx_rebuild'
    return configuration
