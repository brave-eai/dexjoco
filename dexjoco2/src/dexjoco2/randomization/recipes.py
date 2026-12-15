"""Extend task-owned mechanism recipes with their complete scene placement."""
from contextlib import contextmanager
from functools import wraps
import numpy as np

from dexjoco2.data.metadata import metadata_snapshot
from .geometry import rigid_matrix


def _validate_task_values(task):
    """Check recorded numbers independently of the current task's settings."""
    if not isinstance(task, dict):
        raise ValueError('Missing task mechanism reset recipe')
    # This also checks finite numbers in nested mechanism state, e.g. the latch.
    values = metadata_snapshot(task, 'reset.task')

    def vector(value, path, size=None):
        if (not isinstance(value, list) or (size is not None and len(value) != size)
                or any(type(x) not in (int, float) for x in value)):
            expected = 'a numeric vector' if size is None else f'{size} numeric values'
            raise ValueError(f'{path}: expected {expected}')
        if size == 7 and not np.isclose(np.linalg.norm(value[3:]), 1., atol=1e-6, rtol=0):
            raise ValueError(f'{path}: invalid reset pose quaternion')

    for field, value in values.items():
        path = f'reset.task.{field}'
        if field in ('usb_pose', 'laptop_pose'):
            vector(value, path, 7)
        elif field in ('initial_joint_positions', 'initial_tongs_joint_positions'):
            vector(value, path)
        elif field == 'door_angle_degrees' and type(value) not in (int, float):
            raise ValueError(f'{path}: expected a numeric angle')
        elif field in ('initial_poses', 'fixed_initial_poses', 'object_poses', 'object_velocities'):
            if not isinstance(value, dict):
                raise ValueError(f'{path}: expected a mapping by object path')
            for name, item in value.items():
                vector(item, f'{path}.{name}', 6 if field == 'object_velocities' else 7)


def _validate_wrapper(recipe):
    if (not isinstance(recipe, dict) or set(recipe) != {'type', 'layout', 'task'}
            or recipe['type'] != 'scene_layout'):
        raise ValueError('Expected the current scene-layout reset recipe')
    _validate_task_values(recipe['task'])


def validate_reset_recipe(recipe):
    """Validate recorded transforms before starting Kit, without sampling a layout."""
    if not isinstance(recipe, dict):
        raise ValueError('Incomplete reset recipe')
    if (recipe.get('type') != 'scene_layout' and not isinstance(recipe.get('layout'), dict)
            and not isinstance(recipe.get('task'), dict)):
        _validate_task_values(recipe)
        return
    _validate_wrapper(recipe)
    layout = recipe.get('layout')
    if (not isinstance(layout, dict) or not isinstance(layout.get('root_transforms'), dict)
            or not layout['root_transforms']):
        raise ValueError('Missing scene layout root transforms')
    for matrix in layout['root_transforms'].values():
        rigid_matrix(matrix)


def layout_for(task):
    runtime = getattr(task, 'runtime', None)
    # Explicit lookup avoids treating test doubles' auto-created attributes as
    # a real scene layout; isolated task scenes can run without a layout manager.
    return vars(runtime).get('layout') if runtime is not None else None


@contextmanager
def restore_layout(layout, recipe):
    old = layout.pending
    layout.pending = layout.validate(recipe)
    try:
        yield
    finally:
        layout.pending = old


@contextmanager
def preserve_layout(runtime):
    """Internal physics rebuilds (e.g. sensor setup) must not draw a new layout."""
    layout = vars(runtime).get('layout')
    if layout is None:
        yield
    else:
        with restore_layout(layout, layout.capture()):
            yield


def with_layout_recipe(capture):
    @wraps(capture)
    def wrapped(self):
        recipe = capture(self)
        layout = layout_for(self)
        if layout is None:
            return recipe
        return dict(type='scene_layout', layout=layout.capture(), task=recipe)
    return wrapped


def _equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            return False
        return all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)):
        return isinstance(b, (float, int)) and np.isfinite(b) and np.isclose(a, b, rtol=0, atol=1e-6)
    return a == b


def restore_layout_recipe(restore):
    @wraps(restore)
    def wrapped(self, recipe):
        layout = layout_for(self)
        if layout is not None:
            _validate_wrapper(recipe)
            with restore_layout(layout, recipe['layout']):
                result = self.reset()
            actual = self.capture_reset_recipe()['task']
            from dexjoco2.data.differences import report_difference
            for field in sorted(recipe['task'].keys() | actual.keys()):
                before, after = recipe['task'].get(field), actual.get(field)
                if field not in recipe['task'] or field not in actual or not _equal(before, after):
                    report_difference('reset.task.' + field, before, after,
                                      source_present=field in recipe['task'], replay_present=field in actual)
            return result
        return restore(self, recipe)
    return wrapped


def configure_layout(task, enabled, seed):
    """Return True when the common pre-physics layout owns randomization."""
    layout = layout_for(task)
    if layout is None:
        return False
    layout.configure(enabled, seed)
    # Keep standalone task configuration aligned with the scene layout switch.
    if hasattr(task.config, 'randomize_objects'):
        from dataclasses import replace
        task.config = replace(task.config, randomize_objects=enabled, seed=seed)
    task.reset()
    return True


def configure_scene_randomization(task, *, objects=True, workspace_height=True, relative_layout=True,
                                  layout_id=None, physics=True, seed=0):
    """Configure independent samplers, then rebuild physics exactly once."""
    layout = layout_for(task)
    if layout is not None:
        layout.configure_relative_layout(relative_layout, seed, layout_id=layout_id)
        if layout.physics is not None:
            layout.physics.configure(physics, seed)
        elif physics:
            raise ValueError("Physics randomization requires a task physics policy")
        layout.work_surface.configure(workspace_height, seed)
    elif physics:
        raise ValueError("Physics randomization requires a complete task scene")
    elif workspace_height:
        raise ValueError('Workspace height randomization requires a complete task scene')
    elif relative_layout or layout_id is not None:
        raise ValueError('Relative layout randomization requires a complete task scene')
    task.set_object_randomization(objects, seed)
