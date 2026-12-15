"""Dataset startup, camera capture and rendering; Isaac imports are lazy."""
import inspect
from pathlib import Path
import logging
import tomllib

import numpy as np

from dexjoco2.control.actions import matrix_pose
from dexjoco2.simulation.camera_config import configure_camera_outputs
from dexjoco2.simulation.camera_calibration import capture_configuration, apply_configuration


def dataset_app_options(args):
    """Use one Kit experience for dataset collection, export and verification."""
    options = dict(vars(args), enable_cameras=True, renderer='RayTracedLighting')
    # Kit establishes the render-completion callback order during startup.
    # Setting it later in CameraRig leaves annotators one frame behind.
    options['kit_args'] = (options.get('kit_args', '')
                           + ' --/app/updateOrder/checkForHydraRenderComplete=1000'
                           + ' --/app/hydraEngine/waitIdle=true'
                           # Keep CPU physics on the calling thread in both
                           # collection and replay, independent of Kit defaults
                           # and saved GUI preferences. Isaac Sim 5.1 drill
                           # replay exhibited run-to-run contact divergence
                           # with parallel CPU workers.
                           + ' --/persistent/physics/numThreads=0')
    if options.get('headless') and not options.get('experience'):
        options['experience'] = 'isaaclab.python.kit'
    return options


class CameraRig:
    """Render and record the three cameras initialized by SceneRuntime."""
    def __init__(self, task, session, width, height, save_depth=False, *, render_products=True,
                 paths=None, camera_configuration=None, camera_config_source='current'):
        import omni.replicator.core as rep
        import carb.settings
        from pxr import Usd, UsdGeom
        self.runtime = task.runtime
        self.paths = dict(self.runtime.camera_paths if paths is None else paths)
        if set(self.paths) != {'ego', 'wrist_right', 'wrist_left'}:
            raise ValueError('Initialize task cameras through SceneRuntime before creating CameraRig')
        if paths is None and self.paths['ego'] != task.collection_camera_path():
            raise ValueError('Task ego camera does not match the shared camera configuration')
        self.resolution = (width, height)
        self.save_depth = save_depth
        self.camera_config_source = camera_config_source
        self.resize_metadata = None
        self._settings = carb.settings.get_settings()
        synchronized_render = {'/omni/replicator/asyncRendering': False,
                               '/app/renderer/waitIdle': True, '/app/hydraEngine/waitIdle': True,
                               '/omni/replicator/captureOnPlay': False,
                               # Manual World.render() bypasses Replicator's capture
                               # settings. GUI gizmos and collision overlays also enter RGB.
                               '/app/viewport/grid/enabled': False,
                               '/app/viewport/outline/enabled': False,
                               '/app/viewport/show/lights': False,
                               '/app/viewport/show/camera': False,
                               '/persistent/physics/visualizationDisplayColliders': 0,
                               '/persistent/physics/visualizationDisplayColliderNormals': False}
        if not render_products:
            synchronized_render = {}
        self._render_settings = {path: self._settings.get(path) for path in synchronized_render}
        for path, value in synchronized_render.items():
            self._settings.set(path, value)
        # World owns physics and rendering; automatic Replicator orchestration
        # must not change timelines or reset annotators when Play is pressed.
        rep.orchestrator.set_capture_on_play(False)
        self.products, self.rgb, self.depth = {}, {}, {}
        if camera_configuration is None:
            configure_camera_outputs(self.runtime.stage, self.paths, width, height, self.runtime.camera_task_spec)
        else:
            if camera_configuration['resolution'] != [width, height]:
                raise ValueError('Camera calibration resolution differs from render product')
            apply_configuration(self.runtime.stage, self.paths, camera_configuration)
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            for name, path in self.paths.items():
                if not self.runtime.stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
                    raise ValueError(f'Collection camera missing: {path}')
                if not render_products:
                    continue
                product = rep.create.render_product(path, (width, height))
                self.products[name] = product
                self.rgb[name] = rep.AnnotatorRegistry.get_annotator('rgb')
                self.rgb[name].attach([product])
                if save_depth:
                    self.depth[name] = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
                    self.depth[name].attach([product])
        if not render_products:
            self.set_enabled(False)
            return
        self.set_enabled(True)
        # Warm renderer without advancing physics or starting an episode.
        for _ in range(8):
            self.runtime.prepare_render()
            self.runtime.world.render()
        self.capture()  # Refuse to collect if a camera is unavailable.
        self.set_enabled(False)

    def set_enabled(self, enabled):
        if getattr(self, '_enabled', None) == enabled:
            return
        self._enabled = enabled
        for product in self.products.values():
            product.hydra_texture.set_updates_enabled(enabled)

    def capture(self):
        images, depths = {}, {}
        self.capture_render_count = 0
        # Headless rendering experiences can invalidate render vars on Play
        # or when a Hydra texture is re-enabled. Prime at this SAME physical
        # state; never step physics or reuse a frame from an earlier state.
        for attempt in range(4):
            values = {name: np.asarray(a.get_data()) for name, a in self.rgb.items()}
            if all(v.shape == (self.resolution[1], self.resolution[0], 4) and v.dtype == np.uint8
                   for v in values.values()):
                break
            if attempt < 3:
                self.set_enabled(True)
                self.runtime.prepare_render()
                self.runtime.world.render()
                self.capture_render_count += 1
        for name, value in values.items():
            if value.shape != (self.resolution[1], self.resolution[0], 4) or value.dtype != np.uint8:
                raise RuntimeError(f'{name}: RGB frame unavailable: {value.shape}, {value.dtype}')
            images[name] = np.ascontiguousarray(value[..., :3])
        for name, annotator in self.depth.items():
            value = np.asarray(annotator.get_data(), dtype=np.float32)
            if value.size != self.resolution[0] * self.resolution[1]:
                raise RuntimeError(f'{name}: depth frame unavailable')
            depths[name] = value.reshape(self.resolution[1], self.resolution[0]).copy()
        return images, depths

    def poses(self):
        from pxr import UsdGeom, Usd
        return np.stack([matrix_pose(np.asarray(UsdGeom.Xformable(
            self.runtime.stage.GetPrimAtPath(self.paths[name])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T)
                         for name in ('ego', 'wrist_right', 'wrist_left')]).astype(np.float64)

    def metadata(self):
        configuration = capture_configuration(self.runtime.stage, self.paths, self.resolution)
        return dict(camera_paths=dict(self.paths),
                    camera_config_source=self.camera_config_source, camera_resize=self.resize_metadata,
                    camera_configuration=configuration,
                    camera_pose_convention='usd_camera_x_right_y_up_minus_z_forward')

    def close(self):
        # Annotators share graph dependencies. Detach all streams before any
        # render product destruction invalidates those shared node objects.
        for name, product in self.products.items():
            self.rgb[name].detach([product.path])
            if name in self.depth:
                self.depth[name].detach([product.path])
        for product in self.products.values():
            product.destroy()
        for path, value in self._render_settings.items():
            if value is None:
                self._settings.destroy_item(path)
            else:
                self._settings.set(path, value)



class RenderingPreset:
    """Apply installed Isaac Lab rendering presets and restore on exit."""
    def __init__(self, mode):
        import carb.settings
        from isaaclab.app import AppLauncher
        from omni.kit.viewport.utility import get_active_viewport
        self.settings = carb.settings.get_settings()
        self.original = {}
        self.viewport = get_active_viewport()
        self.original_scale = self.viewport.resolution_scale if self.viewport else None
        # AppLauncher lives under source/isaaclab/isaaclab/app in both distributions.
        lab = Path(inspect.getfile(AppLauncher)).resolve().parents[4]
        preset = lab / 'apps/rendering_modes' / f'{mode}.kit'
        with preset.open('rb') as stream:
            values = tomllib.load(stream)

        def apply(values, prefix=''):
            for key, value in values.items():
                path = prefix + '/' + key
                if isinstance(value, dict):
                    apply(value, path)
                else:
                    self.original[path] = self.settings.get(path)
                    self.settings.set(path, value)

        apply(values)
        if self.viewport:
            self.viewport.resolution_scale = 0.75 if mode == 'performance' else 1.0
        message = f'MANUS_RENDER mode={mode} viewport_scale={self.viewport.resolution_scale if self.viewport else "none"}'
        print(message, flush=True)
        logging.getLogger('dexjoco2.manus_teleop').info(message)

    def close(self):
        if self.viewport and self.original_scale is not None:
            self.viewport.resolution_scale = self.original_scale
        for path, value in self.original.items():
            if value is None:
                self.settings.destroy_item(path)
            else:
                self.settings.set(path, value)


