"""Generic viewer controls. All UI strings use ASCII for Kit font compatibility."""
import numpy as np
import omni.ui as ui
from pxr import Usd, UsdGeom
from omni.kit.viewport.utility import get_active_viewport
from isaacsim.core.utils.viewports import set_camera_view


class ViewerControls:
    def __init__(self, runtime, *, standalone=True):
        self.runtime = runtime
        self.window = None
        self.status = self.play = None
        self.free_camera = '/OmniverseKit_Persp'
        vp = get_active_viewport()
        if vp:
            with Usd.EditContext(runtime.stage, runtime.stage.GetSessionLayer()):
                vp.camera_path = self.free_camera
                ego = UsdGeom.Camera(runtime.stage.GetPrimAtPath('/World/Cameras/ego'))
                if ego:
                    # Copy once into the navigable camera; dragging and Reset
                    # must never move the authored collection camera.
                    camera = ego.GetCamera(Usd.TimeCode.Default())
                    camera.transform = ego.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    free = UsdGeom.Camera.Define(runtime.stage, self.free_camera)
                    free.SetFromCamera(camera, Usd.TimeCode.Default())
                else:
                    settings = runtime.stage.GetRootLayer().customLayerData.get('cameraSettings', {})
                    perspective = settings.get('Perspective', {})
                    if 'position' in perspective and 'target' in perspective:
                        set_camera_view(eye=np.asarray(perspective['position']), target=np.asarray(perspective['target']),
                                        camera_prim_path=self.free_camera, viewport_api=vp)
        managed = getattr(runtime, 'camera_paths', {})
        self.cameras = [self.free_camera] + (list(managed.values()) if managed else [
            str(p.GetPath()) for p in runtime.stage.Traverse()
            if p.IsA(UsdGeom.Camera) and str(p.GetPath()) != self.free_camera])
        if standalone:
            self.window = ui.Window('Scene Controls', width=400, height=165)
            with self.window.frame:
                self.build()

    def build(self, *, playback=True):
        """Embed view controls; collection owns its own start/reset commands."""
        with ui.VStack(spacing=6, height=0):
            self.status = ui.Label('Paused', height=24)
            if playback:
                with ui.HStack(height=30):
                    self.play = ui.Button('Play', clicked_fn=self.runtime.request_toggle)
                    ui.Button('Reset', clicked_fn=self.runtime.request_reset)
            ui.Label('Main viewport camera', height=20)
            self.camera = ui.ComboBox(0, 'Free view', *self.cameras[1:], height=28)
            self.camera.model.add_item_changed_fn(self.select_camera)

    def select_camera(self, model, _item):
        vp = get_active_viewport()
        if vp:
            vp.camera_path = self.cameras[model.get_item_value_model().as_int]

    def update(self):
        playing = self.runtime.world.is_playing()
        if self.status:
            self.status.text = 'Playing' if playing else 'Paused'
        if self.play:
            self.play.text = 'Pause' if playing else 'Play'

    def close(self):
        if self.window:
            self.window.destroy()
