"""Navigable task detail camera with task-defined reset framing."""


class TaskPreviewCamera:
    PATH = '/OmniverseKit_TeleopDetail'

    def __init__(self, task, resolution):
        from pxr import Sdf, Usd, UsdGeom

        self.task, self.runtime = task, task.runtime
        self.widget = self.scene_view = self.manipulator = self.zoom = None
        self.highlight = None
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            camera = UsdGeom.Camera.Define(self.runtime.stage, self.PATH)
            camera.CreateClippingRangeAttr((.001, 100.))
            camera.CreateFocalLengthAttr(24.)
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateVerticalApertureAttr(20.955 * resolution[1] / resolution[0])
            # Expose the shadowed workpiece in this preview only.
            prim = camera.GetPrim()
            prim.AddAppliedSchema('OmniRtxCameraAutoExposureAPI_1')
            prim.CreateAttribute('omni:rtx:autoExposure:enabled', Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute('omni:rtx:autoExposure:histogramClamping:minLuminance',
                                 Sdf.ValueTypeNames.Float).Set(.001)
        view = self._align_view()
        self.label = view['label']
        self.highlight_mesh = view.get('highlight_mesh')
        if view.get('recenter_on_reset'):
            self.runtime.before_render_callbacks[self.PATH] = self._recenter_after_reset

    def attach_navigation(self, widget):
        from omni.ui import scene as sc
        from omni.kit.manipulator.camera import ViewportCameraManipulator, ZoomGesture

        self.widget = widget
        if self.highlight_mesh:
            from .preview_highlight import PreviewHighlight
            self.highlight = PreviewHighlight(widget.viewport_api, self.highlight_mesh)
        self.scene_view = sc.SceneView(aspect_ratio_policy=sc.AspectRatioPolicy.STRETCH)
        with self.scene_view.scene:
            self.manipulator = ViewportCameraManipulator(widget.viewport_api)
        # The task supplies its orbit target. Avoid Kit's asynchronous mouse
        # picking, which disables a one-shot wheel gesture until its query returns.
        self.manipulator.model.set_ints('object_centric_movement', [0])
        widget.viewport_api.add_scene_view(self.scene_view)
        self.zoom = ZoomGesture(self.manipulator.model, self.manipulator._on_began)
        self.scene_view.set_mouse_wheel_fn(self._mouse_wheel)
        self.scene_view.scroll_only_window_hovered = True

    def _mouse_wheel(self, _x, y, _modifiers):
        # Reuse the preview's manipulator for wheel and drag operations.
        if not y or self.manipulator.model.get_as_ints('interaction_active') == [1]:
            return
        self.zoom.on_began((0., 0.))
        self.zoom.on_changed((0., y / 40.))
        self.zoom.on_ended()

    def _recenter_after_reset(self):
        if self.runtime.reset_generation != self._view_generation:
            self._align_view()

    def _align_view(self):
        from pxr import Gf, Sdf, Usd, UsdGeom

        self.task.sync()
        view = self.task.teleop_camera_view()
        eye, target = Gf.Vec3d(*view['eye']), Gf.Vec3d(*view['target'])
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            camera = UsdGeom.Camera(self.runtime.stage.GetPrimAtPath(self.PATH))
            camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
            # Use the actual task target for orbiting, never an arbitrary distance.
            camera.GetPrim().CreateAttribute('omni:kit:centerOfInterest', Sdf.ValueTypeNames.Vector3d,
                                             custom=True).Set(Gf.Vec3d(0, 0, -(eye - target).GetLength()))
        self._view_generation = self.runtime.reset_generation
        return view

    def close(self):
        from pxr import Usd

        self.runtime.before_render_callbacks.pop(self.PATH, None)
        if self.highlight is not None:
            self.highlight.close()
            self.highlight = None
        if self.scene_view:
            self.scene_view.set_mouse_wheel_fn(None)
        if self.zoom:
            self.zoom._disable_flight()
            self.zoom = None
        if self.manipulator:
            self.manipulator.destroy()
            self.manipulator = None
        if self.scene_view:
            self.widget.viewport_api.remove_scene_view(self.scene_view)
            self.scene_view.destroy()
            self.scene_view = None
        if self.widget:
            # Release the viewport before removing its camera; a live viewport
            # recreates a missing camera when it receives the USD notice.
            self.widget.destroy()
            self.widget = None
        with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
            self.runtime.stage.RemovePrim(self.PATH)
