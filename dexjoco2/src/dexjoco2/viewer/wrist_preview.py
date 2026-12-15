"""Live wrist and optional task detail views, independent of dataset capture."""


class WristCameraPreview:
    def __init__(self, runtime, resolution=(320, 240), *, task=None):
        import omni.ui as ui
        from omni.kit.widget.viewport import ViewportWidget

        self.widgets = []
        self.task_camera = None
        self.window = ui.Window('Live Camera Previews', width=660, height=280)
        try:
            if (runtime.camera_task_spec is not None and runtime.camera_task_spec.mode == 'single_right'
                    and callable(getattr(task, 'teleop_camera_view', None))):
                from .task_preview import TaskPreviewCamera
                self.task_camera = TaskPreviewCamera(task, resolution)
            with self.window.frame:
                with ui.HStack(spacing=6):
                    for side in ('right', 'left'):
                        with ui.VStack(spacing=4):
                            detail = self.task_camera if side == 'left' else None
                            ui.Label(f'{detail.label} | free' if detail else f'Wrist {side} | live', height=20)
                            # Bare widgets do not become the main viewport in
                            # Scene Controls. Only the task camera is navigable.
                            with ui.ZStack():
                                # Keep segmentation and color in lockstep in the detail view.
                                options = None
                                if detail and detail.highlight_mesh:
                                    options = dict(is_async=False, is_async_low_latency=False)
                                widget = ViewportWidget(hydra_engine_options=options,
                                                        camera_path=detail.PATH if detail else
                                                        runtime.camera_paths[f'wrist_{side}'], resolution=resolution)
                                self.widgets.append(widget)
                                if detail:
                                    detail.attach_navigation(widget)
            self.window.set_visibility_changed_fn(self._set_visible)
        except BaseException:
            self.close()
            raise

    def _set_visible(self, visible):
        for widget in self.widgets:
            widget.viewport_api.updates_enabled = visible

    def close(self):
        self.window.set_visibility_changed_fn(None)
        if self.task_camera:
            if self.task_camera.widget in self.widgets:
                self.widgets.remove(self.task_camera.widget)
            self.task_camera.close()
            self.task_camera = None
        for widget in self.widgets:
            widget.destroy()
        self.widgets.clear()
        self.window.destroy()
