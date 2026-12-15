"""Operator-only aim guide composited against the collection viewport's depth."""
import numpy as np

from .geometry import rotation_wxyz
from .guide_image import guide_image


class WateringGuide:
    def __init__(self, task):
        self.task = task
        self.frame = None
        self.product = None

    def _bind(self, window, product):
        import omni.replicator.core as rep
        import omni.ui as ui

        self.close()
        self.product = product
        self.depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
        self.camera = rep.AnnotatorRegistry.get_annotator('CameraParams')
        for annotator in (self.depth, self.camera):
            annotator.attach([product])
        self.frame = window.get_frame('Water plant aim guide')
        self.provider = ui.ByteImageProvider()
        with self.frame:
            self.image = ui.ImageWithProvider(self.provider,
                fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)

    def update(self):
        from omni.kit.viewport.utility import get_active_viewport_window

        task = self.task
        if task.runtime.world.is_stopped():
            if self.frame is not None:
                self.frame.visible = False
            return 'Press Play to show the aim guide'
        plant = task._pose(task.target_path)
        segment, aligned = task._aim(task._pose(), plant)
        window = get_active_viewport_window()
        product = window.viewport_api.render_product_path if window else None
        if product != self.product:
            if product:
                self._bind(window, product)
            else:
                self.close()
        if self.frame is not None:
            depth, camera = self.depth.get_data(), self.camera.get_data()
            ready = (depth.ndim == 2 and depth.size > 0 and
                     tuple(camera.get('renderProductResolution', ())) == depth.shape[::-1])
            self.frame.visible = bool(ready)
            if ready:
                c = task._target.cylinder
                ends = np.array([[*c.center_xy, c.bottom], [*c.center_xy, c.top]])
                ends = ends @ rotation_wxyz(plant[3:]).T + plant[:3]
                pixels = guide_image(depth, camera, ends, c.radius, segment, aligned)
                self.provider.set_data_array(pixels, list(depth.shape[::-1]))
        return task.state.aim_status(aligned)

    def close(self):
        if self.product is not None:
            for annotator in (self.depth, self.camera):
                annotator.detach([self.product])
            self.product = None
        if self.frame is not None:
            self.frame.clear()
            self.frame = self.image = self.provider = None
