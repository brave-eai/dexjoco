"""Tint visible pixels of a task mesh in its navigable detail viewport."""
from contextlib import ExitStack


class PreviewHighlight:
    def __init__(self, viewport, mesh_path):
        import omni.replicator.core as rep
        import omni.ui as ui

        self.mesh_path = mesh_path
        self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        self.instances = rep.AnnotatorRegistry.get_annotator('instance_id_segmentation_fast')
        self.product = None
        self.attachments = ExitStack()
        self.provider = ui.ByteImageProvider()
        self.image = ui.ImageWithProvider(self.provider, visible=False)
        self.subscription = None
        try:
            self.subscription = viewport.subscribe_to_frame_change(self._update)
        except BaseException:
            self.close()
            raise

    def _update(self, viewport):
        product = viewport.render_product_path
        if product != self.product:
            self.image.visible = False
            self.attachments.close()
            self.product = None
            with ExitStack() as pending:
                if product:
                    for annotator in (self.rgb, self.instances):
                        annotator.attach([product])
                        pending.callback(annotator.detach, [product])
                self.attachments = pending.pop_all()
                self.product = product
            return
        if not product:
            return
        # Present color and IDs from the same render product together, including
        # during camera motion. Never paint a previous mask onto a live texture.
        rgba = self.rgb.get_data()
        segmentation = self.instances.get_data()
        if not rgba.size or not isinstance(segmentation, dict) or segmentation['data'].shape != rgba.shape[:2]:
            self.image.visible = False
            return
        labels = segmentation['info']['idToLabels']
        rim_id = next((int(i) for i, path in labels.items() if path == self.mesh_path), None)
        if rim_id is None:
            self.image.visible = False
            return
        frame = rgba.copy()
        frame[segmentation['data'] == rim_id, :3] = (255, 145, 42)
        self.provider.set_data_array(frame, [frame.shape[1], frame.shape[0]])
        self.image.visible = True

    def close(self):
        if self.subscription is not None:
            self.subscription.destroy()
            self.subscription = None
        self.attachments.close()
        self.product = None
        self.image.destroy()
