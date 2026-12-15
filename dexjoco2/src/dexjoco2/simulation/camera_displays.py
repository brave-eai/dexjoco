"""In-memory camera screens declared by USD, including paused scene viewing."""
import uuid

import numpy as np


class CameraDisplay:
    def __init__(self, runtime, camera, material, resolution=(768, 512)):
        import omni.replicator.core as rep
        import omni.ui as ui
        from pxr import Sdf, Usd, UsdShade

        image = UsdShade.Shader(runtime.stage.GetPrimAtPath(material.AppendChild('Image')))
        if not image or not image.GetPrim().IsActive() or not image.GetInput('file'):
            raise ValueError(f'Camera display material requires Image.inputs:file: {material}')
        self.texture = image.GetInput('file')
        self.runtime = runtime
        self.resolution = resolution
        self.occlusion = None
        if camera.GetRelationship('dexjoco2:occlusionSurface').GetTargets():
            from .lens_occlusion import LensTableOcclusion
            self.occlusion = LensTableOcclusion(runtime, camera)
        self.light_gain = 1.
        self._black = np.zeros((resolution[1], resolution[0], 4), dtype=np.uint8)
        self._black[:, :, 3] = 255
        self._dimmed = np.empty_like(self._black)
        self.flash = False
        self.frames = 0
        self.closed = False
        self._image = None
        self._name = 'dexjoco2_camera_' + uuid.uuid4().hex
        self.provider = self.product = self.annotator = self.layer = None
        try:
            self.provider = ui.DynamicTextureProvider(self._name)
            self.product = rep.create.render_product(str(camera.GetPath()), resolution)
            self.annotator = rep.AnnotatorRegistry.get_annotator('rgb')
            self.annotator.attach([self.product])
            # Keep the dynamic URI in an owned layer. Writing a relative asset path
            # back to the session layer on close would lose its source-layer anchor.
            self.layer = Sdf.Layer.CreateAnonymous('camera_display.usda')
            runtime.stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
            self.provider.set_data_array(np.zeros((resolution[1], resolution[0], 4), dtype=np.uint8), list(resolution))
            with Usd.EditContext(runtime.stage, self.layer):
                self.texture.Set(Sdf.AssetPath('dynamic://' + self._name))
        except Exception:
            self.close()
            raise

    def update(self, flash=False):
        """Publish the newest rendered frame; never advance simulation or render recursively."""
        if self.closed:
            return
        self.flash = bool(flash)
        image = np.asarray(self.annotator.get_data())
        width, height = self.resolution
        if image.shape == (height, width, 4):
            self._image = np.ascontiguousarray(image, dtype=np.uint8)
            self.frames += 1
        if self._image is not None:
            self.light_gain = self.occlusion.gain() if self.occlusion is not None else 1.
            if self.flash:
                # White is shutter UI feedback, not illumination through the lens.
                pixels = np.full_like(self._image, 255)
            elif self.light_gain == 0:
                pixels = self._black
            elif self.light_gain < 1:
                # Contiguous RGBA multiplication avoids a strided RGB pass;
                # restore alpha so dimming never makes the LCD transparent.
                np.multiply(self._image, self.light_gain, out=self._dimmed, casting='unsafe')
                self._dimmed[:, :, 3] = self._image[:, :, 3]
                pixels = self._dimmed
            else:
                pixels = self._image
            self.provider.set_data_array(pixels, list(self.resolution))

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.layer is not None:
            paths = self.runtime.stage.GetSessionLayer().subLayerPaths
            if self.layer.identifier in paths:
                paths.remove(self.layer.identifier)
        try:
            if self.annotator is not None:
                self.annotator.detach([self.product.path])
        finally:
            try:
                if self.product is not None:
                    self.product.destroy()
            finally:
                self.provider = None


def create_camera_displays(runtime):
    from pxr import UsdGeom

    displays = {}
    try:
        for prim in runtime.stage.Traverse():
            if not prim.IsA(UsdGeom.Camera):
                continue
            targets = prim.GetRelationship('dexjoco2:displayMaterial').GetTargets()
            if not targets:
                continue
            if len(targets) != 1 or not runtime.stage.GetPrimAtPath(targets[0]):
                raise ValueError(f'Invalid camera display material: {prim.GetPath()}')
            displays[str(prim.GetPath())] = CameraDisplay(runtime, prim, targets[0])
    except Exception:
        for display in displays.values():
            display.close()
        raise
    return displays
