"""Session-layer visual feedback; independent of success predicates."""
from pathlib import Path

from .config import ASSETS


def screen_texture(material, appearance, state):
    """Resolve a task state in the selected look, or in the base asset."""
    if not appearance:
        return str(ASSETS / 'core/ipad/textures' / (state + '.png'))
    attribute = material.GetAttribute('appearance:' + state)
    asset = attribute.Get() if attribute else None
    if not asset or not asset.resolvedPath or not Path(asset.resolvedPath).is_file():
        raise ValueError(f'Phone appearance {appearance!r} has no usable {state!r} texture')
    return asset.resolvedPath


def update_display(self, *, screen_on, failed, desktop_visible, code_length,
                   highlight_steps, screen_brightness, unlocked):
    from pxr import Usd, Sdf, Gf
    material = self._surface.GetPrim().GetParent()
    root = material.GetParent().GetParent()
    appearance = root.GetVariantSet('appearance').GetVariantSelection()
    key = (screen_on, failed, desktop_visible, code_length, tuple(highlight_steps),
           screen_brightness, unlocked, appearance)
    if key == self._display_key:
        return
    with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
        emission = self._surface.GetInput('emissiveColor')
        if screen_on:
            state = 'desktop' if desktop_visible else 'passcode_failed' if failed and (not any(highlight_steps)) else f'passcode_{code_length}'
            texture = screen_texture(material, appearance, state)
            self._texture.GetInput('file').Set(Sdf.AssetPath(texture))
            b = screen_brightness
            self._texture.GetInput('scale').Set(Gf.Vec4f(b, b, b, 1))
            emission.ConnectToSource(self._texture.ConnectableAPI(), 'rgb')
        else:
            emission.DisconnectSource()
            emission.Set(Gf.Vec3f(0))
        for k, visibility in enumerate(self._highlights):
            visibility.Set('inherited' if screen_on and (not unlocked) and (highlight_steps[k] > 0) else 'invisible')
    self._display_key = key
