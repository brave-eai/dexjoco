"""Animate the monitor backlight using the recorded wake time."""
import math

WAKE_FADE_SECONDS = 0.75


def update_display(self, *, screen_on, screen_elapsed):
    from pxr import Gf, Usd

    if not math.isfinite(screen_elapsed) or screen_elapsed < 0:
        raise ValueError('Monitor wake time must be finite and nonnegative')
    progress = min(1.0, screen_elapsed / WAKE_FADE_SECONDS) if screen_on else 0.0
    brightness = progress * progress * (3.0 - 2.0 * progress)
    if brightness == self._display_brightness:
        return
    with Usd.EditContext(self.runtime.stage, self.runtime.stage.GetSessionLayer()):
        self._backlight.Set(Gf.Vec4f(brightness, brightness, brightness, 1.0))
    self._display_brightness = brightness
