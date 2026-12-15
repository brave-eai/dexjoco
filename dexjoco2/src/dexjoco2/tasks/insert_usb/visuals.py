"""A short, scene-native AutoPlay notification on physical USB insertion."""


class LaptopScreen:
    MODES = ('idle', 'connected')
    NOTIFICATION_SECONDS = 6.0

    def __init__(self, stage, laptop_path):
        self.stage = stage
        self._visibility = {}
        for mode in self.MODES:
            path = f'{laptop_path}/Source/ScreenDisplay/{mode}'
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.GetAttribute('visibility'):
                raise ValueError(f'Laptop screen is missing: {path}')
            self._visibility[mode] = prim.GetAttribute('visibility')
        self.mode = None
        self._inserted = False
        self._connected_at = None

    def reset(self):
        # Runtime resets can restore session opinions independently of this cache.
        self.mode = None
        self._inserted = False
        self._connected_at = None
        self.set_mode('idle')

    def update(self, state):
        # Trigger on seated contact immediately, independently of the task's
        # one-second success hold. Replugging can show another notification.
        if state.inserted and not self._inserted:
            self._connected_at = state.elapsed
        if not state.inserted:
            self._connected_at = None
        self._inserted = state.inserted
        visible = (self._connected_at is not None
                   and state.elapsed - self._connected_at < self.NOTIFICATION_SECONDS)
        self.set_mode('connected' if visible else 'idle')

    def set_mode(self, mode):
        if mode not in self.MODES:
            raise ValueError(f'Unknown laptop screen mode: {mode}')
        if mode == self.mode:
            return
        from pxr import Usd
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for name, attribute in self._visibility.items():
                attribute.Set('inherited' if name == mode else 'invisible')
        self.mode = mode
