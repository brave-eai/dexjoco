"""Scoped PhysX-to-USD publication settings, independent of rendering quality."""
from contextlib import contextmanager


class DeferredUsdUpdates:
    """Read live PhysX between renders; callers explicitly publish render poses."""
    paths = ('/physics/updateToUsd', '/physics/updateVelocitiesToUsd')

    def __init__(self):
        import carb.settings
        self.settings = carb.settings.get_settings()
        self.original = {path: self.settings.get(path) for path in self.paths}
        self.closed = False
        try:
            self._restore(dict.fromkeys(self.paths, False))
        except BaseException:
            self.close()
            raise

    def _restore(self, values):
        for path, value in values.items():
            if value is None:
                self.settings.destroy_item(path)
            else:
                self.settings.set(path, value)

    @contextmanager
    def suspended(self):
        """Use the original settings during reset, including native warm-up."""
        current = {path: self.settings.get(path) for path in self.paths}
        self._restore(self.original)
        try:
            yield
        finally:
            if not self.closed:
                self._restore(current)

    def close(self):
        if not self.closed:
            self._restore(self.original)
            self.closed = True
