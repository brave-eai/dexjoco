"""Keep the initialized Kit object graph out of automatic cyclic-GC scans.

New objects retain ordinary automatic garbage collection. A scene epoch ends
on Reset or when following stops; then the old graph is unfrozen and collected
before the new live graph is frozen. No GC thresholds or enable flags change.
"""
import gc
import time


class TeleopGarbageCollection:
    def __init__(self):
        # A permanent generation belongs to the whole interpreter. Respect an
        # existing owner's freeze rather than unfreezing its objects on exit.
        self.available = gc.get_freeze_count() == 0
        self.frozen = False
        self.generation = None
        self.following = False

    def sync(self, generation, following):
        """Return refresh time, or None when this epoch needs no maintenance."""
        if not self.available:
            return None
        refresh = self.generation != generation or (self.following and not following)
        self.following = following
        if not refresh:
            return None
        started = time.perf_counter()
        if self.frozen:
            gc.unfreeze()
            self.frozen = False
        gc.collect()
        gc.freeze()
        self.frozen = True
        self.generation = generation
        return time.perf_counter() - started

    def close(self):
        if self.frozen:
            gc.unfreeze()
            self.frozen = False
            gc.collect()
