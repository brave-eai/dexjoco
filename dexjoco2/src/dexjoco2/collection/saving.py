"""Track completed recordings while their existing writers finish in the background."""
from dexjoco2.data.episode_writer import EpisodeWriter


class PendingSaves:
    """Own retired writers; the workflow decides when to start or stop recording."""

    def __init__(self):
        self._writers: list[EpisodeWriter] = []
        self.successes = 0

    @property
    def count(self):
        return len(self._writers)

    @property
    def requested_successes(self):
        return sum(writer.success_requested for writer in self._writers)

    def add(self, writer: EpisodeWriter):
        self._writers.append(writer)

    def _report(self, writer, *, exiting=False):
        if writer.error:
            print(f'COLLECTION_SAVE_ERROR {writer.error}', flush=True)
            if getattr(writer, 'partial', None) is not None:
                print(f'COLLECTION_SAVE_PARTIAL {writer.partial}', flush=True)
        elif writer.saved:
            self.successes += 1
            if exiting:
                print(f'COLLECTION_SAVED_ON_EXIT frames={writer.frames} path={writer.path}', flush=True)
            else:
                print(f'COLLECTION_SAVED successes={self.successes} frames={writer.frames} path={writer.path}', flush=True)

    def poll(self):
        """Count only finished saves; propagate failures to the foreground workflow."""
        for writer in self._writers[:]:
            if not writer.done:
                continue
            self._writers.remove(writer)
            self._report(writer)
            if writer.error:
                raise RuntimeError('SAVE ERROR: ' + writer.error)

    def close(self):
        """Wait for remaining writers; retain unfinished ones if joining fails."""
        errors = []
        for writer in self._writers[:]:
            try:
                writer.close()
            except RuntimeError as exc:
                errors.append(str(exc))
                continue
            self._writers.remove(writer)
            self._report(writer, exiting=True)
            if writer.error:
                errors.append('SAVE ERROR: ' + writer.error)
        if errors:
            raise RuntimeError('; '.join(errors))
