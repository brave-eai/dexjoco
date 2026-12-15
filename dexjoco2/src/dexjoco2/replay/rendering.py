"""Stationary rendering and tactile video export."""
import time
from dexjoco2.simulation.usd_sync import DeferredUsdUpdates


class ReplayRendering:
    """Render synchronized camera data at a frozen physical state."""
    def __init__(self, renderer, spp, updates=None, headless=False):
        import carb.settings
        from dexjoco2.simulation.cameras import RenderingPreset
        self.quality = RenderingPreset('quality')
        self.viewport_updates = None
        if headless and self.quality.viewport:
            self.viewport_updates = self.quality.viewport.updates_enabled
            self.quality.viewport.updates_enabled = False
        self.settings = carb.settings.get_settings()
        values = {'/rtx/rendermode': 'PathTracing' if renderer == 'pathtracing' else 'RayTracedLighting',
                  # World sets Kit's limiter to the data FPS. Offline capture
                  # may render repeatedly at one frozen state and must not wait
                  # a wall-clock frame interval on each update.
                  '/app/runLoops/main/rateLimitEnabled': False,
                  '/rtx/post/motionblur/enabled': False,
                  '/omni/replicator/captureMotionBlur': False}
        if renderer == 'pathtracing':
            # A full requested sample budget in one render also covers Kit
            # builds that reset accumulation on timeline/Fabric refreshes.
            values.update({'/rtx/pathtracing/spp': spp, '/rtx/pathtracing/totalSpp': spp,
                           '/rtx/pathtracing/optixDenoiser/enabled': True,
                           '/rtx/pathtracing/maxBounces': 8})
        self.original = {k: self.settings.get(k) for k in values}
        for key, value in values.items():
            self.settings.set(key, value)
        # Created after replay initialization; capture publishes poses before
        # task visuals and cameras, and close restores the next episode's setup.
        self.usd_updates = DeferredUsdUpdates()
        # dataset_app_options configures zero-delay rendering before Kit starts.
        # One update delivers the current state; extra updates improve visual
        # convergence without advancing physics.
        self.updates = updates if updates is not None else 1
        self.timings = {}

    def capture(self, runtime, cameras):
        before_time, before_step = runtime.world.current_time, runtime.world.current_time_step_index
        started = time.perf_counter()
        runtime.prepare_render()
        synced = time.perf_counter()
        self.update_seconds = []
        for _ in range(self.updates):
            update_started = time.perf_counter()
            runtime.world.render()
            self.update_seconds.append(time.perf_counter() - update_started)
        rendered = time.perf_counter()
        images, depths = cameras.capture()
        self.timings = dict(sync=synced - started, render=rendered - synced,
                            readback=time.perf_counter() - rendered)
        if runtime.world.current_time != before_time or runtime.world.current_time_step_index != before_step:
            raise RuntimeError('Offline rendering unexpectedly advanced physics')
        return images, depths

    def close(self):
        self.usd_updates.close()
        for path, value in self.original.items():
            if value is None:
                self.settings.destroy_item(path)
            else:
                self.settings.set(path, value)
        if self.viewport_updates is not None:
            self.quality.viewport.updates_enabled = self.viewport_updates
        self.quality.close()
