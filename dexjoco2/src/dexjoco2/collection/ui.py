"""Collection keyboard and display adapters. Callbacks only queue commands."""
import numpy as np
from dexjoco2.control.actions import SIDES
from dexjoco2.sensors.sharpa_tactile import tactile_rgb


class CollectionKeyboard:
    def __init__(self, request):
        import carb.input
        import omni.appwindow
        self.input = carb.input.acquire_input_interface()
        self.keyboard = omni.appwindow.get_default_app_window().get_keyboard()

        def event(value, *_):
            if value.type == carb.input.KeyboardEventType.KEY_PRESS:
                if value.input == carb.input.KeyboardInput.SEMICOLON:
                    request('start')
                elif value.input == carb.input.KeyboardInput.R:
                    request('reset')
            return True

        self.callback = event
        self.subscription = self.input.subscribe_to_keyboard_events(self.keyboard, self.callback)

    def close(self):
        self.input.unsubscribe_to_keyboard_events(self.keyboard, self.subscription)


class CollectionPanel:
    """Formal collection controls; no manual Hold/resume episode path."""
    def __init__(self, workflow, *, viewer=None):
        import omni.ui as ui
        self.workflow = workflow
        self._preview_serial = -1
        title = workflow.task.task_name.replace('_', ' ').title() + ' Collection'
        self.window = ui.Window(title, width=480, height=600, padding_x=8, padding_y=8)
        self.window.frame.style = {
            'Label': {'font_size': 16},
            'Button': {'font_size': 20},
            'CollapsableFrame': {'font_size': 20},
        }
        status_style = {'font_size': 22}
        device_style = {'font_size': 20}
        with self.window.frame:
            with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                with ui.VStack(spacing=8, height=0):
                    self.state = ui.Label('', height=0, word_wrap=True, style=status_style)
                    self.start = ui.Button('Start collection (;)', height=40,
                                           clicked_fn=lambda: workflow.request('start'))
                    ui.Button('Discard + Reset (R)', height=40, clicked_fn=lambda: workflow.request('reset'))
                    with ui.CollapsableFrame('Task', height=0):
                        self.task = ui.Label('', height=0, word_wrap=True, style=status_style)
                    with ui.CollapsableFrame('Devices', height=0):
                        with ui.VStack(spacing=6, height=0):
                            self.inputs = ui.Label('', height=0, word_wrap=True, style=device_style)
                            self.haptic = ui.Label('', height=0, word_wrap=True, style=device_style)
                    if viewer is not None:
                        with ui.CollapsableFrame('View', height=0):
                            viewer.build(playback=False)
                    with ui.CollapsableFrame('Details', collapsed=True, height=0):
                        with ui.VStack(spacing=6, height=0):
                            self.tactile = ui.Label('', height=0, word_wrap=True, style=status_style)
                            ui.Label(str(workflow.config.out_dir.resolve()), height=0, word_wrap=True)
                            if workflow.config.defer_rgb:
                                ui.Label('RGB deferred to physics replay',
                                         height=0, word_wrap=True)
        make_guide = getattr(workflow.task, 'create_collection_guide', None)
        self.guide = make_guide() if make_guide else None
        self.tactile_window = None
        self.tactile_providers = {}
        if workflow.task.tactile is None:
            return
        self.tactile_window = ui.Window('Recorded Fingertip TacMaps', width=520, height=270)
        with self.tactile_window.frame:
            with ui.VStack(spacing=4):
                for side in SIDES:
                    ui.Label(f'{side} | thumb index middle ring pinky', height=20, tooltip='Inferno 0 - 255')
                    provider = ui.ByteImageProvider()
                    self.tactile_providers[side] = provider
                    ui.ImageWithProvider(provider, height=ui.Fraction(1),
                                         fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)

    def process_requests(self):
        pass

    def update(self):
        flow = self.workflow
        self.state.text = f'{flow.status} | saved {flow.saves.successes}'
        statuses = flow.session.statuses()
        self.inputs.text = flow.session.mode_label + '\n' + '\n'.join(
            f'{s}: {statuses.get(s, "Inactive; holding")}' for s in SIDES)
        self.task.text = self.guide.update() if self.guide else flow.task.collection_status()
        sensor = flow.task.tactile
        if sensor is None:
            self.tactile.text = 'Tactile sensing disabled'
        else:
            summary = sensor.summary()
            self.tactile.text = 'TacMap ' + ' | '.join(f'{s}: {summary["max_depth_mm"][i].max():.2f}mm' for i, s in enumerate(('R', 'L')))
        self.haptic.text = (f'Haptics: PUB active, subscribers={flow.feedback.publisher.subscribers}; SDK T=toggle D=debug'
                            if flow.feedback.publisher else 'Haptics sending disabled')
        self.start.enabled = flow.can_start
        if self.tactile_window is not None and self.tactile_window.visible and self._preview_serial != flow.preview_serial:
            self._preview_serial = flow.preview_serial
            # Preview textures are only 60 px per pad. Hidden windows leave the
            # serial untouched so reopening while paused uploads the latest frame.
            colors = (tactile_rgb(flow.preview_tactile[:, :, ::4, ::4]) if flow.preview_tactile is not None
                      else np.zeros((2, 5, 60, 60, 3), np.uint8))
            for i, side in enumerate(SIDES):
                strip = np.concatenate(colors[i], axis=1)
                rgba = np.dstack((strip, np.full(strip.shape[:2], 255, np.uint8)))
                self.tactile_providers[side].set_data_array(np.ascontiguousarray(rgba), [rgba.shape[1], rgba.shape[0]])

    def close(self):
        if self.guide:
            self.guide.close()
        if self.tactile_window is not None:
            self.tactile_window.destroy()
        self.window.destroy()
