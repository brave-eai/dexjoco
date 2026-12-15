"""Teleoperation panel; callbacks queue actions for the application loop."""

class TeleopPanel:
    def __init__(self, session, task=None, task_label='Task', task_status=None, *, viewer=None):
        import omni.ui as ui
        self.session = session
        self.task = task
        self.task_label = task_label
        self.format_task = task_status or (lambda task, info: info['status'])
        self._request = None
        combined = hasattr(session, 'arms')
        self.window = ui.Window('Vive + Manus' if combined else 'Manus Hands',
                                width=400, height=600, padding_x=8, padding_y=8)
        with self.window.frame:
            with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                with ui.VStack(spacing=8, height=0):
                    self.mode = ui.Label('Holding', height=0, word_wrap=True)
                    self.reason = ui.Label('', height=0, word_wrap=True)
                    with ui.HStack(height=30):
                        self.enable_button = ui.Button('Enable', clicked_fn=self.request_enable)
                        ui.Button('Hold', clicked_fn=self.request_hold)
                    self.task_status = None
                    if task is not None:
                        with ui.CollapsableFrame('Task', height=0):
                            self.task_status = ui.Label('', height=0, word_wrap=True)
                    with ui.CollapsableFrame('Devices', height=0):
                        with ui.VStack(spacing=6, height=0):
                            self.inputs = {side: ui.Label('', height=0, word_wrap=True) for side in ('right', 'left')}
                            self.arm_inputs = ({side: ui.Label('', height=0, word_wrap=True)
                                                for side in ('right', 'left')} if combined else {})
                    if viewer is not None:
                        with ui.CollapsableFrame('Scene and view', height=0):
                            viewer.build()

    def request_enable(self):
        self._request = 'enable'

    def request_hold(self):
        self._request = 'hold'

    def process_requests(self):
        # World.play() updates Kit internally; never call it from a UI callback.
        request, self._request = self._request, None
        if request == 'enable':
            if self.task is None or not self.task.state.done:
                self.session.enable()
        elif request == 'hold':
            self.session.hold()

    def update(self):
        statuses = self.session.statuses()
        for side, label in self.inputs.items():
            label.text = f'{side.capitalize()}: {statuses.get(side, "Inactive; holding")}'
        for side, label in self.arm_inputs.items():
            label.text = f'{side.capitalize()} arm: {self.session.arms[side].status}'
        state = 'Engaging' if self.session.engaging else ('Following' if self.session.enabled else 'Holding')
        self.mode.text = f'{self.session.mode_label} | {state}'
        self.reason.text = self.session.reason
        self.enable_button.enabled = all(status == 'Ready' for status in statuses.values())
        if self.task is not None:
            info = self.task.info()
            self.task_status.text = f'{self.task_label}: {self.format_task(self.task, info)}'
            self.enable_button.enabled &= not self.task.state.done

    def close(self):
        self.window.destroy()


