"""Progress and latched violations with full-rate load-event evidence."""
from dataclasses import dataclass, field
import math
import numpy as np
from .config import HammerNailConfig, FAILURE_REASONS, INWARD_FORCE_EPSILON_N


@dataclass
class HammerNailTaskState:
    config: HammerNailConfig
    elapsed: float = 0.
    steps: int = 0
    face_contact: bool = False
    normal_force: float = 0.
    peak_force: float = 0.
    hammer_impulse: float = 0.
    hammer_contact_count: int = 0
    failure_reason: str = ''
    failure_time_s: float = -1.
    succeed: bool = False
    truncated: bool = False
    nail_events: list = field(default_factory=list)
    _active_event: int | None = field(default=None, repr=False)

    def advance(self, dt, *, face_contact, normal_force, insertion_depth,
                hammer_force, hammer_colliders=(), foreign_contacts=()):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Task time must advance by positive finite simulation seconds')
        for name, value in (('contact force', normal_force), ('hammer force', hammer_force),
                            ('insertion depth', insertion_depth)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Expected nonnegative finite {name}')
        if not isinstance(face_contact, (bool, np.bool_)):
            raise ValueError('face_contact must be a boolean')
        if not face_contact and normal_force != 0:
            raise ValueError('Face force requires face contact')
        for contact in foreign_contacts:
            if (set(contact) != {'collider', 'force_n', 'impulse_ns'}
                    or not isinstance(contact['collider'], str) or not contact['collider'].startswith('/')
                    or not math.isfinite(contact['force_n']) or contact['force_n'] <= INWARD_FORCE_EPSILON_N
                    or not math.isfinite(contact['impulse_ns']) or contact['impulse_ns'] <= 0):
                raise ValueError('Invalid foreign nail load')
        if self.failed or self.truncated:
            return
        self.elapsed += dt
        self.steps += 1
        self.face_contact = bool(face_contact)
        self.normal_force = float(normal_force)
        self.peak_force = max(self.peak_force, self.normal_force)
        # A violation wins even on the success step or during the recorded tail.
        if foreign_contacts:
            self.failure_reason = 'non_hammer_nail_load'
            self.failure_time_s = self.elapsed
            self.succeed = False
            self._active_event = None
            self.nail_events.append(dict(kind='non_hammer_nail_load', step=self.steps,
                time_s=self.elapsed, insertion_depth_m=float(insertion_depth),
                contacts=[dict(contact) for contact in foreign_contacts]))
            return
        if hammer_force > INWARD_FORCE_EPSILON_N:
            impulse = hammer_force * dt
            self.hammer_impulse += impulse
            if self._active_event is None:
                self._active_event = len(self.nail_events)
                self.hammer_contact_count += 1
                self.nail_events.append(dict(kind='hammer_load', start_step=self.steps,
                    start_time_s=self.elapsed, impulse_ns=0., peak_force_n=0., colliders=[]))
            event = self.nail_events[self._active_event]
            event.update(end_step=self.steps, end_time_s=self.elapsed,
                         insertion_depth_m=float(insertion_depth))
            event['impulse_ns'] += impulse
            event['peak_force_n'] = max(event['peak_force_n'], float(hammer_force))
            event['colliders'] = sorted(set(event['colliders']) | set(hammer_colliders))
        else:
            self._active_event = None
        self.succeed |= (self.hammer_contact_count > 0
                         and insertion_depth >= self.config.insertion_depth_threshold)
        self.truncated = (not self.succeed and self.config.time_limit is not None
                          and self.elapsed + 1e-9 >= self.config.time_limit)

    @property
    def failed(self):
        return bool(self.failure_reason)

    @property
    def failure_code(self):
        return FAILURE_REASONS.index(self.failure_reason)

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def status(self):
        if self.failed:
            return 'Failed: non-hammer object pushed the nail inward; Reset to retry'
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        return f'Drive the near nail in by {self.config.insertion_depth_threshold * 1000:g} mm with the right-hand hammer'
