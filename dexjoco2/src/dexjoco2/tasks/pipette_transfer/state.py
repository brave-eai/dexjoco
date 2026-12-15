"""Simulation-independent task progress and termination rules."""

import math
from dataclasses import dataclass
from .config import PipetteTransferConfig, FAILURE_REASONS


@dataclass
class PipetteTransferState:
    config: PipetteTransferConfig
    elapsed: float = 0.
    steps: int = 0
    succeed: bool = False
    truncated: bool = False
    physics_error: str = ''
    failure_reason: str = ''
    phase: str = 'aspirate_ready'
    tip_ul: float = 0.
    received_ul: float = 0.
    aspirated_ul: float = 0.
    spilled_ul: float = 0.
    color_changed: bool = False
    color_change_duration: float = 0.
    reaction_started: bool = False
    reaction_elapsed: float = 0.
    stirrer_elapsed: float = 0.
    has_liquid: bool = False
    _aspiration_armed: bool = False
    _first_stage_dispensed: bool = False
    _first_stage_hit_b: bool = False
    _blowout_completed: bool = False
    stream_length_m: float = 0.
    stream_tail_m: float = 0.
    stream_distance_m: float = 0.
    button_travel_m: float = 0.
    aspiration_valid: bool = False
    dispense_valid: bool = False
    _filtered_travel_m: float = 0.

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def failed(self):
        return bool(self.failure_reason)

    @property
    def failure_code(self):
        return FAILURE_REASONS.index(self.failure_reason)

    def fail(self, reason):
        if reason not in FAILURE_REASONS[1:]:
            raise ValueError('Unknown pipetting failure reason')
        self.failure_reason = reason
        self.phase = 'failed'
        self.succeed = False
        self.stream_length_m = self.stream_tail_m = 0.

    @property
    def reaction_progress(self):
        return min(1., self.reaction_elapsed/self.config.reaction_duration)

    @property
    def stirrer_angle(self):
        return (self.stirrer_elapsed*self.config.stirrer_rpm*6.) % 360.

    @property
    def status(self):
        if self.physics_error:return 'Physics error; Reset required: '+self.physics_error
        if self.failed:return 'Failed: '+self.failure_reason+'; Reset to retry'
        if self.succeed:return 'Success'
        if self.truncated:return 'Timed out'
        return self.phase

    def advance(self, dt, *, travel, aspiration_valid, dispense_valid,
                source_contact, source_fully_submerged, receiver_contact, stream_distance_m):
        if not math.isfinite(dt) or dt<=0 or not math.isfinite(travel):
            raise ValueError('Finite positive dt and finite button travel required')
        if self.truncated or self.failed:return
        self.stirrer_elapsed+=dt
        self.steps+=1;self.elapsed+=dt
        was_reacting=self.reaction_started
        self.button_travel_m=max(0.,travel)
        self.aspiration_valid=bool(aspiration_valid)
        self.dispense_valid=bool(dispense_valid)
        distance=stream_distance_m
        if not math.isfinite(distance) or distance<0:raise ValueError('Invalid stream distance')
        self.stream_distance_m=distance
        config=self.config
        previous=self._filtered_travel_m
        current=min(self.button_travel_m,config.second_stop_m)
        # Position hysteresis suppresses solver chatter but accumulates slow
        # deliberate motion. Snap only within 10 um of calibrated endpoints.
        delta=current-previous
        if abs(delta)<=config.button_noise_m:current=previous
        else:current-=math.copysign(config.button_noise_m,delta)
        for stop in (0.,config.first_stop_m,config.second_stop_m):
            if abs(self.button_travel_m-stop)<=config.button_noise_m:
                current=stop
                break
        self._filtered_travel_m=current
        releasing=min(current,config.first_stop_m)<min(previous,config.first_stop_m)
        pressing=current>previous
        first_stage=self.button_travel_m+1e-12>=config.first_stop_m-config.press_tolerance_m
        second_stage=self.button_travel_m+1e-12>=config.second_stop_threshold_m
        if not self.succeed:
            if not self.reaction_started and source_contact and second_stage:
                self.fail('second_stop_in_source')
                return
            if not self.reaction_started and source_fully_submerged:
                self.fail('tip_fully_submerged')
                return
            if receiver_contact and (self.has_liquid or self._first_stage_dispensed or self.reaction_started):
                self.fail('tip_touched_receiver_liquid')
                return
        if (not self.has_liquid and pressing and first_stage
                and self.button_travel_m<=config.first_stop_m+config.press_tolerance_m):
            self._aspiration_armed=True
        amount=0.
        self.phase='dispense_ready' if self.has_liquid else 'aspirate_ready'
        if (releasing and self.button_travel_m<=config.aspiration_release_m
                and aspiration_valid and self._aspiration_armed and not self.has_liquid):
            # First-stop prepress must be followed by a near-complete release
            # while immersed. Test measured travel, not the hysteresis offset.
            # Volumes remain nominal rather than metered by travel.
            self.has_liquid=True
            self._aspiration_armed=False
            self._first_stage_dispensed=False
            self._first_stage_hit_b=False
            self._blowout_completed=False
            self.tip_ul=config.dose_ul
            self.aspirated_ul+=config.dose_ul
            self.phase='dispense_ready'
        elif pressing and self.has_liquid:
            if first_stage and not self._first_stage_dispensed:
                amount=max(0.,self.tip_ul-config.blowout_residual_ul)
                self.tip_ul-=amount
                self._first_stage_dispensed=True
                self._first_stage_hit_b=bool(dispense_valid)
                self.phase='dispensing'
            if second_stage:
                # Reaching the second-stop detection threshold expels the residual.
                # A single coarse step can cross both stops; account for both.
                residual_ready=math.isclose(self.tip_ul,config.blowout_residual_ul,abs_tol=1e-6)
                amount+=self.tip_ul
                self.tip_ul=0.
                self.has_liquid=False
                self._blowout_completed=bool(residual_ready and self._first_stage_dispensed
                                              and self._first_stage_hit_b
                                              and dispense_valid)
                if self._blowout_completed:self.reaction_started=True
                self.phase='blowing_out'
            if dispense_valid:self.received_ul+=amount
            else:
                self.spilled_ul+=amount
                if amount > 0:
                    self.fail('spilled_liquid')
                    return
        if not self.has_liquid and current==0.:
            # A completed release in air consumes the prepress. Merely dipping
            # an empty tip later must not reuse a previous aspiration stroke.
            self._aspiration_armed=False
        if self.has_liquid and self._first_stage_dispensed and amount==0:
            self.phase='blowout_ready'
        pouring=amount>0
        # A finite stream grows downwards, then its tail follows after the
        # nozzle empties. This is visual only; the action above starts reaction.
        if pouring or self.stream_length_m>self.stream_tail_m:
            self.stream_length_m=min(self.config.stream_max_length_m,
                                     self.stream_length_m+self.config.stream_speed_m_s*dt)
            if not pouring:self.stream_tail_m+=self.config.stream_speed_m_s*dt
            if self.stream_tail_m>=min(distance,self.stream_length_m):
                self.stream_length_m=self.stream_tail_m=0.
        if self.reaction_started:
            if was_reacting:self.reaction_elapsed+=dt
            if self.reaction_elapsed+1e-9>=config.reaction_duration:
                self.reaction_elapsed=max(self.reaction_elapsed,config.reaction_duration)
                self.color_changed=True
            self.color_change_duration=max(0.,self.reaction_elapsed-config.reaction_duration)
            self.phase='verify_reaction' if self.color_changed else 'color_developing'
            self.succeed |= self.color_changed
        if self.config.time_limit is not None and not self.succeed:
            self.truncated=self.elapsed+1e-9>=self.config.time_limit
