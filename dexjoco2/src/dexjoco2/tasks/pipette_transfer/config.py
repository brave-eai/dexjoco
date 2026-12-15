"""Task parameters, scene paths and data contract constants."""

import math
from dataclasses import dataclass
from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.paths import task_scene

from dexjoco2.data.schema import task_field
from dexjoco2.tasks import TASK_TIME_LIMIT_S


SCENE_PATH = task_scene('pipette_transfer')

MECHANISM = 'pipette_contained_dispense_terminal_errors'
BUTTON_DRIVE_MAX_FORCE_N = 40.
FAILURE_REASONS = ('', 'spilled_liquid', 'second_stop_in_source',
                   'tip_fully_submerged', 'tip_touched_receiver_liquid')

REPLAY_FIELDS = ('button_joint_state', 'liquid_volumes_ul', 'liquid_flow_state',
                 'liquid_task_flags', 'button_travel_m', 'reaction_state', 'failed', 'failure_code')


@dataclass(frozen=True)
class PipetteTransferConfig:
    pipettor_path: str = '/World/Objects/task_pipettor'
    beaker_path: str = '/World/Objects/task_beaker'
    beaker_b_path: str = '/World/Objects/task_beaker_b'
    stand_path: str = '/World/Objects/task_pipettor_stand'
    maximum_tilt_degrees: float = 30.
    tip_length_m: float = .052
    wall_clearance_m: float = .0003
    bottom_clearance_m: float = .0001
    first_stop_m: float = .0035
    second_stop_m: float = .008
    press_tolerance_m: float = .0004
    aspiration_release_m: float = .0005
    second_stop_threshold_m: float = .007
    button_noise_m: float = .00001
    button_preload_n: float = .5
    button_first_stiffness_n_m: float = 1000.
    button_stop_transition_m: float = .0002
    button_second_entry_force_n: float = 10.
    button_second_end_force_n: float = 15.
    blowout_residual_ul: float = 2.
    dose_ul: float = 200.
    reaction_duration: float = 2.
    stirrer_rpm: float = 300.
    time_limit: float | None = TASK_TIME_LIMIT_S
    enable_tactile: bool = True
    tactile_method: str = DEFAULT_TACTILE_METHOD
    tactile_resolution_step: int = 1
    # Fixed central liquid planes measured from the visible vessel meshes.
    # Nominal transferred volumes do not lower or raise either surface.
    beaker_surface_z: float = .0642
    beaker_bottom_z: float = .0042
    beaker_b_surface_z: float = .0342
    stream_speed_m_s: float = 1.
    stream_max_length_m: float = 10.
    beaker_inner_radius: float = .03725
    beaker_b_rim_z: float = .100
    beaker_b_inner_radius: float = .03725

    def __post_init__(self):
        validate_tactile_method(self.tactile_method)
        for name in ('wall_clearance_m','bottom_clearance_m','tip_length_m',
                     'first_stop_m','second_stop_m','button_noise_m','button_preload_n','dose_ul','blowout_residual_ul',
                     'button_first_stiffness_n_m','button_stop_transition_m',
                     'button_second_entry_force_n','button_second_end_force_n',
                     'reaction_duration','stirrer_rpm','maximum_tilt_degrees',
                     'stream_speed_m_s','stream_max_length_m'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError(f'{name} must be positive and finite')
        if not 0 < self.button_noise_m < self.press_tolerance_m < self.first_stop_m:
            raise ValueError('Invalid press tolerance')
        if not (math.isfinite(self.aspiration_release_m)
                and self.button_noise_m < self.aspiration_release_m < self.first_stop_m-self.press_tolerance_m):
            raise ValueError('Aspiration release must exceed noise and remain below the first-stop band')
        if self.second_stop_m-self.first_stop_m <= 2*self.press_tolerance_m:
            raise ValueError('Button stages must have distinct detection bands')
        if not (math.isfinite(self.second_stop_threshold_m)
                and self.first_stop_m+self.press_tolerance_m < self.second_stop_threshold_m <= self.second_stop_m):
            raise ValueError('Second-stop threshold must exceed the first-stop band and not exceed full travel')
        if not self.button_noise_m < self.button_stop_transition_m < self.second_stop_m-self.first_stop_m:
            raise ValueError('First-stop transition must fit between the stops and exceed noise')
        first_force=self.button_preload_n+self.button_first_stiffness_n_m*self.first_stop_m
        if not first_force < self.button_second_entry_force_n < self.button_second_end_force_n < BUTTON_DRIVE_MAX_FORCE_N:
            raise ValueError('Button forces must increase across both stops and stay below the drive limit')
        if self.blowout_residual_ul >= self.dose_ul:
            raise ValueError('Blow-out residual must be smaller than the metered dose')
        if self.dose_ul > 200:
            raise ValueError('The current tip is configured for at most 200 uL')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit<=0):
            raise ValueError('Invalid time limit')
        if self.tactile_resolution_step not in (1,2,3,4,5,6,8,10,12,15,16,20,24,30,40,48,60,80,120,240):
            raise ValueError('Tactile resolution step must divide 240')
        if not 0 < self.maximum_tilt_degrees < 90:
            raise ValueError('Pipettor tilt must be between 0 and 90 degrees')
        for value in (self.beaker_bottom_z, self.beaker_surface_z, self.beaker_b_surface_z,
                      self.beaker_b_rim_z, self.beaker_inner_radius, self.beaker_b_inner_radius):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Vessel dimensions must be positive and finite')
        if not (self.beaker_bottom_z + self.bottom_clearance_m < self.beaker_surface_z
                and self.beaker_bottom_z < self.beaker_b_surface_z < self.beaker_b_rim_z):
            raise ValueError('Liquid planes must lie above the bottom and below the receiver rim')
        if self.wall_clearance_m >= min(self.beaker_inner_radius, self.beaker_b_inner_radius):
            raise ValueError('Vessels must exceed the wall clearance')


DATA_FIELDS = {
    'button_travel_m': task_field(units='m'),
    'button_joint_state': task_field('float32', (2,)),
    'liquid_volumes_ul': task_field(shape=(4,)),
    'liquid_flow_state': task_field(shape=(4,)),
    'reaction_state': task_field(shape=(6,)),
    'liquid_task_flags': task_field('bool', (3,)),
    'failed': task_field('bool'),
    'failure_code': task_field('int64'),
}

# Behavior parameters only; descriptions and sensor/export settings are informational.
REPLAY_DIFFERENCE_FIELDS = (
    'task_name', 'mechanism', 'replay_comparison_fields', 'object_pose_paths', 'articulation_joint_names',
    'time_limit', 'liquid_task_flag_fields', 'reaction_state_fields', 'task_config.pipettor_path',
    'task_config.beaker_path', 'task_config.beaker_b_path', 'task_config.stand_path',
    'failure_code_values', 'liquid_flow_state_fields', 'task_config.tip_length_m',
    'task_config.wall_clearance_m', 'task_config.bottom_clearance_m',
    'task_config.maximum_tilt_degrees', 'task_config.first_stop_m', 'task_config.second_stop_m',
    'task_config.press_tolerance_m', 'task_config.second_stop_threshold_m', 'task_config.button_noise_m', 'task_config.button_preload_n',
    'task_config.aspiration_release_m',
    'task_config.button_first_stiffness_n_m', 'task_config.button_stop_transition_m',
    'task_config.button_second_entry_force_n', 'task_config.button_second_end_force_n',
    'task_config.blowout_residual_ul', 'task_config.dose_ul', 'task_config.reaction_duration',
    'task_config.beaker_surface_z', 'task_config.beaker_bottom_z', 'task_config.beaker_b_surface_z',
    'task_config.beaker_inner_radius', 'task_config.beaker_b_rim_z',
    'task_config.beaker_b_inner_radius',
)

# Absolute tolerances for essential mechanism state; discrete states must match.
REPLAY_TOLERANCES = {
    'button_travel_m': 1e-6,
    'liquid_task_flags': 0.0,
    'reaction_state': (0.0, 1e-6, 1e-6, 0.0, 0.0, 1e-6),
    'liquid_volumes_ul': 1e-6,
    'failed': 0.0,
    'failure_code': 0.0,
}
