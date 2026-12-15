"""Simulation-independent progress, success and timeout rules."""
from dataclasses import dataclass
import math
from .config import MicrowaveCookConfig


@dataclass
class MicrowaveTaskState:
    config: MicrowaveCookConfig
    elapsed: float = 0.0
    steps: int = 0
    target_plate_inside: bool = False
    bun_inside: bool = False
    bun_grasped: bool = False
    bun_lifted_with_tongs: bool = False
    bun_picked_up: bool = False
    bun_on_target_plate: bool = False
    tongs_outside: bool = True
    bun_lift_m: float = 0.0
    placement_hold: float = 0.0
    placement_ready: bool = False
    door_angle_degrees: float = 0.0
    door_closed: bool = True
    button_travel_m: float = 0.0
    button_pressed: bool = False
    button_ever_pressed: bool = False
    button_press_count: int = 0
    succeed: bool = False
    failed: bool = False
    failure_code: int = 0
    bun_on_plate: bool = False
    bun_bad_contact: bool = False
    tongs_floor_contact: bool = False
    bun_off_plate_rest_s: float = 0.0
    bun_bad_contact_s: float = 0.0
    truncated: bool = False

    def advance(self, dt, *, target_plate_inside, bun_inside, bun_grasped, bun_lift_m,
                bun_on_target_plate, bun_speed_m_s, bun_angular_speed_rad_s, tongs_outside, door_angle_degrees, button_travel_m,
                bun_on_plate, bun_bad_contact, tongs_floor_contact):
        if not math.isfinite(dt) or dt <= 0 or (not all(map(math.isfinite, (door_angle_degrees, button_travel_m, bun_lift_m, bun_speed_m_s, bun_angular_speed_rad_s)))) or min(bun_speed_m_s, bun_angular_speed_rad_s) < 0:
            raise ValueError('Positive finite step time and finite joint measurements required')
        if self.truncated:
            return
        self.elapsed += dt
        self.steps += 1
        self.target_plate_inside = bool(target_plate_inside)
        self.bun_inside = bool(bun_inside)
        self.bun_grasped = bool(bun_grasped)
        self.bun_lift_m = float(bun_lift_m)
        self.bun_lifted_with_tongs |= self.bun_grasped and bun_lift_m >= self.config.lift_height_m
        self.bun_picked_up |= self.bun_grasped and bun_lift_m >= self.config.bun_pickup_height_m
        self.bun_on_target_plate = bool(bun_on_target_plate)
        self.tongs_outside = bool(tongs_outside)
        self.bun_on_plate = bool(bun_on_plate)
        self.bun_bad_contact = bool(bun_bad_contact)
        self.tongs_floor_contact = bool(tongs_floor_contact)
        # Holding a bun still in the jaws is valid. Only released, unsupported
        # stillness counts, and motion / regripping / plate support resets it.
        off_plate_rest = (self.bun_picked_up and not self.bun_grasped and not self.bun_on_plate
                          and bun_speed_m_s <= self.config.bun_rest_max_speed_m_s
                          and bun_angular_speed_rad_s <= self.config.bun_rest_max_angular_speed_rad_s)
        self.bun_off_plate_rest_s = self.bun_off_plate_rest_s + dt if off_plate_rest else 0.
        # A held bun must also avoid sustained contact with other objects.
        self.bun_bad_contact_s = (self.bun_bad_contact_s + dt
                                  if self.bun_picked_up and self.bun_bad_contact else 0.)
        if not self.failed and not self.succeed:
            if self.bun_bad_contact_s + 1e-9 >= self.config.bun_bad_contact_hold_s:
                self.failure_code = 3
            elif self.bun_off_plate_rest_s + 1e-9 >= self.config.bun_rest_hold_s:
                self.failure_code = 1
            elif self.tongs_floor_contact:
                self.failure_code = 2
            self.failed = self.failure_code != 0
        if self.failed:
            self.placement_hold = 0.
            self.placement_ready = False
            return
        placed = (self.bun_lifted_with_tongs and self.target_plate_inside and self.bun_inside
                  and self.bun_on_target_plate and not self.bun_grasped
                  and bun_speed_m_s <= self.config.placement_max_speed_m_s)
        self.placement_hold = self.placement_hold + dt if placed else 0.
        self.placement_ready = self.placement_hold + 1e-9 >= self.config.placement_hold_s
        self.door_angle_degrees = float(door_angle_degrees)
        self.door_closed = abs(door_angle_degrees) <= self.config.door_closed_degrees
        self.button_travel_m = max(0.0, float(button_travel_m))
        rising = not self.button_pressed and self.button_travel_m >= self.config.button_press_depth_m
        if rising:
            self.button_pressed = self.button_ever_pressed = True
            self.button_press_count += 1
        elif self.button_pressed and self.button_travel_m <= self.config.button_release_depth_m:
            self.button_pressed = False
        self.succeed |= self.placement_ready and self.tongs_outside and self.door_closed and rising
        self.truncated = bool(not self.succeed and self.config.time_limit is not None and (self.elapsed + 1e-09 >= self.config.time_limit))

    @property
    def done(self):
        return self.succeed or self.failed or self.truncated

    @property
    def status(self):
        if self.failed:
            reasons = {1: 'Released bun rested outside both plates',
                       2: 'Food tongs touched the floor',
                       3: 'Bun maintained contact with a forbidden object'}
            return reasons[self.failure_code] + '; reset to retry'
        if self.succeed:
            return 'Success'
        if self.truncated:
            return 'Timed out'
        if not self.bun_lifted_with_tongs:
            return 'Grip the bun with both food-tong jaws and lift it'
        if not self.placement_ready:
            return 'Release the bun onto the plate inside the microwave'
        if not self.tongs_outside:
            return 'Remove the food tongs from the microwave'
        if not self.door_closed:
            return 'Close the microwave door'
        return 'Press START / STOP'
