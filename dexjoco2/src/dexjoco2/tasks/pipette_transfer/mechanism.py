"""Pipette button actuation and physical stream queries."""

import math
import numpy as np


class ButtonPressForce:
    """Axial contact load on the cap, including friction; never spring-derived."""

    def __init__(self, actor, lost_event):
        self.actor = actor
        self.lost_event = lost_event
        self.clear()

    def clear(self):
        self._pairs = {}
        self.force_n = 0.
        self.fresh = True

    def update(self, report, dt, press_axis):
        headers, contacts, friction = report
        fresh_pairs = set()
        for header in headers:
            if header.actor0 == self.actor:
                sign = 1
            elif header.actor1 == self.actor:
                sign = -1
            else:
                continue
            key = (header.collider0, header.collider1)
            if header.type == self.lost_event:
                self._pairs.pop(key, None)
                continue
            if not header.num_contact_data:
                continue
            samples = (*contacts[header.contact_data_offset:header.contact_data_offset + header.num_contact_data],
                       *friction[header.friction_anchors_offset:header.friction_anchors_offset + header.num_friction_anchors_data])
            force = sign * np.sum([np.asarray(c.impulse, dtype=float) for c in samples], axis=0) / dt
            if np.isfinite(force).all():
                self._pairs[key] = force
                fresh_pairs.add(key)
        self.force_n = max(0., sum(float(force @ press_axis) for force in self._pairs.values()))
        # Sleeping contacts retain the last measured load until CONTACT_LOST.
        self.fresh = all(key in fresh_pairs for key in self._pairs)


def button_drive(q, config):
    """4 N first stop, a short 4-to-10 N wall, then 15 N at full travel.

    A finite 0.2 mm transition makes the stops distinct without a discontinuous
    force switch that can chatter. Each returned drive is the local spring law.
    """
    travel=-q
    k1=config.button_first_stiffness_n_m
    first_force=config.button_preload_n+k1*config.first_stop_m
    transition_end=config.first_stop_m+config.button_stop_transition_m
    if travel <= config.first_stop_m:
        return k1, config.button_preload_n/k1
    if travel < transition_end:
        stiffness=(config.button_second_entry_force_n-first_force)/config.button_stop_transition_m
        return stiffness, -config.first_stop_m+first_force/stiffness
    stiffness=(config.button_second_end_force_n-config.button_second_entry_force_n)/(config.second_stop_m-transition_end)
    return stiffness, -transition_end+config.button_second_entry_force_n/stiffness


def set_button_drive(pipettor, button_index, config, q):
    from isaacsim.core.utils.types import ArticulationAction
    stiffness,target=button_drive(q,config)
    controller=pipettor.get_articulation_controller()
    kps,kds=controller.get_gains()
    kps=np.asarray(kps).copy();kds=np.asarray(kds).copy()
    # Near-critical damping for the 8 g cap plus 8 g joint armature keeps first-stage
    # force application from transiently crossing into the second stage.
    kps[button_index]=stiffness;kds[button_index]=2*math.sqrt(stiffness*.016)
    controller.set_gains(kps=kps,kds=kds)
    controller.apply_action(ArticulationAction(joint_positions=np.array([target]),joint_indices=np.array([button_index])))
