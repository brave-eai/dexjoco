"""Classify fresh nail loads, including friction, without changing physics."""
from dataclasses import dataclass
import math
import numpy as np
from .config import (
    INWARD_FORCE_EPSILON_N, NORMAL_ALIGNMENT_MIN, NAIL_TOP_TOLERANCE_M,
    NAIL_RADIUS_TOLERANCE_M,
)


@dataclass(frozen=True)
class NailContact:
    face_contact: bool
    normal_force: float
    hammer_force: float
    hammer_colliders: tuple[str, ...]
    foreign_contacts: tuple[dict, ...]


def _vector(value, name, *, unit=False):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f'Expected finite {name} vector')
    if unit and not np.isclose(np.linalg.norm(value), 1., atol=1e-4, rtol=0):
        raise ValueError(f'Expected unit {name} vector')
    return value


def _samples(data, offset, count):
    if count < 0 or (count and (offset < 0 or offset + count > len(data))):
        raise ValueError('Nail contact report contains invalid sample bounds')
    return data[offset:offset + count] if count else ()


def measure_nail_contacts(report, *, nail_ids, hammer_ids, face_pair, collider_paths,
                          lost_event, dt, nail_normal, hammer_normal,
                          nail_top, head_radius, nail_top_end):
    """Impulses act on collider0. Aggregate signed loads per other collider.

    Pure side/upward loads are allowed. Any other object's net inward load
    above the numerical floor fails the task, even if another object pulls up.
    Normal and friction contributions from the SAME collider cancel normally.
    Exact striking-face normal force remains a separate diagnostic measurement.
    Sleeping/cached forces are never counted as a new impulse or event.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Expected a positive finite physics timestep')
    nail_normal = _vector(nail_normal, 'nail normal', unit=True)
    hammer_normal = _vector(hammer_normal, 'hammer normal', unit=True)
    nail_top = _vector(nail_top, 'nail top')
    nail_top_end = _vector(nail_top_end, 'nail top end')
    if not math.isfinite(head_radius) or head_radius <= 0:
        raise ValueError('Expected positive finite nail head radius')
    headers, contacts, friction = report
    touching, face_impulse, inward = False, 0., {}
    for header in headers:
        if header.collider0 in nail_ids and header.collider1 not in nail_ids:
            other, nail, sign = header.collider1, header.collider0, 1
        elif header.collider1 in nail_ids and header.collider0 not in nail_ids:
            other, nail, sign = header.collider0, header.collider1, -1
        else:
            continue
        if header.type == lost_event:
            continue
        if other not in collider_paths:
            raise ValueError(f'Unknown collider in nail contact report: {other}')
        cs = _samples(contacts, header.contact_data_offset, header.num_contact_data)
        fs = _samples(friction, header.friction_anchors_offset, header.num_friction_anchors_data)
        for sample in (*cs, *fs):
            impulse = sign * _vector(sample.impulse, 'contact impulse')
            _vector(sample.position, 'contact position')
            inward[other] = inward.get(other, 0.) - float(impulse @ nail_normal)
        for contact in cs:
            normal = sign * _vector(contact.normal, 'contact normal', unit=True)
            if (other, nail) != face_pair:
                continue
            if normal @ -nail_normal < NORMAL_ALIGNMENT_MIN or normal @ hammer_normal < NORMAL_ALIGNMENT_MIN:
                continue
            offset = np.asarray(contact.position, dtype=float) - nail_top
            height = float(offset @ nail_normal)
            radial = offset - height * nail_normal
            travel = float((nail_top_end - nail_top) @ nail_normal)
            if (not min(0., travel) - NAIL_TOP_TOLERANCE_M <= height <= max(0., travel) + NAIL_TOP_TOLERANCE_M
                    or np.linalg.norm(radial) > head_radius + NAIL_RADIUS_TOLERANCE_M):
                continue
            touching = True
            face_impulse += max(0., float(sign * np.asarray(contact.impulse) @ normal))
    hammer_force, hammer_paths, foreign = 0., [], []
    for collider, impulse in sorted(inward.items(), key=lambda row: collider_paths[row[0]]):
        force = impulse / dt
        if not math.isfinite(force):
            raise ValueError('Nonfinite total nail contact force')
        if force <= INWARD_FORCE_EPSILON_N:
            continue
        path = collider_paths[collider]
        if collider in hammer_ids:
            hammer_force += force
            hammer_paths.append(path)
        else:
            foreign.append(dict(collider=path, force_n=force, impulse_ns=impulse))
    return NailContact(touching, face_impulse / dt, hammer_force, tuple(hammer_paths), tuple(foreign))
