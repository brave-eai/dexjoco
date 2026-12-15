"""Audit raw glove packets with the local SDK schema, without Isaac or a live glove."""
import numpy as np

from dexjoco2.control.actions import SIDES
from dexjoco2.protocols.manus import load_proto, raw_poses, wire_clock


def audit_action_sources(data, active_sides=SIDES):
    """Verify archived wire bytes against per-side columns and repeated identities."""
    required = ('hand_source_raw_bytes', 'hand_source_raw_size', 'hand_source_session',
                'hand_source_clock', 'hand_source_seq', 'hand_source_ingress_ns',
                'hand_source_completed_ns', 'hand_source_published_ns', 'hand_source_age',
                'hand_action_receive_time', 'hand_source_stamp', 'glove_node_pose', 'glove_node_pose_valid')
    if any(name not in data for name in required):
        raise ValueError('Exact wire audit requires collection with --debug')
    pb = load_proto()
    names = [name for name in data if name.startswith('hand_source_')]
    names += ['glove_node_pose', 'glove_node_pose_valid', 'hand_action_receive_time']
    previous = {}
    counts = {side: dict(valid=0, reused=0, max_receive_age_s=0.) for side in SIDES}
    frames = len(data['glove_node_pose_valid'])
    for start in range(0, frames, 32):
        batch = {name: data[name][start:start + 32] for name in names}
        for row in range(len(batch['glove_node_pose_valid'])):
            valid = batch['glove_node_pose_valid'][row]
            if not all(valid[SIDES.index(side)] for side in active_sides):
                raise ValueError(f'Action {start + row}: missing active hand source')
            for index, side in enumerate(SIDES):
                if not valid[index]:
                    continue
                def value(name):
                    return batch['hand_source_' + name][row, index]
                seq = int(value('seq'))
                session, clock = bytes(value('session')), bytes(value('clock'))
                ingress, completed, published = (int(value(n)) for n in ('ingress_ns', 'completed_ns', 'published_ns'))
                size = int(value('raw_size'))
                archive = value('raw_bytes')
                if not (seq > 0 and 0 < ingress <= completed <= published
                        and any(session) and any(clock) and 0 < size <= len(archive)):
                    raise ValueError('Invalid source identity, times or raw length')
                payload = bytes(archive[:size])
                raw = pb.MocapKeypoints.FromString(payload)
                stamp = (raw.header.stamp.sec, raw.header.stamp.nanosec)
                wire_clock(payload, stamp)
                if not (0 <= stamp[1] < 1_000_000_000 and np.array_equal(value('stamp'), stamp)
                        and np.array_equal(raw_poses(raw, side), batch['glove_node_pose'][row, index])):
                    raise ValueError('Archived raw input disagrees with source columns')
                age = float(value('age'))
                expected_age = batch['hand_action_receive_time'][row, index] - ingress * 1e-9
                if not (np.isfinite(age) and age >= -1e-6
                        and np.isclose(age, expected_age, atol=1e-6, rtol=0)):
                    raise ValueError('Invalid source latency')
                key = (session, seq)
                identity = (key, ingress, completed, payload, clock)
                old = previous.get(side)
                if old is not None and old[0][0] == session:
                    if seq < old[0][1]:
                        raise ValueError('Source sequence moved backwards')
                    if key == old[0]:
                        if identity != old:
                            raise ValueError('Reused source changed its archived input or result')
                        counts[side]['reused'] += 1
                previous[side] = identity
                counts[side]['valid'] += 1
                counts[side]['max_receive_age_s'] = max(counts[side]['max_receive_age_s'], age)
    return dict(frames=frames, sides=counts)
