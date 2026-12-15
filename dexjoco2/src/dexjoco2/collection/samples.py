"""Collection-only wall clocks, hardware provenance and haptic publication fields."""
import time
import numpy as np

from dexjoco2.control.actions import SIDES
from dexjoco2.data.samples import pack_observation


def pack_sample(task, session, *, timestamp, haptic=None, debug=False):
    """Freeze-ready observation before the next action, with prior-control diagnostics."""
    fields = pack_observation(task, session, timestamp=timestamp, debug=debug)
    if debug:
        fields['observation_pack_time'] = np.float64(time.monotonic())
    # Preserve requested normal loads and separately the exact last wire frame.
    if haptic:
        sent, sent_time, sequence = haptic.snapshot()
        fields.update(haptic_force_published=sent, haptic_publish_time=np.float64(sent_time))
        if debug:
            fields.update(haptic_frame_id=np.int64(sequence),
                          haptic_subscribers=np.int64(haptic.subscribers))
    return fields


def pack_action_source(session, *, debug=False):
    """Keep research inputs by default and exact wire/transport diagnostics on demand.

    Sources come from accepted optimizer results, never nearest-time pairing.
    Isaac's prefilter request is redundant when its input filter is disabled.
    """
    snapshot = session.applied_snapshot
    fields = dict(glove_node_pose=np.full((2, 25, 7), np.nan, dtype=np.float64),
                  glove_node_pose_valid=np.zeros(2, dtype=np.bool_),
                  hand_source_stamp=np.full((2, 2), -1, dtype=np.int64))
    names = dict(seq='source_seq', ingress_ns='ingress_ns',
                 completed_ns='completed_ns', published_ns='published_ns')
    if debug:
        from dexjoco2.protocols.manus import MAX_RAW_BYTES
        fields.update(hand_source_session=np.zeros((2, 16), dtype=np.uint8),
                      hand_source_clock=np.zeros((2, 16), dtype=np.uint8),
                      hand_source_raw_bytes=np.zeros((2, MAX_RAW_BYTES), dtype=np.uint8),
                      hand_source_raw_size=np.zeros(2, dtype=np.int64),
                      hand_source_age=np.full(2, np.nan, dtype=np.float64),
                      hand_action_receive_time=np.full(2, np.nan, dtype=np.float64),
                      hand_action_header_stamp=np.full(2, np.nan, dtype=np.float64))
        for name in names:
            fields['hand_source_' + name] = np.full(2, -1, dtype=np.int64)
    for index, side in enumerate(SIDES):
        action = (snapshot.hands or {}).get(side)
        source = action.source if action is not None and not action.error else None
        if source is None:
            continue
        fields['glove_node_pose'][index] = source.poses
        fields['glove_node_pose_valid'][index] = True
        fields['hand_source_stamp'][index] = source.stamp
        if debug:
            for name, attribute in names.items():
                fields['hand_source_' + name][index] = getattr(source, attribute)
            fields['hand_source_session'][index] = np.frombuffer(source.session_id, dtype=np.uint8)
            fields['hand_source_clock'][index] = np.frombuffer(source.clock_id, dtype=np.uint8)
            fields['hand_source_age'][index] = action.receive_time - source.input_time
            fields['hand_action_receive_time'][index] = action.receive_time
            fields['hand_action_header_stamp'][index] = action.header_stamp
            raw = np.frombuffer(source.raw_payload, dtype=np.uint8)
            if len(raw) > MAX_RAW_BYTES:
                raise RuntimeError('Hand source payload exceeds archive capacity')
            fields['hand_source_raw_size'][index] = len(raw)
            fields['hand_source_raw_bytes'][index, :len(raw)] = raw
    vive = session.applied_vive
    fields['vive_receive_time'] = np.float64(vive.receive_time)
    fields['vive_pose'] = np.stack([vive.poses.get(s, np.full((4, 4), np.nan)) for s in SIDES]).astype(np.float64)
    if session.input_filter.config.mode != 'none':
        if session.raw_action is None:
            raise RuntimeError('Filtered action is missing its prefilter request')
        fields['teleop_prefilter_action'] = session.raw_action.copy()
    return fields
