"""Research input conventions and episode-latched teleoperation calibration."""
from dexjoco2.control.actions import SIDES
from dexjoco2.paths import sdk_root
from dexjoco2.robots.panda_sharpa import SLOT_REFERENCE, sha256


def teleop_metadata():
    root = sdk_root()
    files = ('client/SharpaManusClient.cpp', 'client/Calibration_right.mcal',
             'client/Calibration_left.mcal',
             'retargeting_alg_release_V5.0/include/hand_retargeting_optimizer.so',
             'retargeting_alg_release_V5.0/include/hand_kinematic_casadi.so',
             'retargeting_alg_release_V5.0/include/VERSION.json')
    return dict(
        alignment='inputs referenced by accepted action[i]; right,left; no nearest-time matching; absent from final_observation and replay output',
        glove=dict(
            shape=[2, 25, 7], components=['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz'],
            position_units='m', quaternion_order='wxyz',
            node_order=[f'raw_sdk_node_{i}' for i in range(25)], root_index=0,
            topology='SDK raw node array order; anatomical names, node IDs and parent links are not transmitted',
            emission='SDK client emits node[min(j, node_count-1)] for j=0..24; original node_count is not transmitted',
            frame='root-relative SDK poses with fixed Y rotation; not robot/world poses',
            basis_rotation=[[0, 0, -1], [0, 1, 0], [1, 0, 0]],
            position_formula='p_saved = C @ inverse(R_root) @ (p_node - p_root)',
            orientation_formula='R_saved = C @ inverse(R_root) @ R_node @ inverse(C); C = Ry(-pi/2)',
            timestamp_encoding='unix_seconds_nanoseconds', timestamp_resolution_s=.001,
            timestamp='SDK message publishTime in UTC; not guaranteed per-hand physical sample time',
            missing='glove_node_pose_valid=false, all poses NaN, hand_source_stamp=[-1,-1]',
            coverage='only inputs referenced by recorded actions; not the full glove stream; stateful retargeting cannot be exactly recomputed from one input'),
        retargeting=dict(
            model='WAVE', mapping='named SDK joint outputs -> hand_joint_names, ordered by FAAS slot; native radians',
            output_joint_order='metadata.hand_joint_names', output_slot_order='metadata.hand_slot_ids',
            mapping_source=SLOT_REFERENCE, filter_alpha={s: None for s in SIDES},
            filter='SDK output smoothing, separate from teleop_input_filter; alpha=1 disables smoothing; constant per side within this episode',
            configured_sdk_root=str(root),
            configured_sdk_files={name: dict(sha256=sha256(root / name) if (root / name).is_file() else None)
                                  for name in files},
            file_scope='configured local files at episode creation; not proof of files loaded by a separately launched retarget process'),
        vive=dict(
            pose='OpenVR device-to-absolute transform, column vectors, translation in m',
            tracking_origin='sender-selected OpenVR tracking universe; selection not transmitted',
            receive_time='host monotonic seconds; receiver timestamp of accepted snapshot, not tracker hardware time',
            mapping='D = inverse(tracker_start) @ tracker_now; C = wrist_from_tracker_axes; E = eye(4); E[:3,3] = pose_scale * C @ D[:3,3]; E[:3,:3] = C @ D[:3,:3] @ C.T; world_from_wrist = world_from_wrist_start @ E',
            mapping_axes='tracker-local axes correspond to link7 axes at engagement; C = transpose(link7_to_canonical_wrist[:3,:3]) from the live mount changes basis into wrist axes; pure input rotation holds the wrist target origin',
            calibration={}, calibration_time='latched after preparation, before observation[0]',
            filter_frame='Isaac pose filter acts on canonical wrist targets in world coordinates'),
        prefilter_request='teleop_prefilter_action uses the same layout/frame as action; saved only when Isaac input filter is enabled; already SDK-retargeted, not raw hardware',
        debug=dict(
            clocks='hand_source_*_ns and observation_pack_time: same-host monotonic; hand_action_header_stamp: Unix UTC seconds; never subtract UTC and monotonic',
            identity='per side (hand_source_session, hand_source_seq); repetitions reuse one input; sequence gaps allowed',
            payload='hand_source_raw_bytes[:raw_size]: original SDK protobuf, zero padded, max 16384 bytes per side',
            age='hand_action_receive_time - hand_source_ingress_ns*1e-9',
            missing='source integer times/seq=-1, UUID/raw bytes/raw_size=0, floating diagnostics=NaN'))


def capture_mapping(metadata, session):
    """Capture the origins actually used after preparation relatches the trackers."""
    if 'teleop' in metadata:
        metadata['teleop']['vive']['calibration'] = {
            side: session.mappers[side].metadata() for side in session.active_sides}


def record_retarget_filter(metadata, session):
    """Record accepted SDK filter settings once; never mislabel changing settings."""
    if 'teleop' not in metadata:
        return
    alphas = metadata['teleop']['retargeting']['filter_alpha']
    for side, action in (session.applied_snapshot.hands or {}).items():
        if action.error or action.source is None:
            continue
        alpha = float(action.source.filter_alpha)
        if alphas[side] is not None and alphas[side] != alpha:
            raise RuntimeError(f'{side}: SDK filter_alpha changed during recording')
        alphas[side] = alpha
