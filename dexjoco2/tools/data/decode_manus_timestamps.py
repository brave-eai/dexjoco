#!/usr/bin/env python3
"""Export corrected timestamps from archived raw Manus packets; never rewrite episodes."""
import argparse
from pathlib import Path

import numpy as np



def decode_recorded_stamp(payload, pb, decoder):
    """Offline conversion only; production readers accept UTC packets exclusively."""
    from dexjoco2.protocols.proto import raw_clock_pb2
    from dexjoco2.protocols.manus import UTC_ENCODING, wire_clock
    raw = pb.MocapKeypoints.FromString(payload)
    stamp = raw.header.stamp.sec, raw.header.stamp.nanosec
    if stamp[0] < 0 or not 0 <= stamp[1] < 1_000_000_000:
        raise ValueError('Invalid archived Manus header')
    fields = raw_clock_pb2.RawClockFields.FromString(payload)
    if fields.stamp_encoding == 0 and not fields.manus_timestamp:
        # SDK 1.2.0 incorrectly divided its compressed uint64 by 1e9.
        packed = stamp[0] * 1_000_000_000 + stamp[1]
    else:
        _, packed = wire_clock(payload, stamp)
    decoded = decoder(packed)
    if fields.stamp_encoding == UTC_ENCODING and decoded != stamp:
        raise ValueError('UTC header disagrees with original Manus timestamp')
    return decoded, packed


def decode_episode(path, sdk_root=None):
    import zarr
    from dexjoco2.protocols.manus import load_proto
    from dexjoco2.teleop.manus_timestamp import ManusTimestampDecoder
    path = Path(path)
    if path.name != 'episode.zarr':
        path = path / 'episode.zarr'
    # Deliberately bypass the current episode schema for this offline tool.
    root = zarr.open_group(str(path), mode='r')
    if 'diagnostics/device/hand_source_raw_bytes' not in root:
        raise ValueError('Original Manus packets require collection with --debug')
    fields = root['diagnostics/device']
    valid = root['data/teleop/glove_node_pose_valid'][:]
    stamps = np.full((*valid.shape, 2), -1, dtype=np.int64)
    packed = np.zeros(valid.shape, dtype=np.uint64)
    decoder, pb = ManusTimestampDecoder(sdk_root), load_proto(sdk_root)
    for start in range(0, len(valid), 32):
        packets = fields['hand_source_raw_bytes'][start:start + 32]
        sizes = fields['hand_source_raw_size'][start:start + 32]
        for i, side in np.argwhere(valid[start:start + 32]):
            payload = bytes(packets[i, side, :int(sizes[i, side])])
            stamps[start+i, side], packed[start+i, side] = decode_recorded_stamp(payload, pb, decoder)
    return dict(utc_stamp=stamps, manus_timestamp=packed, valid=valid,
                source_session=fields['hand_source_session'][:], source_seq=fields['hand_source_seq'][:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New .npz file outside the source episode')
    parser.add_argument('--sdk-root', type=Path)
    args = parser.parse_args()
    source = args.input.resolve()
    if source.name == 'episode.zarr':
        source = source.parent
    output = args.out.resolve()
    if output.suffix != '.npz' or output.is_relative_to(source):
        parser.error('--out must be a .npz file outside the source episode')
    values = decode_episode(args.input, args.sdk_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream, **values)
    print(f'MANUS_TIMESTAMP_EXPORT valid={int(values["valid"].sum())} path={output}')


if __name__ == '__main__':
    main()
