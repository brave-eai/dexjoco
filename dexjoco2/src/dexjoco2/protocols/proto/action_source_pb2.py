# Generated from action_source.proto by tools/teleop/generate_manus_proto.py.
# Reflection supports the SDK and Isaac protobuf versions.
from google.protobuf import descriptor_pool, message, reflection

descriptor_pool.Default().AddSerializedFile(b'\n\x13action_source.proto\x12\x0fdexjoco2.teleop"S\n\x12ActionSourceFields\x12=\n\nprovenance\x18d \x01(\x0b2\x1d.dexjoco2.teleop.ActionSourceR\nprovenance"\x8c\x02\n\x0cActionSource\x12\x18\n\x07version\x18\x01 \x01(\rR\x07version\x12\x1d\n\nsession_id\x18\x02 \x01(\x0cR\tsessionId\x12\x19\n\x08clock_id\x18\x03 \x01(\x0cR\x07clockId\x12!\n\x0cpublished_ns\x18\x04 \x01(\x03R\x0bpublishedNs\x12!\n\x0cfilter_alpha\x18\x05 \x01(\x01R\x0bfilterAlpha\x121\n\x05right\x18\x06 \x01(\x0b2\x1b.dexjoco2.teleop.HandSourceR\x05right\x12/\n\x04left\x18\x07 \x01(\x0b2\x1b.dexjoco2.teleop.HandSourceR\x04left"\xa9\x01\n\nHandSource\x12\x1d\n\nsource_seq\x18\x01 \x01(\x03R\tsourceSeq\x12\x1d\n\nresult_seq\x18\x02 \x01(\x03R\tresultSeq\x12\x1d\n\ningress_ns\x18\x03 \x01(\x03R\tingressNs\x12!\n\x0ccompleted_ns\x18\x04 \x01(\x03R\x0bcompletedNs\x12\x1b\n\traw_mocap\x18\x05 \x01(\x0cR\x08rawMocapb\x06proto3')
DESCRIPTOR = descriptor_pool.Default().FindFileByName('action_source.proto')

for _name, _descriptor in DESCRIPTOR.message_types_by_name.items():
    globals()[_name] = reflection.GeneratedProtocolMessageType(
        _name, (message.Message,), {'DESCRIPTOR': _descriptor, '__module__': __name__})
