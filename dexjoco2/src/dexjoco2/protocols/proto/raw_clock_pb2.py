# Generated from raw_clock.proto by tools/teleop/generate_manus_proto.py.
# Reflection supports the SDK and Isaac protobuf versions.
from google.protobuf import descriptor_pool, message, reflection

descriptor_pool.Default().AddSerializedFile(b'\n\x0fraw_clock.proto\x12\x0fdexjoco2.teleop"`\n\x0eRawClockFields\x12\'\n\x0fmanus_timestamp\x18d \x01(\x04R\x0emanusTimestamp\x12%\n\x0estamp_encoding\x18e \x01(\rR\rstampEncodingb\x06proto3')
DESCRIPTOR = descriptor_pool.Default().FindFileByName('raw_clock.proto')

for _name, _descriptor in DESCRIPTOR.message_types_by_name.items():
    globals()[_name] = reflection.GeneratedProtocolMessageType(
        _name, (message.Message,), {'DESCRIPTOR': _descriptor, '__module__': __name__})
