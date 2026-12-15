"""Regenerate the checked-in Manus protocol bindings from the unchanged SDK."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'third_party/sharpa-manus-sdk-1.2.0/retargeting_alg_release_V5.0/include/proto_hand/sharpa_hand.proto'
OUTPUT = ROOT / 'src/dexjoco2/protocols/proto'


def generate(source=SOURCE, output=OUTPUT):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(ROOT / 'third_party'):
        raise ValueError('Generated bindings must be outside third_party/')
    if not source.is_file():
        raise FileNotFoundError(source)
    compiler = shutil.which('protoc')
    if not compiler:
        raise RuntimeError('protoc is required to generate Manus bindings')
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([compiler, f'--proto_path={source.parent}', f'--python_out={output}', source.name], check=True)
    return output / 'sharpa_hand_pb2.py'


def generate_extensions(output=OUTPUT):
    """Compile our schemas while retaining bindings usable by both SDK Pythons."""
    from google.protobuf.descriptor_pb2 import FileDescriptorSet

    output = Path(output).resolve()
    if output.is_relative_to(ROOT / 'third_party'):
        raise ValueError('Generated bindings must be outside third_party/')
    compiler = shutil.which('protoc')
    if not compiler:
        raise RuntimeError('protoc is required to generate Manus bindings')
    schemas = ('action_source.proto', 'raw_clock.proto')
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        descriptor = Path(directory) / 'extensions.pb'
        subprocess.run([compiler, f'--proto_path={OUTPUT}',
                        f'--descriptor_set_out={descriptor}', *schemas], check=True)
        compiled = FileDescriptorSet.FromString(descriptor.read_bytes())
    paths = []
    for schema in compiled.file:
        path = output / (Path(schema.name).stem + '_pb2.py')
        path.write_text(
            f'# Generated from {schema.name} by tools/teleop/generate_manus_proto.py.\n'
            '# Reflection supports the SDK and Isaac protobuf versions.\n'
            'from google.protobuf import descriptor_pool, message, reflection\n\n'
            f'descriptor_pool.Default().AddSerializedFile({schema.SerializeToString()!r})\n'
            f'DESCRIPTOR = descriptor_pool.Default().FindFileByName({schema.name!r})\n\n'
            'for _name, _descriptor in DESCRIPTOR.message_types_by_name.items():\n'
            '    globals()[_name] = reflection.GeneratedProtocolMessageType(\n'
            "        _name, (message.Message,), {'DESCRIPTOR': _descriptor, '__module__': __name__})\n")
        paths.append(path)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--extensions-only', action='store_true',
                        help='Regenerate only the project-owned wire extensions')
    args = parser.parse_args()
    if not args.extensions_only:
        print(generate(args.source, args.output))
    for path in generate_extensions(args.output):
        print(path)
