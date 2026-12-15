#!/usr/bin/env python3
"""Build/cache the UTC-corrected SDK client, then exec it in its calibration directory.

No vendor source or binary is overwritten. --build-only does not contact hardware.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
from dexjoco2.paths import sdk_root, output_root
FIX = ROOT / 'third_party/manus_timestamp_fix'
OLD = '''\tManusTimestamp t_Timestamp = p_SkeletonStreamInfo->publishTime;
\tconst uint64_t timestamp = t_Timestamp.time;
\tconst uint64_t sec = timestamp / 1000000000;
\tconst uint64_t nanosec = timestamp % 1000000000;'''
NEW = '''\tif (!dexjoco2::set_mocap_timestamp(mocap_keypoints_msg, p_SkeletonStreamInfo->publishTime))
\t{
\t\tClientLog::error("Invalid Manus UTC timestamp; raw frame dropped");
\t\treturn;
\t}'''
OLD_STAMP = '''\tproto::Stamp* stamp_msg = header_msg->mutable_stamp();
\tstamp_msg->set_sec(static_cast<int32_t>(sec));
\tstamp_msg->set_nanosec(static_cast<int32_t>(nanosec));'''


def patched_source(source):
    if source.count(OLD) != 1 or source.count(OLD_STAMP) != 1:
        raise ValueError('Unsupported SDK client source: expected the SDK 1.2.0 timestamp block')
    return '#include "manus_utc.hpp"\n' + source.replace(OLD, NEW).replace(OLD_STAMP, '')


def eigen_includes():
    """Use the selected Eigen installation for the vendor client build."""
    include = os.environ.get('EIGEN3_INCLUDE_DIR')
    if include:
        directory = Path(include).expanduser().resolve()
        if not (directory / 'Eigen/Core').is_file():
            raise ValueError('EIGEN3_INCLUDE_DIR must point to the directory containing Eigen/Core')
        return [f'-I{directory}']
    try:
        flags = subprocess.check_output(['pkg-config', '--cflags-only-I', 'eigen3'], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError('Install pkg-config and the Eigen3 development headers, '
                         'or set EIGEN3_INCLUDE_DIR to their include directory.') from exc
    return shlex.split(flags)


def build_client(sdk_root, cache_root=None):
    client = sdk_root.resolve() / 'client'
    proto = client / 'third_party/protobuf/src'
    library = proto / '.libs/libprotobuf.a'
    if not library.is_file():
        raise ValueError(f'A real static protobuf library is required: {library}')
    with library.open('rb') as stream:
        if stream.read(8) != b'!<arch>\n':
            raise ValueError(f'A real static protobuf library is required: {library}')
    compiler = shutil.which('g++')
    if not compiler:
        raise ValueError('g++ is required to build the UTC-corrected Manus client')
    sources = sorted([*client.glob('*.cpp'), *client.glob('*.cc')])
    sdk_sources = [p for p in sources if p.name == 'SharpaManusClient.cpp']
    if len(sdk_sources) != 1:
        raise ValueError('Missing SharpaManusClient.cpp')
    corrected = patched_source(sdk_sources[0].read_text())
    headers = sorted({*client.glob('*.hpp'), *client.glob('*.h'),
                      *(client / 'include').glob('*.h'), *(client / 'ManusSDK/include').glob('*.h')})
    dependencies = [*sources, *headers, library, client / 'ManusSDK/lib/libManusSDK_Integrated.so',
                    FIX / 'manus_utc.hpp', Path(__file__).resolve()]
    digest = hashlib.sha256(str(client).encode())
    for path in dependencies:
        digest.update(str(path).encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    eigen = eigen_includes()
    digest.update(json.dumps(eigen).encode())
    digest.update(subprocess.check_output([compiler, '--version']))
    key = digest.hexdigest()
    cache_root = cache_root or output_root() / 'sdk_build/manus_utc'
    cache_root.mkdir(parents=True, exist_ok=True)
    target_dir = cache_root / key
    executable = target_dir / 'SharpaManusClient.out'
    with (cache_root / '.build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if executable.is_file():
            manifest = json.loads((target_dir / 'build.json').read_text())
            actual = hashlib.sha256(executable.read_bytes()).hexdigest()
            if actual != manifest['binary_sha256']:
                raise ValueError('Cached Manus binary changed; remove its cache directory and rebuild')
            return executable
        print('Building Manus client with UTC timestamps (first launch only)...', flush=True)
        with tempfile.TemporaryDirectory(prefix='build-', dir=cache_root) as directory:
            temporary = Path(directory)
            patched = temporary / 'SharpaManusClient.cpp'
            patched.write_text(corrected)
            includes = [f'-I{FIX}', f'-I{client}', f'-I{client / "ManusSDK/include"}',
                        f'-I{proto}', *eigen]
            objects = []
            for source in sources:
                obj = temporary / (source.name + '.o')
                # SDK ClientLogging.hpp uses fixed-width types without including cstdint.
                subprocess.run([compiler, '-std=c++17', '-g', '-include', 'cstdint', *includes, '-c',
                                str(patched if source.name == patched.name else source), '-o', str(obj)], check=True)
                objects.append(str(obj))
            binary = temporary / executable.name
            sdk_lib = client / 'ManusSDK/lib'
            subprocess.run([compiler, *objects, str(library), f'-L{sdk_lib}', '-lManusSDK_Integrated',
                            '-lncurses', '-lzmq', '-pthread', f'-Wl,-rpath,{sdk_lib}', '-o', str(binary)], check=True)
            manifest = dict(fix='manus_utc_ms_v1', source_sdk=str(sdk_root.resolve()),
                            dependency_sha256=key, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
            (temporary / 'build.json').write_text(json.dumps(manifest, indent=2) + '\n')
            # Publish only a complete build. The lock serializes competing launchers.
            for obj in objects:
                Path(obj).unlink()
            os.replace(temporary, target_dir)
    return executable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk-root', type=Path, default=sdk_root())
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    try:
        executable = build_client(args.sdk_root)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Manus client build failed: {exc}\n')
    print(f'MANUS_TIMESTAMP_ENCODING unix_utc_ms_v1 client={executable}', flush=True)
    if not args.build_only:
        os.chdir(args.sdk_root.resolve() / 'client')
        os.execv(str(executable), [str(executable)])


if __name__ == '__main__':
    main()
