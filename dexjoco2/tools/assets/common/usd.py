"""Standalone USD bootstrap for asset tools and integration checks."""
import os
from pathlib import Path
import sys


def activate_usd():
    """Use installed Isaac USD bindings, without launching Kit or PhysX."""
    runtime = Path(sys.prefix) / f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/isaacsim'
    bindings = sorted((runtime / 'extscache').glob('omni.usd.libs-*/pxr'))
    if len(bindings) != 1:
        raise RuntimeError('Expected one installed Isaac USD binding package')
    binding = bindings[0].parent
    libraries = [str(binding / 'bin'), str(runtime / 'kit'), str(Path(sys.prefix) / 'lib')]
    current = os.environ.get('LD_LIBRARY_PATH', '').split(':')
    if not all(path in current for path in libraries):
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = ':'.join(libraries + [path for path in current if path])
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    sys.path.insert(0, str(binding))
    from pxr import Ar
    Ar.DefaultResolver.SetDefaultSearchPath([str(runtime / 'kit/mdl/core/Base'),
                                           str(runtime / 'kit/mdl/core'), str(runtime / 'kit/mdl')])
