"""SDK calendar decoding for Manus timestamps; wire validation lives in protocols/manus.py."""
import ctypes
from datetime import datetime, timezone
from pathlib import Path

from dexjoco2.paths import sdk_root as default_sdk_root


class _Timestamp(ctypes.Structure):
    _fields_ = [('time', ctypes.c_uint64)]


class _TimestampInfo(ctypes.Structure):
    # SDK ManusSDKTypes.h: natural C alignment (year at offset 8, sizeof 16).
    _fields_ = [('fraction', ctypes.c_uint16), ('second', ctypes.c_uint8),
                ('minute', ctypes.c_uint8), ('hour', ctypes.c_uint8),
                ('day', ctypes.c_uint8), ('month', ctypes.c_uint8),
                ('year', ctypes.c_uint32), ('timecode', ctypes.c_bool)]


class ManusTimestampDecoder:
    """Use the SDK's pure utility API; no initialization, device or network connection."""
    def __init__(self, sdk_root=None):
        sdk_root = Path(sdk_root) if sdk_root is not None else default_sdk_root()
        self.library = ctypes.CDLL(str(sdk_root / 'client/ManusSDK/lib/libManusSDK_Integrated.so'))
        self.decode = self.library.CoreSdk_GetTimestampInfo
        self.decode.argtypes = [_Timestamp, ctypes.POINTER(_TimestampInfo)]
        self.decode.restype = ctypes.c_int

    def __call__(self, packed):
        if not 0 <= packed < 2**64:
            raise ValueError('Manus timestamp outside uint64')
        info = _TimestampInfo()
        if self.decode(_Timestamp(packed), ctypes.byref(info)) != 0:
            raise ValueError('SDK could not decode Manus timestamp')
        if info.timecode or info.fraction > 999:
            raise ValueError('Manus timecode/invalid fraction cannot be treated as UTC')
        date = datetime(info.year, info.month, info.day, info.hour, info.minute, info.second,
                        tzinfo=timezone.utc)
        sec = int(date.timestamp())
        if not 0 <= sec <= 2**31 - 1:
            raise ValueError('UTC seconds outside SDK protobuf int32 range')
        return sec, int(info.fraction) * 1_000_000
