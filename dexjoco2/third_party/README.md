# Manus and Sharpa SDK

Live collection requires a licensed Manus/Sharpa SDK 1.2.0 and matching left and right
`.mcal` files. Supply both locally. See the vendor's `License` and `NOTICE.txt`.
Offline reading and replay do not require this SDK.

Keep the vendor tree intact at `third_party/sharpa-manus-sdk-1.2.0/` or set `sdk_root`
in `teleop.local.toml`. Follow the [installation guide](../docs/installation.md#teleoperation-hardware).

| Component | Environment and inputs |
| --- | --- |
| Manus client | `dexjoco2`, Python 3.11. The launcher runs the Integrated client under a PTY from the SDK's `client/` directory with the device calibrations. |
| Retargeting worker | `sharpa_retarget`, Python 3.10. Install `./src` into that environment. The launcher passes the SDK's `retargeting_alg_release_V5.0/include` to `--include-dir`. |

The client build applies the [UTC timestamp fix](manus_timestamp_fix/manus_utc.hpp)
in `outputs/sdk_build/manus_utc/` without editing the vendor source. It requires
real SDK static libraries. Run `python scripts/teleop/start_manus.py --build-only`
to check the build.

The [project services](../docs/collection.md#manual-input-services) preserve input
timestamps and associate retargeted requests with their source packets. The worker
does not drive a physical hand. A missing hand can produce placeholder values.
Check the input validity before interpreting a zero request.
