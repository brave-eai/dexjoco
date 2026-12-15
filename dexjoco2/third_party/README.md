# Manus and Sharpa SDK

For live collection with **Manus Metaglove Pro Haptics**, use Sharpa's
[v1.2.0 release](https://github.com/sharpa-robotics/sharpa-manus-sdk/releases/tag/v1.2.0).
Download the attached `sharpa-manus-sdk-manus-pro-haptics.zip`. The default branch
and the automatically generated source archives are unsuitable for this setup.
Non-haptic gloves are outside this integration. Simulation, replay and the public
dataset tools work without this SDK.

Follow the [installation guide](../docs/installation.md#teleoperation-hardware)
to verify the ZIP, install the worker and calibrate each glove. Keep the extracted
SDK, its libraries and personal calibrations local. See the vendor's `License`
and `NOTICE.txt` in the archive.

The v1.2.0 ZIP uses `retargeting_alg_release_V5.0/` even though its
`include/VERSION.json` reports `V4.0`. Verify the ZIP checksum in the
installation guide and keep the original directory layout.

| Component | Environment and inputs |
| --- | --- |
| Manus client | `dexjoco2`, Python 3.11. The launcher runs the Integrated client under a PTY from the SDK's `client/` directory with the device calibrations. |
| Retargeting worker | `sharpa_retarget`, Python 3.10. Install `./src` into that environment. The launcher passes the SDK's `retargeting_alg_release_V5.0/include` to `--include-dir`. |

The client build checks the original client source hash and applies the
[UTC timestamp fix](manus_timestamp_fix/manus_utc.hpp) to a temporary copy.
The executable is cached in `outputs/sdk_build/manus_utc/`. No vendor build step
or prebuilt client is required. The collector reads the SDK's hand schema with
its bundled `protoc` and creates Python messages in memory. The worker uses the
SDK's own Python 3.10 bindings.

The [project services](../docs/collection.md#manual-input-services) preserve input
timestamps and associate retargeted requests with their source packets. The worker
does not drive a physical hand. A missing hand can produce placeholder values.
Check the input validity before interpreting a zero request.
