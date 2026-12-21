# Manus and Sharpa SDK

For live collection with **Manus Metaglove Pro Haptics**, use Sharpa's
[v1.2.0 release](https://github.com/sharpa-robotics/sharpa-manus-sdk/releases/tag/v1.2.0).
Choose the release attachment `sharpa-manus-sdk-manus-pro-haptics.zip`.
This setup supports only the Pro Haptics gloves.

Follow the [installation guide](../docs/installation.md#teleoperation-hardware)
to verify the ZIP, set up hand retargeting and calibrate each glove. Keep the extracted
SDK, its libraries and personal calibrations local. See the vendor's `License`
and `NOTICE.txt` in the archive.

The v1.2.0 ZIP uses `retargeting_alg_release_V5.0/` even though its
`include/VERSION.json` reports `V4.0`. Verify the ZIP checksum in the
installation guide and keep the original directory layout.

| Component | Purpose | Conda environment |
| --- | --- | --- |
| Manus client | Reads hand poses using the calibrations in `client/` | `dexjoco2` (Python 3.11) |
| Retargeting worker | Converts those poses to joint targets for the simulated hands | `sharpa_retarget` (Python 3.10) |

Use the [DexJoCo2 launcher](../docs/collection.md#start-collection) or the
[manual commands](../docs/collection.md#manual-input-services) to keep each joint
target aligned with its glove reading. The launcher builds the client with a
[UTC timestamp fix](../src/dexjoco2/teleop/manus_utc.hpp) in `outputs/sdk_build/manus_utc/`.

A missing hand can produce zeros. Check [`glove_node_pose_valid`](../docs/data-format.md#teleoperation-and-diagnostics)
before interpreting the recorded hand poses.
