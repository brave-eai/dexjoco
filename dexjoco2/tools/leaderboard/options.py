"""Common deformation map options for leaderboard evaluation and performance probes."""

from dexjoco2_common.leaderboard.bundle import RULES


def add_deform_arguments(parser):
    rates = RULES["tactile_hz"]["deform_map"]
    parser.add_argument("--deform-map", nargs="?", const=str(RULES["tactile_default_hz"]),
                        choices=[*map(str, rates), "tacmap", "mm"],
                        help="Enable deformation maps at this rate in Hz (default 30)")
    parser.add_argument("--deform-format", choices=("tacmap", "mm"),
                        help="LeRobot uint8 gray levels (default) or Raw float32 millimetres")
    parser.add_argument("--compress-deform", action="store_true", help="Use lossless LZ4 for both map transfers")


def deform_settings(parser, args):
    if args.deform_map is None:
        if args.deform_format or args.compress_deform:
            parser.error("--deform-format and --compress-deform require --deform-map")
        return None, None
    # Preserve the original 30 Hz shorthand while allowing either format at every rate.
    selection = args.deform_format
    if args.deform_map in ("mm", "tacmap"):
        if selection and selection != args.deform_map:
            parser.error("Conflicting --deform-map and --deform-format choices")
        selection = args.deform_map
        rate = RULES["tactile_default_hz"]
    else:
        rate = int(args.deform_map)
    encoding = "mm" if selection == "mm" else RULES["deform_default_encoding"]
    return rate, dict(encoding=encoding, compression="lz4" if args.compress_deform else "none")
