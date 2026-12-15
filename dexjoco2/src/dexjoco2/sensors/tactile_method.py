"""Shared tactile algorithm selection for tasks, collection and replay."""

TACTILE_METHODS = ('tacmap_li', 'tacmap')
DEFAULT_TACTILE_METHOD = 'tacmap_li'


def validate_tactile_method(method):
    if method not in TACTILE_METHODS:
        raise ValueError(f'tactile_method must be one of {TACTILE_METHODS}, got {method!r}')
    return method


def add_tactile_method_argument(parser):
    parser.add_argument('--tactile-method', choices=TACTILE_METHODS, default=DEFAULT_TACTILE_METHOD,
                        help='Depth algorithm: Local-Interval TacMap (TacMap-LI, default), or original TacMap CPD.')
