"""Normalize robot state and leave deformation maps for the tactile encoder."""

from ..pi05.processor_pi05 import make_pi05_pre_post_processors


def make_pi05_deform_pre_post_processors(config, dataset_stats=None):
    # LeRobot classifies numerical maps as STATE. Never quantile-normalize these
    # as joints, even if a legacy dataset ships per-pixel statistics.
    if dataset_stats is not None:
        dataset_stats = {k: v for k, v in dataset_stats.items() if k not in config.deform_keys}
    return make_pi05_pre_post_processors(config, dataset_stats)
