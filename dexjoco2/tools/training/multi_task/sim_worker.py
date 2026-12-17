"""Use the recorded task schema for the fixture."""
import json

from tools.training.common.sim import sim_worker
from dexjoco2.data.episode_reader import ReplayEpisode, episode_paths
from dexjoco2.data.schema import task_field
from dexjoco2.tasks import load_task_config


def read_fixture(name, directory):
    path, = episode_paths(directory)
    metadata = json.loads((path.parent / "metadata.json").read_text())
    fields = {key: task_field(spec["dtype"], tuple(spec["shape"]), units=spec.get("units"))
              for key, spec in metadata["features"].items() if spec["path"].startswith("data/task/")}
    # Published core episodes can omit the comparison list. Match the
    # single-task worker while preserving explicit lists in older recordings.
    comparisons = metadata.get("replay_comparison_fields")
    if comparisons is None:
        comparisons = tuple(load_task_config(name).REPLAY_TOLERANCES)
    return ReplayEpisode(path, name, task_fields=fields, comparison_fields=comparisons)


if __name__ == "__main__":
    sim_worker.main(episode_reader=read_fixture)
