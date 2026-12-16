"""Use the recorded task schema for the fixture."""
import json
from unittest.mock import patch

from tools.training.common.sim import dexjoco_env, sim_worker
from dexjoco2.data.episode_reader import ReplayEpisode, episode_paths
from dexjoco2.data.schema import task_field


def read_fixture(name, directory):
    path, = episode_paths(directory)
    metadata = json.loads((path.parent / "metadata.json").read_text())
    fields = {key: task_field(spec["dtype"], tuple(spec["shape"]), units=spec.get("units"))
              for key, spec in metadata["features"].items() if spec["path"].startswith("data/task/")}
    return ReplayEpisode(path, name, task_fields=fields, comparison_fields=metadata["replay_comparison_fields"])


if __name__ == "__main__":
    with patch.object(dexjoco_env, "read_episode", read_fixture):
        sim_worker.main()
