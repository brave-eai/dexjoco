"""Return a chunk starting at the first available control step."""

from dexjoco2_common.leaderboard import Policy, serve


class ChunkPolicy(Policy):
    def predict(self, obs):
        return [obs.state] * 4


if __name__ == "__main__":
    serve(ChunkPolicy)
