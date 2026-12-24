"""Return a sequence starting at the observation step. Async skips expired rows."""

from dexjoco2_common.leaderboard import Policy, serve


class ChunkPolicy(Policy):
    def predict(self, obs):
        return [obs.state] * 30


if __name__ == "__main__":
    serve(ChunkPolicy)
