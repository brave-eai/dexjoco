"""Stream a proposal and an absolute-step revision. Select real_time_async."""

from dexjoco2_common.leaderboard import ActionChunk, Policy, serve


class StreamingPolicy(Policy):
    feedback = True

    def predict(self, obs):
        yield ActionChunk([obs.state] * 4, target_step=obs.step + 1)
        # A more expensive controller could refine the last two targets here.
        yield ActionChunk([obs.state] * 2, target_step=obs.step + 3, revision=1)


if __name__ == "__main__":
    serve(StreamingPolicy)
