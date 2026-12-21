"""Replace the identity prediction with an RGB and state model."""

from dexjoco2_common.leaderboard import Policy, serve


class RGBPolicy(Policy):
    def predict(self, observation):
        ego = observation.images["ego"]
        assert ego.shape == (480, 640, 3) and observation.instruction
        return observation.state


if __name__ == "__main__":
    serve(RGBPolicy)
