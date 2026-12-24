"""Check complete tactile histories, then hold. Enable both tactile streams."""

from dexjoco2_common.leaderboard import Policy, serve


class TactilePolicy(Policy):
    def predict(self, obs):
        for name, samples in (("finger_wrench", obs.finger_wrench), ("deform_map", obs.deform_map)):
            if samples is None:
                raise ValueError(f"Enable {name}")
            # Each stream has its own clock. Discard reset padding before using a history.
            valid = obs.sample_valid[name]
            history = samples[valid]
            fresh = obs.fresh[name][valid]
            assert history.shape[:3] == fresh.shape and len(history) > 0
        return obs.state


if __name__ == "__main__":
    serve(TactilePolicy)
