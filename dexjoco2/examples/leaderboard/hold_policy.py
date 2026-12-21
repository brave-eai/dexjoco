"""Zero-dependency protocol example. Echo the measured hand and wrist pose."""

from dexjoco2_common.leaderboard.service import Hold, serve

if __name__ == "__main__":
    serve(Hold)
