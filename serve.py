"""Serve protocol v1. The evaluator supplies PORT and the model environment."""

import taskbridge
from harness.orchestrator import solve

if __name__ == "__main__":
    taskbridge.run(solve)
