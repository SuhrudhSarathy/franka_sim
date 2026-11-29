"""Evaluate a policy on the franka_sim benchmark suite. Thin wrapper around ``franka_sim.evaluate``
(also runnable as ``python -m franka_sim.evaluate`` from any env with franka_sim installed); see
that module for the options:

    uv run python scripts/evaluate.py --policy scripted
    uv run python scripts/evaluate.py --policy my_pkg.policies:make --policy-kwargs '{"ckpt": "run1"}'
"""

from franka_sim.evaluate import main

if __name__ == "__main__":
    main()
