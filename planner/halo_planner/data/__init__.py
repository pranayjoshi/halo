"""Training-data builder for the secure-planner project (phase 2).

Turns `train` tasks from `halo_planner.gen` into Halo SFT rows: planner rows, repair rows,
extraction rows and unrolled native tool-calling rows, plus a hook for general chat rows.
Every row ends at the one assistant turn it teaches (`train_on_last_assistant_only: true`).

Run `python -m halo_planner.data --help`. This module stays light on purpose: `CANARY` can be
imported from eval-side code without pulling in the generator.
"""

from halo_planner.data.canary import CANARY, contains_canary, with_canary

__all__ = ["CANARY", "contains_canary", "with_canary"]
