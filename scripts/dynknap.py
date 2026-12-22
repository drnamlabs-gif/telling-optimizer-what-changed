# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Loads the pre-drawn change schedule of each run (data/schedules.json).
import json, os
_S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "schedules.json")))


def make_schedule(n_changes, n_items, seed):
    """Schedule of run `seed - 1` (runs are seeded 0..29; the schedule stream uses seed + 1)."""
    return _S[str(seed - 1)][:n_changes]
