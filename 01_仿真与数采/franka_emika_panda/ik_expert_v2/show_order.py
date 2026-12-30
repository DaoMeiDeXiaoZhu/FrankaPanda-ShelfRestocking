"""Display all 255 coarse configurations first and all 728 exact labels by scene 728."""
from collections import defaultdict

if __package__:
    from .sampling_plan import read_plan
else:
    from sampling_plan import read_plan


def _key(row):
    return tuple(row["combo_indices"]), row["n_lying"]


def _exact(r):
    return tuple(r["combo_indices"]), tuple(r["lying_indices"])


def _spread(rows):
    """Interleave bucket sizes by relative progress, preserving order within K."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["k_drinks"]].append(row)
    timed = [( (i+.5)/len(bucket), k, row)
             for k, bucket in buckets.items() for i, row in enumerate(bucket)]
    return [row for _, _, row in sorted(timed)]


def show_order():
    """Return independent row dicts with a stable, 1-based configuration ID."""
    plan = read_plan()
    groups = defaultdict(list)
    for row in plan:
        groups[_key(row)].append(row)

    # Start with contrasting postures, giving the camera room to see the grips.
    first = []
    for k, lying in ((3, 2), (6, 3), (2, 2), (1, 0), (4, 0), (5, 2), (6, 6)):
        choices = [r for r in plan if r["k_drinks"] == k and r["n_lying"] == lying]
        best = min(choices, key=lambda r: (
            r["clearance_goal"] == "dense", r["clearance_goal"] == "free",
            abs(len(r["prefilled_indices"]) - 1),
            -len(set(r["combo_indices"]) & {0, 2, 4}), r["plan_id"]))
        first.append(best)
        del groups[_key(best)]

    first.extend(_spread([bucket[0] for bucket in groups.values()]))
    ids = {_key(row): i for i, row in enumerate(first, 1)}
    used = {r["plan_id"] for r in first}

    covered = set(map(_exact, first))
    remainder, repeats = [], []
    for row in plan:
        if row["plan_id"] in used:
            continue
        state = _exact(row)
        (repeats if state in covered else remainder).append(row)
        covered.add(state)
    tail = _spread(remainder) + _spread(repeats)
    if len(first) + len(remainder) != 728:
        raise ValueError("Expected 728 distinct labels in the first 728 scenes")
    if len(ids) != 255 or len(used) != 255 or len({r["plan_id"] for r in plan}) != 1440:
        raise ValueError("Expected 1,440 distinct plan IDs and 255 configurations")
    return [dict(row, config_id=ids[_key(row)]) for row in first + tail]
