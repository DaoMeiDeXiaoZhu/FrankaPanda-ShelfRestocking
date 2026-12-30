"""Deterministic 1,440-row scene schedule and its 120-row pilot. No simulator imports."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from random import Random

from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PLAN = HERE / "采样计划_1440.csv"
MASTER_SEED = 202612301440
SKUS = tuple(range(6))
REGIONS = ("neg_near", "neg_far", "pos_near", "pos_far")
LIST_FIELDS = ("combo_indices", "lying_indices", "prefilled_indices", "order")
PILOT_IDS = (*range(112), *range(728, 736))


def pilot_rows(rows=None):
    """The first 112 distinct labels plus 8 more single-item poses, in plan-ID order."""
    if rows is None:
        rows = read_plan()
    if len(rows) != 1440 or any(rows[i]["plan_id"] != i for i in PILOT_IDS):
        raise ValueError("Expected the 1,440-row schedule in plan-ID order")
    return [rows[i] for i in PILOT_IDS]


def complement(s, t):
    return tuple(i for i in s if i not in t)


def paired_labels(s):
    """One representative of each upright/fallen complement pair for subset s."""
    return [t for n in range(len(s)//2 + 1) for t in combinations(s, n)
            if n * 2 < len(s) or t < complement(s, t)]


def pilot_subsets(k):
    # Opposite subset sizes are complements; K=3 itself consists of 5 such pairs.
    # This produces 35 targets of each posture per SKU across the pilot.
    if k == 1:
        return [(i,) for i in (*SKUS, 0, 1, 2, 3)]
    if k == 2:
        skip = {(0, 4), (0, 1), (1, 2), (2, 3), (3, 5)}
        return [s for s in combinations(SKUS, 2) if s not in skip]
    if k == 3:
        return [u for s in list(combinations(SKUS, 3))[:5] for u in (s, complement(SKUS, s))]
    if k < 6:
        return [complement(SKUS, s) for s in pilot_subsets(6-k)]
    return [SKUS]*10


def allocate(k, rng):
    pool = []
    for s in combinations(SKUS, k):
        choices = paired_labels(s)
        rng.shuffle(choices)
        # Remainders first cover the less frequent all-up/all-down, then near-extreme labels.
        choices.sort(key=len)
        copies, extra = divmod(120 // comb(6, k), len(choices))
        pool += [(s, t) for t in choices * copies + choices[:extra]]
    pilot = []
    bins = {1: [0]*10, 2: [0]*6 + [1]*4, 3: [0]*5 + [1]*5,
            4: [0]*4 + [1]*4 + [2]*2, 5: [0]*2 + [1]*4 + [2]*4,
            6: [0] + [1]*3 + [2]*4 + [3]*2}
    rng.shuffle(pool)
    for s, n in zip(pilot_subsets(k), bins[k], strict=True):
        label = next(x for x in pool if x[0] == s and len(x[1]) == n
                     and (k == 1 or x not in pilot))
        pilot.append(label)
        pool.remove(label)
    return pilot, pool


def assign_anchors(pairs, k, pilot):
    # Both complementary scenes use the same SKU, once upright and once fallen.
    fewer = {(2*k+2) % 6, (2*k+3) % 6}
    demand = [i for i in SKUS for _ in range((2-(i in fewer)) if pilot else (18+(i in fewer)))]
    cost = [[int(i not in s) for i in demand] for s, _ in pairs]
    rows, cols = linear_sum_assignment(cost)
    if len(cols) != len(pairs) or any(cost[r][c] for r, c in zip(rows, cols)):
        raise ValueError(f"Anchor quota infeasible for K={k}, pilot={pilot}")
    return [demand[j] for j in cols]


def spatial_bins(k, sku, fallen, rng):
    # Each (SKU, posture) gets all 16 combinations plus one balanced permutation.
    shift = (2*sku + int(fallen) + k) % 4
    bins = list(product(REGIONS, range(4))) + [(reg, i ^ shift) for i, reg in enumerate(REGIONS)]
    rng.shuffle(bins)
    return bins


def generate():
    rng = Random(MASTER_SEED)
    pilot, core, more, pilot_extra = [], [], [], []
    used = set()
    for k in range(1, 7):
        bins = {a: spatial_bins(k, *a, rng) for a in product(SKUS, (False, True))}
        for is_pilot, pairs in zip((True, False), allocate(k, rng)):
            # 20 pilot or 220 remaining scenes. Preserve spatial and density marginals.
            side = len(pairs)//2
            goals = (["single"]*(4*side) if k == 1 else
                     ["dense"]*side + ["free"]*(2*side) + ["wide"]*side)
            rng.shuffle(goals)
            anchors = assign_anchors(pairs, k, is_pilot)
            if is_pilot:
                spatial = list(product(REGIONS, range(4))) + [(r, i ^ (k % 4)) for i, r in enumerate(REGIONS)]
                for _ in range(100):
                    rng.shuffle(spatial)
                    slots = defaultdict(list)
                    draw = iter(spatial)
                    for (s, t), a in zip(pairs, anchors, strict=True):
                        for z in (t, complement(s, t)):
                            slots[a, a in z].append(next(draw))
                    if all(len(v) == len(set(v)) for v in slots.values()):
                        break
                else:
                    raise RuntimeError("Pilot spatial balance infeasible")
            for (s, t), a in zip(pairs, anchors, strict=True):
                idle = complement(SKUS, s)
                pre = [i for i in idle if rng.getrandbits(1)]
                for z in (t, complement(s, t)):
                    key = a, a in z
                    if is_pilot:
                        region, yaw = slots[key].pop()
                        bins[key].remove((region, yaw))
                    else:
                        region, yaw = bins[key].pop()
                    row = dict(k_drinks=k, combo_indices=list(s), n_lying=len(z),
                               lying_indices=list(z), prefilled_indices=pre,
                               order=list(complement(s, z) + z), anchor=a,
                               region=region, yaw_bin=yaw, clearance_goal=goals.pop())
                    pre = list(complement(idle, pre))
                    if (s, z) in used:
                        (pilot_extra if is_pilot else more).append(row)
                    else:
                        (pilot if is_pilot else core).append(row)
                    used.add((s, z))
    for part in (pilot, core, pilot_extra, more):
        rng.shuffle(part)
    plan = pilot + core + pilot_extra + more
    seeds = rng.sample(range(1_000_000_000, 1_200_000_000), len(plan))
    return [dict(plan_id=i, seed=s, **row) for i, (row, s) in enumerate(zip(plan, seeds))]


def historical_seeds():
    data = HERE / "historical_seeds.json"
    tests = PROJECT / "04_训练结果/六商品模型精度_20261230"
    old = json.loads(data.read_text())
    if len(old) != 10800:
        raise ValueError("Unexpected historical manifest size")
    for group, total in (("validation", 334), ("holdout", 255)):
        pairs = [json.loads((tests / f"{group}_{v}/plan.json").read_text())["items"]
                 for v in ("v1", "v2")]
        if pairs[0] != pairs[1] or len(pairs[0]) != total:
            raise ValueError(f"Unexpected historical evaluation plan for {group}")
        old.extend(case["seed"] for case in pairs[0])
    return set(old)


def check(rows):
    assert len(rows) == 1440 and [r["plan_id"] for r in rows] == list(range(1440))
    seeds = {r["seed"] for r in rows}
    assert len(seeds) == 1440 and seeds.isdisjoint(historical_seeds())
    assert seeds.isdisjoint({r["seed"] for r in read_plan(HERE / "采样计划_1200.csv")})
    for row in rows:
        s, t, p, order = (tuple(row[key]) for key in LIST_FIELDS)
        assert all(tuple(sorted(set(x))) == x and set(x) <= set(SKUS) for x in (s, t, p))
        assert row["k_drinks"] == len(s) and row["n_lying"] == len(t)
        assert set(t) <= set(s) and set(p).isdisjoint(s) and order == complement(s, t) + t
        assert row["anchor"] in s and row["region"] in REGIONS and row["yaw_bin"] in range(4)

    def fine(r):
        return tuple(r["combo_indices"]), tuple(r["lying_indices"])

    # Exhaustively compare to all non-empty ternary product states, not just a total.
    expected = {(tuple(i for i in SKUS if state[i]), tuple(i for i in SKUS if state[i] == 2))
                for state in product(range(3), repeat=6) if any(state)}
    assert set(map(fine, rows[:728])) == expected
    assert set(map(fine, pilot_rows(rows))).isdisjoint(set(map(fine, rows[112:728])))
    assert len({(tuple(r["combo_indices"]), r["n_lying"]) for r in rows}) == 255
    assert len({tuple(r["combo_indices"]) for r in rows}) == 63
    for sample, n in ((rows, 240), (pilot_rows(rows), 20)):
        seen = Counter((i, i in r["lying_indices"]) for r in sample for i in r["combo_indices"])
        pre = Counter(i for r in sample for i in r["prefilled_indices"])
        anchors = Counter((r["anchor"], r["anchor"] in r["lying_indices"]) for r in sample)
        assert len(seen) == len(anchors) == 12 and len(pre) == 6
        assert set(seen.values()) == {7*n//4} and set(pre.values()) == {5*n//4}
        assert set(anchors.values()) == {n//2}
        spatial = Counter((r["region"], r["yaw_bin"]) for r in sample)
        assert len(spatial) == 16 and max(spatial.values()) - min(spatial.values()) <= 1
        for k in range(1, 7):
            block = [r for r in sample if r["k_drinks"] == k]
            counts = Counter(map(fine, block))
            assert len(block) == n and len(counts) == min(n, comb(6,k)*2**k)
            assert max(counts.values()) - min(counts.values()) <= 1
            assert set(r["n_lying"] for r in block) == set(range(k+1))
            assert sum(r["n_lying"] for r in block) == k*n//2
            assert sum(len(r["prefilled_indices"]) for r in block) == (6-k)*n//2
            assert set(Counter(r["region"] for r in block).values()) == {n//4}
            assert set(Counter(r["yaw_bin"] for r in block).values()) == {n//4}
            joint = Counter((r["region"], r["yaw_bin"]) for r in block)
            assert len(joint) == 16 and max(joint.values())-min(joint.values()) <= 1
            assert Counter(r["clearance_goal"] for r in block) == (
                {"single": n} if k == 1 else {"dense": n//4, "free": n//2, "wide": n//4})
            if n == 240:
                assert set(Counter(tuple(r["combo_indices"]) for r in block).values()) == {240//comb(6,k)}
                assert set(Counter((i, i in r["lying_indices"]) for r in block
                                   for i in r["combo_indices"]).values()) == {20*k}
            print(f"n={n} K={k} labels={len(counts)} per_label={min(counts.values())}..{max(counts.values())}"
                  f" L={[sum(r['n_lying']==l for r in block) for l in range(k+1)]}")
    for sku, fallen in product(SKUS, (False, True)):
        freq = Counter((r["region"], r["yaw_bin"]) for r in rows
                       if r["anchor"] == sku and (sku in r["lying_indices"]) == fallen)
        assert len(freq) == 16 and set(freq.values()) == {7, 8}
        assert all(sum(freq[r, a] for r in REGIONS) == 30 for a in range(4))
        assert all(sum(freq[r, a] for a in range(4)) == 30 for r in REGIONS)
    print("1,440 planned episodes, 728 labels, 5,040 targets. Pilot: 120 episodes, 420 targets.")


def read_plan(path=PLAN):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return [{k: v if k in ("region", "clearance_goal") else json.loads(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", type=Path, help="Generate a new plan CSV. Never overwrite existing files.")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without -O to enable quota checks.")
    rows = generate() if args.write else read_plan()
    check(rows)
    if args.write:
        with args.write.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
