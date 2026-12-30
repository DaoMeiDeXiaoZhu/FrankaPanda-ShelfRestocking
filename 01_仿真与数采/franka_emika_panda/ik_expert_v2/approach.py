"""Local, geometry-only orientation search for the Panda demonstration expert.

Assume a fully open hand descends at fixed orientation and then closes at the
grasp point. All distances are in metres unless a name ends in _mm. This test
does not certify arm reachability, the home transition or the loaded transfer.
"""
import math

import mujoco
import numpy as np


_MIN_GAP = 0.004         # allowance for IK, tracking and settling errors
_CAP = 0.012             # further clearances are equivalent for selection
_STEP = 0.002            # sample both ends of each translation
_PADDED_CAP = _CAP + _STEP / 2


def _boxes(model, scratch, ids):
    """World AABBs of the oriented local collision boxes, only for pruning."""
    local = model.geom_aabb[ids]
    rot = scratch.geom_xmat[ids].reshape(-1, 3, 3)
    centers = scratch.geom_xpos[ids] + np.einsum('nij,nj->ni', rot, local[:, :3])
    halves = np.einsum('nij,nj->ni', np.abs(rot), local[:, 3:])
    return centers, halves


def _open_hand(model, scratch):
    """Express all physical palm/pad geoms and slide displacements in TCP."""
    palm = model.body("hand").id
    joints = {}
    for side in ("left", "right"):
        body = model.body(f"{side}_finger").id
        joint = int(model.body_jntadr[body])
        joints[body] = joint
        scratch.qpos[model.jnt_qposadr[joint]] = model.jnt_range[joint, 1]
    mujoco.mj_fwdPosition(model, scratch)
    site = scratch.site("link_tcp")
    basis = site.xmat.reshape(3, 3)
    parts = []
    for body in (palm, *joints):
        travel = np.zeros(3)
        if body in joints:
            j = joints[body]
            lo, hi = model.jnt_range[j]
            travel = (lo - hi) * (scratch.xaxis[j] @ basis)
        ids = np.flatnonzero((model.geom_bodyid == body)
                             & ((model.geom_contype | model.geom_conaffinity) != 0))
        for g in ids:
            pos = (scratch.geom_xpos[g] - site.xpos) @ basis
            rot = basis.T @ scratch.geom_xmat[g].reshape(3, 3)
            parts.append((int(g), pos, rot, travel))
    return parts


def _sweep(model, scratch, g, start, delta, ids, centers, halves):
    """Signed sampled gap, reduced by half a step for a swept clearance bound.

    For a translation of a rigid object the distance to a fixed obstacle
    cannot decrease faster than the distance travelled. Sampled clearances
    exceeding half the step therefore also exclude contact between samples.
    """
    length = np.linalg.norm(delta)
    n = max(1, math.ceil(length / _STEP))
    half_step = length / (2 * n)
    orient = scratch.geom_xmat[g].reshape(3, 3)
    local = model.geom_aabb[g]
    at_zero = start + orient @ local[:3]
    radii = halves + np.abs(orient) @ local[3:] + _PADDED_CAP
    # Cull the whole swept prism, then just the sample pairs requiring GJK.
    nearby = np.all(np.abs(centers - at_zero - delta/2) <= radii + np.abs(delta)/2, axis=1)
    if not np.any(nearby):
        return _CAP, None
    steps = np.linspace(0., 1., n + 1)[:, None] * delta
    offsets = at_zero + steps[:, None, :] - centers[nearby]
    mask = np.all(np.abs(offsets) <= radii[nearby], axis=-1)
    i, j = np.nonzero(mask)
    best, nearest = _CAP, None
    for shift, other in zip(steps[i], ids[nearby][j]):
        scratch.geom_xpos[g] = start + shift
        gap = mujoco.mj_geomDistance(model, scratch, g, int(other), _PADDED_CAP, None)
        if not math.isfinite(gap):
            raise ArithmeticError("Non-finite distance in approach search")
        lower = gap - half_step
        if lower < best:
            best, nearest = lower, int(other)
    return best, nearest


def _yaw(rotation, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ rotation


def choose_approach(model, data, target_bid, p_grasp, R_nominal, z_above,
                    is_standing, active_bids, *, fixed_yaw=None, half_gap_mm=40.):
    """Choose a fixed top-down yaw against other drinks in the settled scene.

    Pass MuJoCo body IDs, including prefilled stock. Exclude the target from
    obstacle checks because the pads must close onto it. Keep the nominal
    yaw if clear. Otherwise rank yaw offsets by clearance and wrist travel.
    A non-feasible result is diagnostic only. The caller must not execute it.
    This function never changes the supplied model, data or nominal rotation.
    """
    point = np.asarray(p_grasp, dtype=float).reshape(3)
    nominal = np.asarray(R_nominal, dtype=float).reshape(3, 3)
    dz = float(z_above) - point[2]
    if not (np.isfinite(point).all() and np.isfinite(nominal).all()
            and math.isfinite(dz) and dz >= 0):
        raise ValueError("Expected a finite top-down grasp below z_above")
    # A temporary MuJoCo workspace allows distance queries on displaced geoms
    # without writing to the live simulation, even if a candidate is rejected.
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    parts = _open_hand(model, scratch)
    if half_gap_mm != 40.:
        if not 25. <= half_gap_mm < 40.:
            raise ValueError("Invalid pre-shaped gripper width")
        fraction = half_gap_mm / 40.
        parts = [(g, pos + travel * (1. - fraction), rot, travel * fraction)
                 for g, pos, rot, travel in parts]
    obstacles = sorted(set(int(b) for b in active_bids) - {int(target_bid)})
    ids = np.flatnonzero(np.isin(model.geom_bodyid, obstacles)
                         & ((model.geom_contype | model.geom_conaffinity) != 0))
    centers, halves = _boxes(model, scratch, ids)
    above = np.array([0., 0., dz])
    current = data.site("link_tcp").xmat.reshape(3, 3)
    candidates = []

    def evaluate(degrees):
        rotation = _yaw(nominal, degrees)
        best, obstacle, part, phase = _CAP, None, None, None
        for g, local, axes, closing in parts:
            base = point + rotation @ local
            scratch.geom_xmat[g] = (rotation @ axes).ravel()
            paths = [("descend", base + above, -above)]
            if np.any(closing):
                paths.append(("close", base, rotation @ closing))
            for label, start, delta in paths:
                gap, other = _sweep(model, scratch, g, start, delta, ids, centers, halves)
                if gap < best:
                    best, obstacle, part, phase = gap, other, g, label
        turn = math.acos(np.clip((np.trace(current.T @ rotation)-1) / 2, -1., 1.))
        result = dict(yaw_delta_deg=degrees, clearance_mm=round(float(best)*1000, 4),
                      feasible=bool(best >= _MIN_GAP), phase=phase,
                      limiting_body=model.body(model.geom_bodyid[obstacle]).name
                      if obstacle is not None else None,
                      limiting_part=model.body(model.geom_bodyid[part]).name
                      if part is not None else None,
                      wrist_turn_deg=round(math.degrees(turn), 3))
        candidates.append(result)

    evaluate(0)
    if fixed_yaw is not None:
        if not abs(fixed_yaw) <= (90 if is_standing else 6):
            raise ValueError("Grasp yaw outside the original search bounds")
        baseline = candidates.pop()
        evaluate(fixed_yaw)
        best = candidates[0]
        return _yaw(nominal, fixed_yaw), dict(best, nominal_clearance_mm=baseline["clearance_mm"],
            min_clearance_mm=1000*_MIN_GAP, cap_mm=1000*_CAP, candidates=candidates)
    if not candidates[0]["feasible"]:
        # A lying bottle needs TCP X almost parallel to its long axis. A large
        # yaw could clear a neighbour while losing the neck during uprighting.
        offsets = range(5, 91, 5) if is_standing else (2, 4, 6)
        for degrees in offsets:
            evaluate(degrees)
            evaluate(-degrees)

    def rank(row):
        # Once the extra 3 mm of headroom is reached, prefer the closest yaw.
        gap = row["clearance_mm"]
        cost = abs(row["yaw_delta_deg"]) + .15*row["wrist_turn_deg"]
        if row["feasible"]:
            return (0, cost + 5*max(0., 7.-gap), -gap)
        return (1, -gap, cost)

    ordered = sorted(candidates, key=rank)
    best = ordered[0]
    info = dict(best, nominal_clearance_mm=candidates[0]["clearance_mm"],
                min_clearance_mm=1000*_MIN_GAP, cap_mm=1000*_CAP, candidates=ordered)
    return _yaw(nominal, best["yaw_delta_deg"]), info
