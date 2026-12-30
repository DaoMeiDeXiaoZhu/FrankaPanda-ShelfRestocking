"""Deterministic shared initialization for preview, pilot recording and replay."""
import math

import mink
import mujoco as mj
import numpy as np

from collect_panda_supermarket_dataset import (
    DRINK_GEOM, DRINK_INSET, DRINK_SPECS, PANDA_HOME, PANDA_SHELF_SLOTS,
)

BASE = np.array([-.28, 0.])


def _point_gap(p, a, b):
    v = b - a
    t = ((p-a)*v).sum(axis=-1) / np.maximum((v*v).sum(axis=-1), 1.e-14)
    return np.linalg.norm(p-a-t.clip(0., 1.)[..., None]*v, axis=-1)


def _seg_gap(a, b, c, d):
    def side(u, v, p):
        x = v-u
        y = p-u
        return x[..., 0]*y[..., 1] - x[..., 1]*y[..., 0]
    cross = (side(a,b,c)*side(a,b,d) < 0.) & (side(c,d,a)*side(c,d,b) < 0.)
    ends = np.minimum.reduce([_point_gap(a,c,d), _point_gap(b,c,d),
                              _point_gap(c,a,b), _point_gap(d,a,b)])
    return np.where(cross, 0., ends)


def _candidates(row, idx, rng):
    """Batch rejection within the same annulus and tabletop as the collector."""
    body = DRINK_SPECS[idx][0]
    radius, height = DRINK_GEOM[body]
    inset = DRINK_INSET[body]
    anchor = idx == row['anchor']
    if anchor:
        sign, band = row['region'].split('_')
        radial = (.42, .53) if band == 'near' else (.53, .64)
        polar = (-1.35, 0.) if sign == 'neg' else (0., 1.35)
        low = -math.pi + row['yaw_bin'] * math.pi / 2
        yaw_range = (low, low + math.pi / 2)
    else:
        radial, polar, yaw_range = (.42, .64), (-1.35, 1.35), (-math.pi, math.pi)
    r = rng.uniform(*radial, 1024)
    theta = rng.uniform(*polar, 1024)
    grip = BASE + r[:, None]*np.column_stack((np.cos(theta), np.sin(theta)))
    good = (grip[:,0] >= -.22) & (grip[:,0] <= .12) & (abs(grip[:,1]) <= .50)
    grip = grip[good]
    yaw = rng.uniform(*yaw_range, len(grip))
    if idx in row['lying_indices']:
        axis = np.column_stack((np.cos(yaw), np.sin(yaw)))
        a = grip - (height-inset)*axis
        b = grip + inset*axis
    else:
        a = b = grip
    valid = _point_gap(BASE, a, b) >= .27+radius
    for p in (a, b):
        valid &= (p[:,0] >= -.24) & (p[:,0] <= .18) & (abs(p[:,1]) <= .56)
    return a[valid], b[valid], yaw[valid], radius


def _layout(row, rng):
    order = sorted(row['combo_indices'], key=lambda i: (
        i != row['anchor'], i not in row['lying_indices'], -DRINK_GEOM[DRINK_SPECS[i][0]][1]))
    goal = row['clearance_goal']
    for attempt in range(80):
        placed = {}
        min_gap = math.inf
        for idx in order:
            a, b, yaw, radius = _candidates(row, idx, rng)
            gap = np.full(len(a), math.inf)
            for c, d, _, other_radius in placed.values():
                gap = np.minimum(gap, _seg_gap(a,b,c,d) - radius - other_radius)
            # Keep the requested stratum intact even on a difficult layout.
            viable = gap >= (.05 if goal == 'wide' else .005)
            if goal == 'dense' and idx == order[-1] and min_gap >= .02:
                viable &= gap < .02
            good = np.flatnonzero(viable)
            if not len(good):
                break
            j = good[0]
            placed[idx] = (a[j], b[j], yaw[j], radius)
            min_gap = min(min_gap, float(gap[j]))
        else:
            return placed, min_gap
    raise RuntimeError(f"No legal layout for seed {row['seed']}")


def prepare(scene, row):
    """Return Scene.prepare fields, plus the actual initial envelope spacing."""
    rng = np.random.default_rng(row['seed'])
    combo = tuple(row['combo_indices'])
    lying = set(row['lying_indices'])
    prefilled = list(row['prefilled_indices'])
    if (not lying.issubset(combo) or not set(prefilled).isdisjoint(combo)
            or sorted(combo, key=lambda i:(i in lying, i)) != list(row['order'])
            or row['n_lying'] != len(lying) or row['anchor'] not in combo):
        raise RuntimeError(f"Inconsistent plan for seed {row['seed']}")
    mass, friction = scene.apply_domain_randomization(rng)
    placed, gap = _layout(row, rng)
    m, d = scene.model, scene.data
    mj.mj_resetData(m, d)
    for i, bid in enumerate(scene.drink_bids):
        j = m.jnt_qposadr[m.body_jntadr[bid]]
        if i in placed:
            a, _, yaw, radius = placed[i]
            if i in lying:
                ux, uy = math.cos(yaw), math.sin(yaw)
                rot = np.array([[0., -uy, ux], [0., ux, uy], [-1., 0., 0.]])
                d.qpos[j:j+3] = [*a, radius+.002]
                d.qpos[j+3:j+7] = mink.SO3.from_matrix(rot).wxyz
                continue
            d.qpos[j:j+3] = [*a, .002]
        elif i in prefilled:
            x, y, z = PANDA_SHELF_SLOTS[DRINK_SPECS[i][0]]
            d.qpos[j:j+3] = [x, y, z+.002]
            yaw = rng.uniform(-math.pi, math.pi)
        else:
            d.qpos[j:j+3] = [5.+i, 5., -5.]
            yaw = 0.
        d.qpos[j+3:j+7] = [math.cos(.5*yaw), 0., 0., math.sin(.5*yaw)]
    d.qpos[:7] = PANDA_HOME
    d.qpos[7:9] = .04
    d.ctrl[:7] = PANDA_HOME
    d.ctrl[7] = 255.
    d.qvel[:] = 0.
    mj.mj_forward(m, d)
    for _ in range(60):
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        mj.mj_step(m, d)
    fallen = {i for i in combo if d.xmat[scene.drink_bids[i],8] < .85}
    if lying != fallen or any(d.xmat[scene.drink_bids[i],8] < .85 for i in prefilled):
        raise RuntimeError(f"Unstable initial layout for seed {row['seed']}")
    actual = 'single' if len(combo) == 1 else 'dense' if gap < .02 else 'wide' if gap >= .05 else 'normal'
    order = list(row['order'])
    return dict(seed=row['seed'], combo=combo, lying=len(fallen), prefilled=prefilled,
                mass=mass, friction=friction, order=order, upright=[i for i in order if i not in fallen],
                clearance_mm=None if not np.isfinite(gap) else round(1000*gap, 3),
                clearance_goal=row['clearance_goal'], clearance_actual=actual,
                clearance_met=row['clearance_goal'] in ('free', actual))
