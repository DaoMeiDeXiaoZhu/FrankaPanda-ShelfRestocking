"""Motion primitives for the Panda expert design. SI units, no simulation writes."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator


class PlanFailure(RuntimeError):
    """A rejected design trial is reported with its original layout."""


@dataclass(frozen=True)
class Obstacle:
    name: str
    a: np.ndarray
    b: np.ndarray
    radius: float
    top: float


def corridor(p, drop, radius, obstacles):
    """Lower-bound clearance for an upright drink along a sampled TCP path.

    Approximate other drinks by capsules in XY, with a separate upper bound
    in Z. The payload has an extra radial reserve for small tilt and drift.
    """
    closest, name = np.inf, None
    for obj in obstacles:
        line = obj.b - obj.a
        along = ((p[:, :2] - obj.a) @ line / max(1.e-12, line @ line)).clip(0, 1)
        xy = np.linalg.norm(p[:, :2] - obj.a - along[:, None]*line, axis=1)
        lateral = xy - obj.radius - radius - .012
        vertical = p[:, 2] - drop - obj.top - .005
        clearance = float(np.maximum(lateral, vertical).min())
        if clearance < closest:
            closest, name = clearance, obj.name
    return closest, name


def carry_routes(start, slot, drop, radius, obstacles):
    """Generate a small fixed family of front-entry routes, shortest safe first."""
    u = np.linspace(0., 1., 241)
    # The outside shelf slots are near full extension. Reduce the final TCP
    # height and keep the payload clear by approaching nearly normal to the shelf.
    h = min(.362, slot[2]+drop+.115)
    choices = []
    for power, crest in ((1, .48), (2, .48), (3, .48), (3, .535)):
        p = np.column_stack((
            start[0] + (slot[0]-start[0])*u**power,
            start[1] + (slot[1]-start[1])*(1-(1-u)**power),
            (1-u)**2*start[2] + 2*u*(1-u)*crest + u**2*h))
        gap, limiting = corridor(p, drop, radius, obstacles)
        if gap < .010:
            continue
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s = np.linspace(0., length[-1], max(21, int(np.ceil(length[-1]/.022))+1))
        knots = np.column_stack([np.interp(s, length, coord) for coord in p.T])
        info = dict(power=power, crest_m=crest, limiting=limiting,
                    clearance_mm=round(1000*gap, 2) if limiting else None)
        choices.append((length[-1], knots, info))
    return sorted(choices, key=lambda row:row[0])


def retime(q, ticks, dt=.008, max_speed=1.8):
    """One smooth time law per phase, with a separate check on issued dq/dt."""
    q = np.asarray(q)
    f = PchipInterpolator(np.linspace(0., 1., len(q)), q, axis=0)
    ticks = int(ticks)
    for _ in range(6):
        u = np.linspace(0., 1., ticks+1)
        path = f(u**3*(10.-15.*u+6.*u*u))
        ratio = abs(np.diff(path, axis=0)).max() / (max_speed*dt)
        if ratio <= 1.+1e-9:
            return path[1:]
        ticks = int(np.ceil(ticks*ratio*1.01))
    raise PlanFailure('joint_speed')


class CheckedIK:
    """Use the existing Panda solver. Check its result, not just its iteration count."""

    def __init__(self, ik):
        self.ik = ik
        self.max_residual_mm = 0.

    def solve(self, p, R, seed, free=False, first=False):
        q = self.ik.solve_pose(p, R, seed, max_iters=120 if first else 55, free_yaw=free)
        e = self.ik.ee_task.compute_error(self.ik.cfg)
        pos = np.linalg.norm(e[:3])
        angle = np.linalg.norm(e[3:5] if free else e[3:])
        if not np.isfinite(np.r_[q, e]).all() or pos > .001 or angle > .012:
            raise PlanFailure(f'ik_residual {pos*1e3:.2f}mm {np.rad2deg(angle):.2f}deg')
        if not first and abs(q - seed).max() > .35:
            raise PlanFailure('ik_branch_change')
        self.max_residual_mm = max(self.max_residual_mm, float(pos*1e3))
        return q

    def path(self, points, R, seed, free=False):
        qs = [seed.copy()]
        for p in points[1:]:
            qs.append(self.solve(p, R, qs[-1], free=free))
        return qs
