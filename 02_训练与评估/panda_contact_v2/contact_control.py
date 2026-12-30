"""A bounded acquisition assist for the Panda. All lengths are in metres.

The guard sees a proposed eight-component action, measured arm joints, normalized
aperture and two tactile readings. Its separate FK scratch space never receives
simulator object state. The network keeps control of transport and release.
"""
import mujoco
import numpy as np


class ContactGuard:
    def __init__(self, model):
        self.model = model
        self.fk = mujoco.MjData(model)
        self.site = model.site("link_tcp").id
        self.jac = np.empty((6, model.nv))
        self.retract = self.retries = 0
        self.reset_grip()

    def reset_grip(self):
        self.gripped = False
        self.grip_height = None
        self.lifted = False
        self.lost = 0
        self.single = self.empty = self.settling = 0

    def pose(self, joints):
        self.fk.qpos[:7] = joints
        mujoco.mj_fwdPosition(self.model, self.fk)
        return self.fk.site_xpos[self.site].copy()

    def translate(self, joints, delta):
        """Damped local IK, maintaining wrist orientation and bounding the correction."""
        self.pose(joints)
        mujoco.mj_jacSite(self.model, self.fk, self.jac[:3], self.jac[3:], self.site)
        J = self.jac[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(6), np.r_[delta, np.zeros(3)])
        dq *= min(1., 0.08 / max(np.max(np.abs(dq)), 1e-9))
        lo, hi = self.model.actuator_ctrlrange[:7].T
        return np.clip(joints + dq, lo, hi)

    def act(self, proposal, prev_q, joints, aperture, force):
        """Return adjusted target and a log label. Call once per 96 ms control step."""
        cmd = np.array(proposal, dtype=np.float64, copy=True)
        tcp = self.pose(joints)
        # Enable only over the tabletop and near the descent endpoint. In
        # particular, do not oppose the deliberate force reduction aloft.
        if tcp[0] > 0.19 or tcp[2] > 0.24:
            self.retries = self.retract = 0
            self.reset_grip()
            return cmd, "raw"
        if self.retract:
            self.retract -= 1
            cmd[:7] = self.translate(prev_q, [0., 0., 0.016])
            cmd[7] = 1.
            return cmd, "retreat"
        if cmd[7] > 0.96 and aperture > 0.91:
            self.reset_grip()
            return cmd, "raw"

        left, right = force
        both = min(left, right) > 1.
        asymmetric = max(force) > 4. and min(force) < .4
        if self.gripped:
            # A first touch is not a latch. Reacquire on sustained contact
            # loss at table height. Once lifted, leave dangle/release alone.
            self.lifted |= tcp[2] > self.grip_height + .012
            lost = asymmetric or (aperture < .56 and sum(force) < .4)
            self.lost = self.lost + 1 if lost and not self.lifted else 0
            if self.lost >= 2:
                self.reset_grip()
        if both and not self.gripped:
            # Anchor exactly once per acquisition, keeping the policy aperture.
            self.gripped = True
            self.grip_height = tcp[2]
            self.settling = 2
            self.single = self.empty = 0
            cmd[:7] = prev_q
            return cmd, "hold"
        if self.gripped:
            if self.settling:
                self.settling -= 1
                planned = self.pose(cmd[:7]) - self.pose(prev_q)
                dist = np.linalg.norm(planned[:2])
                if dist > .0015:
                    correction = planned[:2] * (.0015 / dist - 1.)
                    cmd[:7] = self.translate(cmd[:7], [*correction, 0.])
                    return cmd, "limit_xy"
            return cmd, "raw"

        self.single = self.single + 1 if asymmetric else 0
        self.empty = self.empty + 1 if aperture < .56 and sum(force) < .4 else 0
        if (self.single >= 8 or self.empty >= 5) and self.retries < 2:
            self.retries += 1
            self.retract = 3
            self.reset_grip()
            cmd[:7], cmd[7] = prev_q, 1.
            return cmd, "reopen"
        if asymmetric and cmd[7] < .93 and self.single <= 8:
            # A press on the left (+Y) pad indicates the object is on the
            # left of centre. Shift both pads that way to unload this pad.
            axis = self.fk.site_xmat[self.site].reshape(3, 3)[:2, 1].copy()
            shift = np.clip((left-right)*.00035, -.004, .004)
            dz = (self.pose(cmd[:7]) - self.pose(prev_q))[2]
            cmd[:7] = self.translate(prev_q, [*(shift*axis), np.clip(dz, -.009, .002)])
            return cmd, "center"
        return cmd, "raw"
