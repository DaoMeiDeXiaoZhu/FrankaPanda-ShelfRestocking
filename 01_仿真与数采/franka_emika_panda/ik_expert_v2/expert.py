"""Simulation-only IK expert with the deployed FP32 actuator interface."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / '02_训练与评估'))
from panda_actions import step_actuators
from demo_all6_panda_upright import (PANDA_HOME, PANDA_SHELF_SLOTS, DRINK_GEOM,
                                    DRINK_INSET, make_topdown_aligned_mat, min_jerk)
from approach import choose_approach
from motion import CheckedIK, Obstacle, PlanFailure, carry_routes, retime

# Lift, gravity-pivot and locked carry targets in newtons, inherited from v1.
FORCE = {'drink_mizone': (5., 3.2, 7.5), 'drink_yykx': (8., 5., 12.),
         'drink_costa': (5.5, 3.2, 7.5)}


class DryExpert:
    """Advance only using arm position targets, gripper drive and gravity compensation."""
    # Optional observer, after the 2 ms step and before any early failure.
    on_substep = None

    def __init__(self, scene, info):
        self.m, self.d = scene.model, scene.data
        self.ik = CheckedIK(scene.ik)
        if not np.isclose(self.m.opt.timestep,.002):
            raise ValueError("Controller expects a 2 ms physics step")
        self.sid = scene.tcp_sid
        self.pads = [self.m.geom(s+'_finger_pad').id for s in ('left','right')]
        self.shelf = self.m.geom('shelf_tier1').id
        self.l, self.r = scene.l_adr, scene.r_adr
        self.bids = scene.drink_bids
        self.info = info
        self.live = [self.bids[i] for i in info['order'] + info['prefilled']]
        self.held = None
        self.q, self.integral = PANDA_HOME.copy(), np.zeros(7)
        self.command = np.empty(8, dtype=np.float32)
        self.g, self.filtered = 255., 0.
        self.peak, self.speed, self.ticks = 0., 0., 0
        self.items = []
        # Optional offline replanning offsets for a horizontal grasp, positive toward the cap.
        self.cap_shift_mm = {}
        self.grasp_yaw_deg = {}  # optional same-layout offline retry, also checked for clearance
        self.preopen_mm = {}
        self.half_gap_mm = 40.
        self.phase = 'home'
        self.forbid = np.zeros((self.m.ngeom, self.m.ngeom), bool)
        self.hand = np.isin(self.m.geom_bodyid, [self.m.body(k).id for k in
                                                ('hand','left_finger','right_finger')])
        self.drink = np.isin(self.m.geom_bodyid, self.live)
        self.between = self.drink[:, None] & self.drink[None, :] & (
            self.m.geom_bodyid[:, None] != self.m.geom_bodyid[None, :])
        self.select(None)

    def select(self, bid):
        self.held = bid
        other = self.drink & (self.m.geom_bodyid != bid)
        pairs = self.hand[:, None] & other[None, :]
        self.forbid = self.between | pairs | pairs.T

    def pose(self):
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3,3).copy()

    def forces(self):
        return float(self.d.sensordata[self.l]), float(self.d.sensordata[self.r])

    def normal_force(self, i):
        v = np.zeros(6)
        mj.mj_contactForce(self.m, self.d, int(i), v)
        return v[0]

    def bilateral(self, minimum=1.):
        if min(self.forces()) < minimum:
            return False
        pairs = self.d.contact.geom
        ids = self.m.geom_bodyid[pairs]
        return all(np.any((pairs == pad) & (ids[:, ::-1] == self.held)) for pad in self.pads)

    def support(self):
        pairs = self.d.contact.geom
        mask = (pairs == self.shelf) & (self.m.geom_bodyid[pairs[:, ::-1]] == self.held)
        return sum(self.normal_force(i) for i in np.flatnonzero(mask.any(axis=1)))

    def tick(self, q=None, force=None, opening=None):
        if q is not None:
            self.speed = max(self.speed, float(np.max(abs(q-self.q))/.008))
            if self.speed > 1.80001:
                raise PlanFailure('joint_speed')
            if not np.isfinite(q).all() or np.any(q < self.m.jnt_range[:7,0]) or np.any(q > self.m.jnt_range[:7,1]):
                raise PlanFailure('joint_range')
            self.q = q.copy()
        m,d = self.m,self.d
        if self.half_gap_mm < 40. and self.phase in ('approach','descend') and opening is not None:
            opening = max(self.half_gap_mm * 255. / 40., self.g - 2.)
        for _ in range(4):
            self.integral = np.clip(.96*self.integral+.006*(self.q-d.qpos[:7]), -.015, .015)
            self.command[:7] = self.q + self.integral
            if force is not None:
                self.filtered = .85*self.filtered + .075*sum(self.forces())
                self.g = float(np.clip(self.g-np.clip(.16*(force-self.filtered),-.35,.35),0.,255.))
            elif opening is not None:
                self.g = opening
            self.command[7] = self.g / 255.
            if not np.isfinite(self.command).all():
                raise PlanFailure('invalid_actuator_target')
            step_actuators(m,d,self.command)
            if self.on_substep is not None:
                self.on_substep()
            self.peak = max(self.peak,*self.forces())
            if self.half_gap_mm < 40. and self.phase=='descend':
                gap = float(d.qpos[7:9].max()*1000.)
                contact = max(self.forces())
                item = self.items[-1]
                item['measured_half_gap_max_mm'] = max(item.get('measured_half_gap_max_mm',0.),gap)
                if gap > self.half_gap_mm + .5 or contact > 0.:
                    raise PlanFailure('preopen_unstable')
            pairs = d.contact.geom
            for i in np.flatnonzero(self.forbid[pairs[:,0],pairs[:,1]]):
                if self.normal_force(i) > .25:
                    names = [m.body(m.geom_bodyid[g]).name for g in pairs[i]]
                    raise PlanFailure('unintended_contact '+' / '.join(names))
        self.ticks += 1

    def move(self, qs, ticks, force=None):
        path = retime(qs, ticks)
        for q in path:
            self.tick(q=q, force=force, opening=255.)

    def line(self, p, R, ticks, force=None, free=False):
        start, _ = self.pose()
        n = max(5, int(np.ceil(np.linalg.norm(p-start)/.018)))
        qs = self.ik.path(np.linspace(start,p,n+1), R, self.q, free)
        self.move(qs,ticks,force)

    def close(self, force):
        self.phase = 'close'
        self.filtered = 0.
        touched, count = False, 0
        for _ in range(190):
            if touched:
                self.tick(force=force)
            else:
                self.tick(opening=max(0., self.g-2.))
                self.filtered = .5*sum(self.forces())
                touched = self.filtered >= .25
            count = count+1 if self.bilateral() and self.filtered >= .85*force else 0
            if count >= 5:
                return
        raise PlanFailure('no_stable_dual_contact')

    def upright(self, lift, loose, carry):
        self.phase = 'pivot'
        bid = self.held
        adr = self.m.jnt_dofadr[self.m.body_jntadr[bid]]
        for i in range(1,36):
            self.tick(force=lift+(loose-lift)*min_jerk(i/35))
        stable = 0
        anchor, _ = self.pose()
        damping = False
        for i in range(420):
            uz = self.d.xmat[bid,8]
            omega = np.linalg.norm(self.d.qvel[adr+3:adr+6])
            if i == 90 and uz < .995 and self.m.body(bid).name != 'drink_yykx':
                loose = max(1.8,loose-.6)
            if i == 150 and uz < .995 and loose <= 2.6:
                loose = 1.45
            stable = stable+1 if uz >= .995 and omega < .15 and self.bilateral(.5) else 0
            if stable >= 15:
                break
            if i >= 45 and uz > .94 and omega > .35:
                damping = True
            if damping:
                # Move the pivot toward the projected payload centre while it
                # swings. Bound the excursion and preserve wrist orientation.
                a = self.d.xmat[bid].reshape(3, 3)[:2, 2]
                xy = self.d.site_xpos[self.sid, :2]-anchor[:2]
                v = -.32*a - 2.*xy
                v *= min(1., .07/max(1.e-8,np.linalg.norm(v)))
                if np.linalg.norm(xy) >= .012 and xy @ v > 0.:
                    v = -2.*xy
                J = np.zeros((6,self.m.nv))
                mj.mj_jacSite(self.m, self.d, J[:3], J[3:], self.sid)
                A = J[:, :7]
                dq = A.T @ np.linalg.solve(A@A.T + .0004*np.eye(6), np.r_[v, np.zeros(4)])
                self.tick(q=self.q+.008*np.clip(dq,-.8,.8),force=loose)
            else:
                self.tick(force=loose)
        self.items[-1]['pivot_damping'] = damping
        self.items[-1]['pivot_ticks'] = i+1
        if stable < 15:
            raise PlanFailure(f'pivot_timeout uz={uz:.4f}')
        self.phase = 'lock'
        for i in range(1,46):
            self.tick(force=loose+(carry-loose)*min_jerk(i/45))
        stable = 0
        for _ in range(55):
            self.tick(force=carry)
            ok = self.d.xmat[bid,8] >= .99 and self.bilateral() and self.filtered >= .90*carry
            stable = stable+1 if ok else 0
            if stable >= 5:
                return
        raise PlanFailure('lock_unstable')

    def obstacles(self):
        for bid in self.live:
            if bid == self.held:
                continue
            name = self.m.body(bid).name
            r, h = DRINK_GEOM[name]
            axis = self.d.xmat[bid].reshape(3,3)[:,2]
            a = self.d.xpos[bid].copy()
            b = a+h*axis
            yield Obstacle(name,a[:2],b[:2],r,max(a[2],b[2])+r*np.linalg.norm(axis[:2]))

    def carry(self, slot, radius, force, entry):
        self.phase = 'carry'
        p,R = self.pose()
        drop = p[2]-self.d.xpos[self.held,2]
        routes = carry_routes(p,slot,drop,radius,list(self.obstacles()))
        failure = 'no_clear_corridor'
        for _, knots, detail in routes:
            try:
                qs = self.ik.path(knots, R, self.q, free=True)
            except PlanFailure as err:
                failure = str(err)
                continue
            entry['route'] = detail
            self.move(qs,320,force)
            break
        else:
            raise PlanFailure(failure)
        if self.d.xmat[self.held,8] < .98 or not self.bilateral():
            raise PlanFailure('carry_unstable')

    def place(self, slot, force, entry):
        self.phase = 'lower'
        p,R = self.pose()
        target = p.copy()
        target[:2] = slot[:2]
        target[2] += slot[2] - self.d.xpos[self.held,2]
        self.line(target+[0.,0.,.012],R,92,force,free=True)
        for _ in range(16):
            self.tick(force=force)
        self.phase = 'support'
        p,R = self.pose()
        target = p.copy()
        # Use the held object's height only. Lateral correction from the
        # instantaneous bottom would chase the motion of a swinging bottle.
        target[2] += slot[2] - self.d.xpos[self.held,2]
        qs = self.ik.path(np.linspace(p,target-[0.,0.,.004],7), R, self.q, free=True)
        for q in retime(qs,58):
            self.tick(q=q,force=force)
            if self.support() > .25:
                break
        stable = 0
        # Remove the position tracking lag at support instead of driving the
        # shelf with the last unachieved command during the gripper release.
        self.integral[:] = 0.
        q_contact = self.d.qpos[:7].copy()
        n = max(1,int(np.ceil(abs(q_contact-self.q).max()/(1.8*.008))))
        for q in np.linspace(self.q,q_contact,n+1)[1:]:
            self.tick(q=q, force=force)
        for _ in range(32):
            self.tick(force=force)
            stable = stable+1 if self.support() > .25 and self.d.xmat[self.held,8] > .985 else 0
            if stable >= 5:
                break
        else:
            raise PlanFailure('no_shelf_support')
        entry['support_N'] = round(float(self.support()),3)
        self.phase = 'release'
        initial = self.g
        for i in range(1,31):
            self.tick(opening=initial+(255.-initial)*min_jerk(i/30))
        self.phase = 'withdraw'
        p,R = self.pose()
        self.line(np.array([p[0],p[1],min(.363,p[2]+.11)]),R,65,free=True)
        self.select(None)
        self.move([self.q,PANDA_HOME],85)

    def item(self, idx):
        bid = self.bids[idx]
        self.select(bid)
        name = self.m.body(bid).name
        slot = np.array(PANDA_SHELF_SLOTS[name])
        radius, height = DRINK_GEOM[name]
        lift,loose,carry = FORCE.get(name,(4.,2.6,10.))
        up = idx in self.info['upright']
        entry = dict(name=name, upright=up)
        shift = self.cap_shift_mm.get(name, 0)
        if shift:
            # A longer axial reach is only used together with pre-shaping
            # when a can cannot be reached with the normal pad spacing.
            extended = (shift == -10 and self.preopen_mm.get(name)==34 and
                        height - DRINK_INSET[name] - .01 >= self.m.body(bid).ipos[2] + .008)
            if up or (shift not in (-4,-2,2,4) and not extended):
                raise ValueError('Only bounded horizontal grasp offsets are supported')
            entry['cap_shift_mm'] = shift
        inset = DRINK_INSET[name] - shift * .001
        self.items.append(entry)
        if up != bool(self.d.xmat[bid,8] >= .85):
            raise PlanFailure('pose_changed_before_pick')
        self.phase = 'approach'
        def grasp_point():
            axis = self.d.xmat[bid].reshape(3,3)[:,2]
            pos = self.d.xpos[bid]+axis*(height-inset)
            if not up:
                pos[2] = max(.022,pos[2]-.001)
            return pos,axis
        p,axis = grasp_point()
        radial = np.array([p[0]+.28,p[1],0.])
        direction = radial if up else (axis if axis @ radial >= 0. else -axis)
        nominal = make_topdown_aligned_mat(direction)
        above = .32 if up else .30
        yaw = self.grasp_yaw_deg.get(name)
        self.half_gap_mm = self.preopen_mm.get(name,40.)
        scan_mm = min(40., self.half_gap_mm+.5)
        if self.half_gap_mm != 40.:
            entry['preopen_mm'] = self.half_gap_mm
            entry['scan_half_gap_mm'] = scan_mm
        R, diag = choose_approach(self.m,self.d,bid,p,nominal,above,up,self.live,fixed_yaw=yaw,half_gap_mm=scan_mm)
        entry['approach'] = {k:diag.get(k) for k in
                             ('yaw_delta_deg','clearance_mm','nominal_clearance_mm','limiting_body')}
        if not diag['feasible']:
            raise PlanFailure('approach_blocked')
        pre = np.array([p[0],p[1],above])
        # A 180 degree yaw swaps the two symmetric fingers. Check it only if
        # needed, with the same obstacles and residual test as the first yaw.
        for flip in (False, True):
            if flip:
                R, alt = choose_approach(self.m, self.d, bid, p, nominal @ np.diag([-1., -1., 1.]),
                                         above, up, self.live, fixed_yaw=yaw,half_gap_mm=scan_mm)
                if not alt['feasible']:
                    raise PlanFailure('reverse_approach_blocked')
                entry['approach'] = {k:alt.get(k) for k in entry['approach']}
                entry['approach']['reversed'] = True
            try:
                qpre = self.ik.solve(pre, R, self.q, first=True)
                self.ik.path(np.linspace(pre, p, 14), R, qpre)
                break
            except PlanFailure:
                if flip:
                    raise
        self.move([self.q,qpre],90)
        self.phase = 'descend'
        p,_ = grasp_point()
        self.line(p,R,115)
        for _ in range(23):
            self.tick(opening=255.)
        err = self.pose()[0]-grasp_point()[0]
        entry['aim_mm'] = round(float(np.linalg.norm(err)*1000),3)
        if np.linalg.norm(err) > .002:
            raise PlanFailure('aim_error')
        f = carry if up else lift
        self.close(f)
        self.phase = 'lift'
        self.line(np.array([p[0],p[1],max(.38,height-inset+.225)]),R,
                  160 if up else 220,f)
        if not up:
            self.upright(lift,loose,carry)
        if not self.bilateral() or self.d.xmat[bid,8] < .985:
            raise PlanFailure('not_upright_in_hand')
        self.carry(slot,radius,carry,entry)
        self.place(slot,carry,entry)
        self.phase = 'verify'
        entry['slot_error_mm'] = round(float(np.linalg.norm(self.d.xpos[bid]-slot)*1000),3)
        self.verify(idx)

    def verify(self, idx):
        bid = self.bids[idx]
        slot = PANDA_SHELF_SLOTS[self.m.body(bid).name]
        offset = self.d.xpos[bid]-slot
        if np.linalg.norm(offset[:2]) > .020 or abs(offset[2]) > .005 or self.d.xmat[bid,8] < .985:
            raise PlanFailure('slot_unstable '+self.m.body(bid).name)

    def run(self):
        failure = None
        try:
            if len(self.info['order']) - len(self.info['upright']) != self.info['lying']:
                raise PlanFailure('initial_pose_mismatch')
            for idx in self.info['order']:
                self.item(idx)
            self.phase = 'home'
            for _ in range(75):
                self.tick(opening=255.)
            for idx in self.info['order']+self.info['prefilled']:
                self.verify(idx)
            if self.peak > 100:
                raise PlanFailure('touch_peak')
            if np.linalg.norm(self.d.qpos[:7]-PANDA_HOME) > .03:
                raise PlanFailure('home_missed')
        except PlanFailure as exc:
            failure = str(exc)
        return dict(seed=self.info['seed'],order=self.info['order'],prefilled=self.info['prefilled'],
                    success=failure is None,phase=self.phase,failure=failure,items=self.items,
                    peak_pad_N=round(float(self.peak),3),max_cmd_rad_s=round(self.speed,3),
                    max_ik_mm=round(self.ik.max_residual_mm,3),duration_s=round(self.ticks*.008,3))
