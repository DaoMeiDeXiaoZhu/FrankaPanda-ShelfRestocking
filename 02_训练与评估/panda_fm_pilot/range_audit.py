"""Audit saved autonomous MuJoCo rollouts and their paired expert controls.

CPU only. No policy loading, rendering, training or source file modification.
By default scans all completed eval8/eval32 episodes and labels partial groups.
Only range_audit.json is written. Times in ms are from observation 0.
"""
import json, os, sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES="",MUJOCO_GL="disable",PANDA_DRINK_MODEL="v2")
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
SIM=HERE.parents[1]/'01_仿真与数采/franka_emika_panda'
sys.path[:0]=[str(HERE),str(HERE.parent),str(SIM),str(SIM/'ik_expert_v2')]
import h5py
import numpy as np
import mujoco as mj
from pilot_scene import PilotScene
from project_paths import DATA,RUNS
from panda_actions import SCHEMA,STEPS,read_blocks
ROOT=DATA/'panda_ik_v2_A_1440'
OUT=RUNS/'FM小样本_20261230'

def first(mask,unit):
    ii=np.flatnonzero(mask)
    return int(ii[0])*unit if len(ii) else None

def percentile(v,p):
    good=[x for x in v if x is not None]
    return round(float(np.percentile(good,p)),7) if good else None

def confirm_limits(scene):
    m=scene.m
    assert m.nu==8 and m.opt.timestep==.002
    active=not (int(m.opt.disableflags)&int(mj.mjtDisableBit.mjDSBL_CLAMPCTRL))
    assert active and np.all(m.actuator_ctrllimited[:7])
    limits=m.actuator_ctrlrange[:7].copy()
    # Confirm that ctrl is not overwritten by the MuJoCo-internal clamp.
    results=[]
    for axis in range(7):
        for side,sign in [(0,-1),(1,1)]:
            d=mj.MjData(m)
            mj.mj_resetData(m,d)
            d.ctrl[:7]=d.qpos[:7]
            d.ctrl[axis]=limits[axis,side]
            ref=mj.MjData(m)
            mj.mj_copyData(ref,m,d)
            d.ctrl[axis]+=sign*.25
            raw=float(d.ctrl[axis])
            mj.mj_forward(m,ref)
            mj.mj_forward(m,d)
            assert raw==d.ctrl[axis] and np.array_equal(d.qacc,ref.qacc)
            assert np.array_equal(d.actuator_force,ref.actuator_force)
            mj.mj_step(m,d)
            mj.mj_step(m,ref)
            assert raw==d.ctrl[axis] and np.array_equal(d.qpos,ref.qpos)
            results.append(dict(axis=axis+1,side=['low','high'][side],raw_rad=raw,
                                bounded_rad=float(ref.ctrl[axis]),force_qacc_qpos_matched=True,
                                retained_raw_ctrl=True))
    return limits,dict(model=scene.env.scene_xml,version=mj.__version__,ctrlrange_rad=limits.tolist(),
                       ctrllimited=m.actuator_ctrllimited[:7].astype(bool).tolist(),
                       clamp_enabled=active,probe_offset_rad=.25,probes=results)

def ranges(acts,limits):
    arm=acts[:,:,:7].astype('f8')
    err=np.abs(arm-np.clip(arm,limits[:,0],limits[:,1]))
    mask=err>0
    samples=mask.any(2)
    t=first(samples,2)
    final=first(samples[:,-1],96)
    first_axis=None if t is None else int(np.flatnonzero(mask.reshape(-1,7)[t//2])[0])+1
    return dict(blocks=len(acts),first_clamp_request_ms=t,
                first_clamp_block=None if t is None else t//96,first_clamp_axis=first_axis,
                first_clamped_end_row_ms=None if final is None else final+94,
                first_clamped_end_block=None if final is None else final//96,
                first_unbounded_feedback_ms=None if final is None else final+96,
                clamped_requests=int(samples.sum()),clamped_blocks=int(samples.any(1).sum()),
                clamped_end_rows=int(samples[:,-1].sum()),axes_with_clamping=(np.flatnonzero(mask.any((0,1)))+1).tolist(),
                per_axis_peak_abs_rad=np.abs(arm).max((0,1)).tolist(),
                peak_abs_request_rad=float(np.abs(arm).max()),
                peak_abs_end_rad=float(np.abs(arm[:,-1]).max()),max_excess_rad=float(err.max()))

def reference(scene,row,limits):
    with h5py.File(ROOT/row['rel_path']/'trajectory.h5','r') as h:
        a,v=read_blocks(h)
        acts=a[v==STEPS]
        q=h['audit/qpos'][:]
        pressure=h['audit/pad_N_2ms'][:]
        names=h['audit/phase_label'][:]
        starts=h['audit/phase_tick_8ms'][:]*4
        j=int(np.flatnonzero(names==b'close')[0])
        p,e=map(int,starts[j:j+2])
        dual=int(np.flatnonzero((pressure[p:e]>=1.).all(1))[0])+p
    assert len(q)==len(acts)+1
    # Recompute post-integrator TCP on the recorded state, without a live rollout.
    d=mj.MjData(scene.m)
    tcp=np.empty((len(q),3))
    for i,pose in enumerate(q):
        d.qpos[:]=pose
        mj.mj_fwdPosition(scene.m,d)
        tcp[i]=d.site_xpos[scene.env.tcp_sid]
    return dict(q=q,act=acts,tcp=tcp,range=ranges(acts,limits),expert_dual_ms=2*(dual+1))

def check_one(path,row,guide,limit,limits):
    with np.load(path) as f:
        assert str(f['action_schema'])==SCHEMA and int(f['seed'])==row['seed'] and int(f['plan_id'])==row['plan_id']
        a=f['act']
        assert a.shape==(limit,STEPS,8) and a.dtype==np.float32 and np.isfinite(a).all()
        ctrl=f["ctrl"]
        assert np.array_equal(ctrl[1:,:7].astype('f4'),a[:,-1,:7])
        assert np.array_equal((ctrl[1:,7]/255.).astype('f4'),a[:,-1,7].clip(0.,1.))
        q=f['q']
        tcp=f['tcp']
        assert np.array_equal(q[0],guide['q'][0])
        assert np.max(abs(tcp[0]-guide['tcp'][0]))<1.e-9
        sku=row["order"][0]
        actual_dual=first((((f['touch_bits_2ms']&(1<<sku))!=0)&(f['pad_2ms']>=1.)).all(1),2)
    ran=ranges(a,limits)
    dist=tcp[:len(guide['tcp'])]-guide['tcp']
    delta3=np.linalg.norm(dist,axis=1)*1000
    delta2=np.linalg.norm(dist[:,:2],axis=1)*1000
    drift=first(delta3>10.,96)
    xy=first(delta2>10.,96)
    clamp=ran['first_clamp_request_ms']
    feedback=ran['first_unbounded_feedback_ms']
    touch=guide['expert_dual_ms']
    dq=np.rad2deg(np.abs(a[:len(guide['act']),:,:7].astype('f8')-guide['act'][:,:,:7]).mean((1,2)))
    lag=np.abs(ctrl[1:,:7]-q[1:,:7])
    return dict(plan_id=row["plan_id"],k=row['k_drinks'],first_sku=sku,**ran,
                peak_abs_q_rad=float(np.abs(q[:,:7]).max()),peak_abs_ctrl_q_lag_rad=float(lag.max()),
                expert_first_dual_ms=touch,model_first_dual_ms=None if actual_dual is None else actual_dual+2,
                first_3d_gt10_ms=drift,first_xy_gt10_ms=xy,
                deviation_before_expert_touch=drift is not None and drift<touch,
                xy_before_expert_touch=xy is not None and xy<touch,
                clamp_before_expert_touch=clamp is not None and clamp<touch,
                deviation_before_first_clamp=clamp is not None and drift is not None and drift<=clamp,
                deviation_before_first_unbounded_feedback=feedback is not None and drift is not None and drift<=feedback,
                command_mae_deg={str(t):float(dq[t]) for t in (0,1,2,5,10,15,20)},
                tcp_xy_mm={str(t):float(delta2[t]) for t in (0,1,2,5,10,15,20)},
                tcp_3d_mm={str(t):float(delta3[t]) for t in (0,1,2,5,10,15,20)})

def group_summary(cases):
    out={}
    for k in ("first_clamp_request_ms","first_clamped_end_row_ms","first_unbounded_feedback_ms",
              "first_3d_gt10_ms","first_xy_gt10_ms","expert_first_dual_ms","model_first_dual_ms"):
        val=[c[k] for c in cases if c.get(k) is not None]
        if k in cases[0]:
            out[k]={"n":len(val),"min":min(val,default=None),"median":percentile(val,50)}
    for k in ("peak_abs_request_rad","peak_abs_end_rad","max_excess_rad","peak_abs_q_rad","peak_abs_ctrl_q_lag_rad"):
        if k in cases[0]:
            out[k]=max(c[k] for c in cases)
    for k in ("deviation_before_expert_touch","xy_before_expert_touch","clamp_before_expert_touch",
              "deviation_before_first_clamp","deviation_before_first_unbounded_feedback"):
        if k in cases[0]:
            out[k]=sum(c[k] for c in cases)
    for k in ("command_mae_deg","tcp_xy_mm","tcp_3d_mm"):
        if k in cases[0]:
            out[k+"_median"]={t:percentile([c[k][t] for c in cases],50) for t in cases[0][k]}
    return dict(n=len(cases),total_blocks=sum(c['blocks'] for c in cases),
                clamped_steps=sum(c['clamped_requests'] for c in cases),
                clamped_end_rows=sum(c['clamped_end_rows'] for c in cases),**out)

def main():
    scene=PilotScene(render=False)
    bounds,calibration=confirm_limits(scene)
    partition=json.loads((OUT/'split.json').read_text())
    partition['test']=json.loads((OUT/'test.json').read_text())['test']
    assert partition['train32'][:8]==partition['train8']
    ids=partition['train32']+partition['val']+partition['test']
    assert len(set(ids))==len(ids)==48
    rows={r['plan_id']:r for r in map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines())}
    guides={i:reference(scene,rows[i],bounds) for i in ids}
    reference_sets={name:group_summary([guides[i]['range'] for i in subset]) for name,subset in partition.items()}
    result=dict(timing=dict(command="first_clamp_request_ms is 2 ms times zero-based sample index at issuance",
                            feedback="first_unbounded_feedback_ms is first clipped last-row issuance plus 2 ms",
                            expert="first two finger forces >=1 N in the initial expert close interval, post-step",
                            timing="TCP time equals 96 ms times observation number. Compare 3D and XY to expert TCP at same time, not distance from the object.",
                            ordering="Deviation and request at the same time place the observation first.",
                            missing="Aggregates of time use event-positive cases only. n is their count."),
                calibration=calibration,expert=reference_sets,evaluation={})
    for n in (8,32):
        path=OUT/f'eval{n}'
        if not (path/'config.json').exists():continue
        cfg=json.loads((path/'config.json').read_text())
        result['evaluation'][path.name]=groups={}
        for split in cfg['sets']:
            group=[rec for rec in cfg['cases'] if rec["set"]==split]
            assert sorted(rec['plan_id'] for rec in group)==sorted(partition[split])
            entries=[]
            missing=[]
            for item in group:
                pid=item["plan_id"]
                f=path/split/f"ep_{pid:05d}.npz"
                if not f.is_file():
                    missing.append(pid)
                    continue
                entries.append(check_one(f,rows[pid],guides[pid],item['limit'],bounds))
            summary=group_summary(entries) if entries else {}
            groups[split]=dict(expected=len(group),missing_ids=missing,summary=summary,cases=entries)
            print(path.name,split,'finished',len(entries),'of',len(group),
                  'ever',summary.get('first_clamp_request_ms'),'end row',summary.get('first_clamped_end_row_ms'),
                  'peak command',summary.get("peak_abs_request_rad"),'drift3',summary.get('first_3d_gt10_ms'),
                  'before expert',summary.get('deviation_before_expert_touch'),
                  'before clamp',summary.get('deviation_before_first_clamp'),flush=True)
    scene.close()
    (OUT/'range_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+'\n')

if __name__=='__main__':
    main()
