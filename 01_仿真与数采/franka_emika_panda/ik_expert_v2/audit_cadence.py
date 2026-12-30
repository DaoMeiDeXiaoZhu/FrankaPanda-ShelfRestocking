"""Compare time grids by interpolating saved actuator targets. Never records new episodes.

This is an offline sensitivity check only. Values include the expert's arm integral,
so this does not exercise the deployment action convention in replay_pilot.py.
"""
import replay_pilot as rp
import numpy as np
import h5py
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def test(job):
    root, row = job
    out = {'plan_id':row['plan_id']}
    with h5py.File(root/row['rel_path']/'trajectory.h5','r') as h:
        a=h['audit']
        q, raw, pad, phase, target, ticks, labels, idx = (
            a[k][:] for k in ('qpos','ctrl_2ms','pad_N_2ms','phase','target',
                              'phase_tick_8ms','phase_label','phase_item_index'))
    ranges = {row['order'][idx[j]-1]:(4*ticks[j],4*ticks[j+1]) for j in np.flatnonzero(labels==b'carry')}
    # Use the common video time span and control clock. Only trailing HOME is truncated.
    start=np.r_[rp.PANDA_HOME,255.]
    n=(len(q)-1)*48
    for stride in (48,24,12):
        sampled=np.vstack((start,raw[stride-1:n:stride]))
        ratio=(np.arange(1,stride+1)/stride)[None,:,None]
        ctrl=((1.-ratio)*sampled[:-1,None,:]+ratio*sampled[1:,None,:]).reshape(-1,8)
        np.testing.assert_array_equal(ctrl[stride-1::stride],sampled[1:])
        s=rp.run_branch(row,q,None,phase,target,ranges,ctrl,pad[:n])
        misses=[i for i,it in s['items'].items() if not it['standing'] and not it['lock_upright']]
        out[str(stride*2)]=dict(complete=s['complete'], strict=s['strict_pose_complete'],
                              process=s['sequence_and_pose_complete'], slots=s['stable_slots'],
                              lock_misses=misses,peak_N=s['peak_pad_N'])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    rows=list(map(json.loads,(args.root/'manifest.jsonl').read_text().splitlines()))
    if len(rows)!=120 or len(set(r['plan_id'] for r in rows))!=120:
        raise ValueError('Expected 120 different pilot rows')
    with ProcessPoolExecutor(args.workers,initializer=rp.init_worker) as pool:
        cases=list(pool.map(test,[(args.root,r) for r in rows]))
    summary={}
    for k in ('96','48','24'):
        s={a:sum(r[k][a] for r in cases) for a in ('complete','strict','process','slots')}
        s['lock_misses']=sum(len(r[k]['lock_misses']) for r in cases)
        s['peak_N']=max(r[k]['peak_N'] for r in cases)
        s['process_failed_ids']=[r['plan_id'] for r in cases if not r[k]['process']]
        summary[k]=s
    out=args.root/'replay'/'cadence.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, cases=cases),ensure_ascii=False,indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    main()
