"""Read the physical initial poses and count usable observation/action intervals."""
from collections import defaultdict, Counter
from itertools import combinations
import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import h5py
import numpy as np
from sampling_plan import read_plan

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / '03_数据集/panda_ik_v2_A_1440'
REPORT = HERE.parents[2] / '04_训练结果/IK全量1440_20261230'
NAMES = ['drink_cola','drink_sprite','drink_mizone','drink_redbull','drink_yykx','drink_costa']


def run(partial=False):
    bodies = ET.parse(HERE.parent/'supermarket_panda_v2.xml').findall('worldbody/body')
    assert [b.get('name') for b in bodies if (b.get('name') or '').startswith('drink_')] == NAMES
    clusters = defaultdict(list)
    stage, stage_by_count, slot_flags = Counter(), defaultdict(Counter),[]
    k_frames=Counter()
    seen, retries, init_rows = 0, Counter(), []
    for row in read_plan():
        pid,k = row['plan_id'],row['k_drinks']
        p = ROOT/f'episodes/k{k}/ep_{pid:05d}'
        if partial and not (p/'meta.json').exists():
            continue
        m = json.loads((p/'meta.json').read_text())
        assert all(m[key]==v for key,v in row.items()) and m['success']
        with h5py.File(p/'trajectory.h5') as h:
            a = h['audit']
            q = a['qpos'][:,9:].reshape(-1,6,7)
            who = a['target'][:]
            phases = a['phase'][:].astype('U')
            pads = h['observation/tactile/fingertip_pressure'][:]
        seen+=1
        retries[k]+=int(bool(m.get('replan_history')))
        assert len(q)==len(phases)==m['num_frames']
        k_frames[k]+=len(q)-1
        # Each complete action starts at an observation. Assign a cross-phase
        # block to the stage in which its last physical substep was recorded.
        stage.update(phases[1:].tolist())
        stage_by_count[k].update(phases[1:].tolist())
        targets = row['combo_indices']
        ps = q[0,targets]
        clusters[tuple(targets),tuple(row['lying_indices'])].append((pid,ps,row['prefilled_indices']))
        for i in targets:
            x,y,z,w,qx,qy,qz=q[0,i]
            fallen=i in row['lying_indices']
            vx,vy = (2*(qx*qz+w*qy),2*(qy*qz-w*qx)) if fallen else (1-2*(qy*qy+qz*qz),2*(qx*qy+w*qz))
            init_rows.append([pid,k,NAMES[i],int(fallen),round(1000*x,3),round(1000*y,3),round(1000*z,3),
                              round(math.degrees(math.atan2(vy,vx)),3),int(i==m['anchor']),m['mass_scale'],m['fric_scale']])
            if not fallen:
                continue
            lock = np.flatnonzero((who==i)&(phases=='lock'))[-1]
            cos = 1.-2.*(q[lock,i,4]**2+q[lock,i,5]**2)
            if cos<.99 or pads[lock].min()<=1.:
                slot_flags.append(dict(plan_id=pid,sku=NAMES[i],lock_frame=int(lock),
                                       lock_deg=math.degrees(math.acos(cos)),pad_N=pads[lock].tolist()))
    near = []
    for rows in clusters.values():
        for (pid,a,stock_a),(other,b,stock_b) in combinations(rows,2):
            mm = np.linalg.norm(a[:,:3]-b[:,:3],axis=1).max()*1000.
            rot = np.degrees(2.*np.arccos(np.abs((a[:,3:]*b[:,3:]).sum(axis=1)).clip(0.,1.))).max()
            if mm<=10 and rot<=5:
                near.append(dict(ids=[pid,other],max_distance_mm=mm,max_angle_deg=rot,same_prefill=stock_a==stock_b))
    summary=dict(cases=seen,labels=len(clusters),by_k_full_blocks=k_frames,by_k_retries=retries,
                 full_blocks=sum(stage.values()),by_stage_end=stage,by_k_stage_end=stage_by_count,
                 lock_sampling_flags=slot_flags,near_pairs=near)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not partial:
        assert seen==1440 and len(init_rows)==5040 and len(clusters)==728
        with (REPORT/'初始位姿.csv').open('w',encoding='utf-8-sig') as out:
            w=csv.writer(out)
            w.writerow(['计划编号','件数','商品','横倒','底部X_mm','底部Y_mm','底部Z_mm','朝向_度','锚点','质量倍数','摩擦倍数'])
            w.writerows(init_rows)
        (REPORT/'coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--partial',action='store_true')
    run(ap.parse_args().partial)
