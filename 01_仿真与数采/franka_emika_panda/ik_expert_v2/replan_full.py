"""Retry remaining IK failures from the exact seed with bounded grasp changes.

No edits to successful episodes, physics, scene order, contact or pose criteria.
Positive offsets point toward the cap. An explicit yaw must pass the same sweep.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from collect_full import ROOT, REPORT, c, plan, read_meta


def candidates(last,reason):
    # Keep the nominal gripper axis when possible. Search the opposite axial
    # direction as well if the forward offsets are infeasible or occluded.
    if reason.startswith('approach_blocked'):
        # Try the centered grip again with a smaller opening, before shifting
        # the contact point. The gripper remains clear during the descent.
        for w in (38,35,32,29,26):
            yield 0,None,w
    if last['upright']:
        for a in range(5,91,5):
            yield 0,a,40
            yield 0,-a,40
        return
    offsets = (-2,-4,2,4) if reason.startswith('approach_blocked') else (2,4,-2,-4)
    for s in offsets:
        yield s,None,40
    for a in (2,-2,4,-4,6,-6):
        for s in (0,2,-2,4,-4):
            yield s,a,40


def replan(row):
    pid = row['plan_id']
    failure = ROOT/'failures'/f'{pid:05d}.json'
    meta = read_meta(row)
    if meta:
        return meta
    first = json.loads(failure.read_text())
    if any(first[k]!=v for k,v in row.items()) or first['success']:
        raise ValueError('Bad first failure')
    attempts = []
    tested = defaultdict(set)
    shifts, yaw, widths = {}, {}, {}
    result = first
    retry_path = REPORT/'retry'/f'{pid:05d}.json'
    if retry_path.is_file():
        prior = json.loads(retry_path.read_text())
        if prior and prior[0]['failure']==first['failure']:
            attempts=prior[:-1]
            last=prior[-1]
            for old in attempts:
                key=old['target']
                tested[key].add((old['shifts_mm'].get(key,0),old.get('grasp_yaw_deg',{}).get(key),
                                  old.get('preopen_mm',{}).get(key,40)))
            shifts=last['shifts_mm'].copy()
            yaw=last.get('grasp_yaw_deg',{}).copy()
            widths=last.get('preopen_mm',{}).copy()
            result=dict(last,items=[dict(name=last['target'],upright=last['target'] not in first['lying_names'])])
    for trial in range(len(attempts),64):
        last = result['items'][-1]
        name = last['name']
        tested[name].add((shifts.get(name,0),yaw.get(name),widths.get(name,40)))
        attempts.append(dict(failure=result['failure'],phase=result['phase'],target=name,
                             shifts_mm=shifts.copy(),grasp_yaw_deg=yaw.copy(),preopen_mm=widths.copy(),peak_pad_N=result['peak_pad_N']))
        c.write(REPORT/'retry'/f'{pid:05d}.json',c.dump(attempts)+'\n')
        move = next((v for v in candidates(last,result['failure']) if v not in tested[name]),None)
        if move is None:
            # If clearance is still insufficient after the normal candidate
            # sweep, allow a larger shift while keeping the pivot above CoM.
            from expert import DRINK_GEOM, DRINK_INSET
            if (not last['upright'] and (-10,None,34) not in tested[name] and
                any(r['target']==name and r['failure']=='approach_blocked' for r in attempts) and
                DRINK_GEOM[name][1]-DRINK_INSET[name]-.010 >= c.SCENE.model.body(name).ipos[2]+.008):
                move=(-10,None,34)
            else:
                break
        dist,angle,width = move
        widths.pop(name,None)
        if width!=40:
            widths[name]=width
        shifts.pop(name,None)
        yaw.pop(name,None)
        if dist:
            shifts[name] = dist
        if angle is not None:
            yaw[name] = angle
        info = c.prepare(c.SCENE,row)
        if (not info['clearance_met'] or info['mass']!=first['mass_scale'] or
            info['friction']!=first['fric_scale'] or info['clearance_mm']!=first['clearance_mm']):
            raise ValueError('Changed layout or physical parameters')
        rec = c.Record(c.SCENE,info)
        rec.cap_shift_mm = shifts.copy()
        rec.grasp_yaw_deg = yaw.copy()
        rec.preopen_mm = widths.copy()
        result = rec.run()
        print(f"id={pid} trial={trial+1} shift={shifts} yaw={yaw} opening={widths} {result['failure'] or 'ok'}",flush=True)
        if result['success']:
            return c.persist(row,info,rec,result,attempts,shifts,grasp_yaw_deg=yaw,preopen_mm=widths)
    raise ValueError(f"No solution for plan {pid}")


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--ids',type=int,nargs='+',help='Only finished, unresolved attempts')
    args=ap.parse_args()
    with (REPORT/'retry.lock').open('a') as lock:
        # An exclusive lock for each requested plan ID prevents concurrent retries.
        if not args.ids:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,pilot=plan()
        if not args.ids:
            with (REPORT/'simulate.lock').open('a') as producer:
                fcntl.flock(producer,fcntl.LOCK_SH|fcntl.LOCK_NB)
        todo=[r for r in rows if r['plan_id'] not in pilot and
              (args.ids is None or r['plan_id'] in args.ids) and read_meta(r) is None]
        retry_locks=[]
        for r in todo:
            item_lock=(REPORT/f"retry_{r['plan_id']:05d}.lock").open('a')
            fcntl.flock(item_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            retry_locks.append(item_lock)
        print('Retry IDs',[r['plan_id'] for r in todo],flush=True)
        with ProcessPoolExecutor(args.workers,initializer=c.setup,initargs=(False,)) as pool:
            futures=[pool.submit(replan,row) for row in todo]
            for future in as_completed(futures):
                future.result()
