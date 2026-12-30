"""Resume the frozen 1440 plan, copying the verified pilot without re-recording it."""
import argparse
import fcntl
import hashlib
import json
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import collect_pilot as c
import sampling_plan as sp

PILOT = c.ROOT
ROOT = PILOT.with_name('panda_ik_v2_A_1440')
REPORT = c.HERE.parents[2] / '04_训练结果/IK全量1440_20261230'
c.ROOT = ROOT


def lines(rows):
    return ''.join(c.dump(r)+'\n' for r in rows)


def plan():
    rows = sp.read_plan()
    sp.check(rows)
    sample = sp.pilot_rows(rows)
    if [json.loads(x) for x in (PILOT/'pilot.jsonl').read_text().splitlines()] != sample:
        raise ValueError('Mismatch with original pilot')
    path = ROOT/'plan.jsonl'
    if path.exists() and path.read_text()!=lines(rows):
        raise ValueError('Incompatible existing plan')
    if not path.exists():
        c.write(path, lines(rows))
    return rows, {r['plan_id'] for r in sample}


def copy_pilot(rows):
    checks = {}
    for row in rows:
        dst = c.directory(row)
        src = PILOT/dst.relative_to(ROOT)
        if not dst.exists():
            tmp = dst.with_suffix('.copy')
            shutil.copytree(src, tmp, dirs_exist_ok=True)
            tmp.rename(dst)
        for name in ('trajectory.h5','meta.json','action_blocks.h5','video.json','wrist_cam.mp4','global_cam.mp4'):
            source = hashlib.sha256((src/name).read_bytes()).hexdigest()
            if hashlib.sha256((dst/name).read_bytes()).hexdigest()!=source:
                raise ValueError(str(dst/name))
            checks[str((dst/name).relative_to(ROOT))] = source
    c.write(REPORT/'pilot_copy_sha256.json', c.dump(checks)+'\n')
    for path in (PILOT/'failures').glob('*.json'):
        target = ROOT/'failures'/path.name
        if not target.exists():
            c.write(target,path.read_text())
    print('Copied and verified',len(checks),'pilot files',flush=True)


def run_one(row, replan=True):
    result = c.simulate(row)
    if not result['success'] and replan:
        result = c.simulate(row, replan=True)
    return result


def schedule(rows, n, video=False):
    start = time.monotonic()
    count = 0
    with ProcessPoolExecutor(n, initializer=c.setup, initargs=(video,)) as pool:
        jobs = {pool.submit(c.render if video else run_one,r): r for r in
                sorted(rows,key=lambda r:-r['k_drinks'])}
        for i,job in enumerate(as_completed(jobs),1):
            row = jobs[job]
            try:
                r = job.result()
                count += int(r['success'])
                detail = (r['failure'] or 'ok')+(' replan' if r.get('replan_history') else '')
            except Exception:
                traceback.print_exc()
                detail = 'EXCEPTION'
            print(f"{'render' if video else 'simulate'} {i}/{len(jobs)} id={row['plan_id']} k={row['k_drinks']} {detail} {time.monotonic()-start:.1f}s",flush=True)
    return count


def stream_video(rows,n):
    """Use only atomically completed trajectories. Stop after the producer exits."""
    from concurrent.futures import wait, FIRST_COMPLETED
    pending = {r['plan_id']:r for r in rows if not (c.directory(r)/'video.json').is_file()}
    start, done = time.monotonic(), 0
    jobs = {}
    total = len(pending)
    with ProcessPoolExecutor(n,initializer=c.setup,initargs=(True,)) as pool:
        while pending or jobs:
            producing = False
            with (REPORT/'simulate.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError:
                    producing = True
            if len(jobs)<2*n:
                for pid,row in list(pending.items()):
                    meta = read_meta(row)
                    if meta:
                        jobs[pool.submit(c.render,meta)] = pid
                        del pending[pid]
                        if len(jobs)>=3*n:
                            break
            if jobs:
                completed,_ = wait(jobs,return_when=FIRST_COMPLETED)
                for job in completed:
                    r = job.result()
                    done += 1
                    print(f"render {done}/{total} id={jobs.pop(job)} k={r['k_drinks']} ok {time.monotonic()-start:.1f}s",flush=True)
            elif producing:
                time.sleep(.5)
            else:
                break
    if pending:
        print('Remaining simulations:', sorted(pending), flush=True)


def read_meta(row):
    dest = c.directory(row)
    path = dest/'meta.json'
    if not path.is_file():
        return None
    meta = json.loads(path.read_text())
    if any(meta[k]!=v for k,v in row.items()) or not meta['success'] or not (dest/'trajectory.h5').is_file():
        raise ValueError(str(dest))
    return meta


def finalize(rows):
    done, missing, no_video = [], [], []
    for row in rows:
        meta = read_meta(row)
        if meta is None:
            missing.append(row['plan_id'])
            continue
        dest = c.directory(row)
        if not all((dest/name).is_file() for name in ('video.json','global_cam.mp4','wrist_cam.mp4')):
            no_video.append(row['plan_id'])
        done.append(meta)
    print(f'IK {len(done)} of 1440, videos {len(done)-len(no_video)}, missing IDs {missing}', flush=True)
    if missing:
        raise SystemExit('Some simulations are incomplete')
    c.write(ROOT/'simulation.jsonl',lines(done))
    if no_video:
        raise SystemExit('Some videos are incomplete')
    c.write(ROOT/'manifest.jsonl',lines(done))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['simulate','copy','render','finalize'])
    ap.add_argument('--workers',type=int,default=None)
    ap.add_argument('--follow',action='store_true',help='Render as soon as simulation meta files appear')
    args = ap.parse_args()
    if not __debug__:
        ap.error('Run with assertions enabled')
    REPORT.mkdir(exist_ok=True,parents=True)
    lock = (REPORT/(args.stage+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (REPORT/'plan.lock').open('a') as plock:
        fcntl.flock(plock,fcntl.LOCK_EX)
        rows, pilot = plan()
    extra = [r for r in rows if r['plan_id'] not in pilot]
    assert len(extra)==1320
    if args.stage=='simulate':
        todo = [r for r in extra if not read_meta(r)]
        if todo and schedule(todo,args.workers or 16)!=len(todo):
            raise SystemExit('See failures and log')
    elif args.stage=='copy':
        copy_pilot([r for r in rows if r['plan_id'] in pilot])
    elif args.stage=='render':
        if args.follow:
            return stream_video(extra,args.workers or 6)
        todo = [m for r in extra if not (c.directory(r)/'video.json').exists() and (m:=read_meta(r))]
        if todo and schedule(todo,args.workers or 7,True)!=len(todo):
            raise SystemExit('Video error')
    else:
        finalize(rows)


if __name__=='__main__':
    main()
