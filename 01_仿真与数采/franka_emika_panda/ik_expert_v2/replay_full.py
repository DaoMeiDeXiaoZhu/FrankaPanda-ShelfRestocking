"""Headless acceptance of all 1,440 saved IK v2 demonstrations via Scene.advance.

No expert, policy, fallback to raw commands, or writes to the dataset. Both the
pilot sidecars and the embedded actions use panda_ctrl_2ms_v1. The pilot
rollout and full_check implementation are reused without changing thresholds.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

import replay_blocks as rb
from replay_blocks import ROOT, SCHEMA, STEPS, BLOCK_FILE, h5py, mj, np
from panda_actions import read_blocks, encode_blocks
from sampling_plan import read_plan, PILOT_IDS

DATA = ROOT / '03_数据集/panda_ik_v2_A_1440'
OUT = ROOT / '04_训练结果/IK全量1440_20261230/replay'
DELTAS = ('max_q_command_delta', 'max_g_command_delta', 'max_pad_delta',
          'qpos_max_abs_delta', 'arm_max_abs_delta_rad')


def tasks(root):
    """Validate membership before replay. Never filter failed or missing rows."""
    plan = read_plan()
    if (len(plan) != 1440 or [p['plan_id'] for p in plan] != list(range(1440))
            or len({p['seed'] for p in plan}) != len(plan)
            or list(map(json.loads, (root/'plan.jsonl').read_text().splitlines())) != plan):
        raise ValueError('Expected the frozen 1,440-case schedule')
    rows = sorted(map(json.loads, (root/'manifest.jsonl').read_text().splitlines()),
                  key=lambda r: r['plan_id'])
    if len(rows) != len(plan):
        raise ValueError(f'Need 1440 episodes, got {len(rows)}')
    jobs = []
    for p, r in zip(plan, rows, strict=True):
        pid = p['plan_id']
        rel = f"episodes/k{p['k_drinks']}/ep_{pid:05d}"
        if (any(r[k] != v for k, v in p.items()) or r['rel_path'] != rel
                or r['episode_id'] != pid or not r['success']):
            raise ValueError(f'Manifest mismatch for plan {pid}')
        jobs.append((root/rel, p, r['num_frames']))
    return sorted(jobs, key=lambda j: -j[2])


def evaluate(path, row, frames):
    pilot = row['plan_id'] in PILOT_IDS
    source = path / 'trajectory.h5'
    with h5py.File(source, 'r') as f:
        identity = dict(episode_id=row['plan_id'], seed=row['seed'], num_frames=frames,
                        drink_model='v2', scene_xml='supermarket_panda_v2.xml',
                        wrist_profile='A', wrist_tilt_deg=37, wrist_fovy_deg=75)
        if any(f.attrs[k] != v for k, v in identity.items()):
            raise ValueError('Episode identity, scene or wrist camera mismatch')
        # read_blocks can synthesize targets from raw controls for other uses.
        # Explicitly require the recorded action file/group before calling it.
        if (('action_blocks' in f) == pilot or (path/BLOCK_FILE).is_file() != pilot
                or (not pilot and f.attrs['action_schema'] != SCHEMA)):
            raise ValueError('Expected a pilot sidecar or new embedded controls')
        labels, valid = read_blocks(f)

    trace = rb.rollout(row, labels, valid, SCHEMA)
    tr, qpos, inputs, pads = trace
    if not np.array_equal(qpos[STEPS-1::STEPS], tr['q'][1:]):
        raise ValueError('Physics and observation clocks disagree')

    # Only after the entire independent rollout read audit states and phases.
    s = rb.score(row, path, trace)
    with h5py.File(source, 'r') as f:
        a = f['audit']
        ctrl = a['ctrl_2ms'][:]
        expected, lengths = encode_blocks(ctrl)
        if not np.array_equal(valid, lengths) or not np.array_equal(labels, expected):
            raise ValueError('Saved blocks are not the FP32 encoding of the collected controls')
        if a['pad_N_2ms'].shape != pads.shape or not np.isfinite(pads).all():
            raise ValueError('Invalid tactile trace')
        differences = {
            'command_mismatch_steps': (inputs != ctrl).any(axis=1),
            'pad_mismatch_steps': (pads != a['pad_N_2ms'][:]).any(axis=1),
            'qpos_mismatch_frames': (tr['q'] != a['qpos'][:]).any(axis=1),
        }
    s.update({k: int(v.sum()) for k, v in differences.items()})
    s.update(full_blocks=len(tr['q'])-1, tail_steps=len(inputs) % STEPS,
             exact_record_match=all(not v.any() for v in differences.values()),
             pad_max_abs_delta_N=s['max_pad_delta'])
    return s


def one(job):
    path, row, frames = job
    out = dict(row, source='pilot' if row['plan_id'] in PILOT_IDS else 'new')
    try:
        s = evaluate(path, row, frames)
        json.dumps(s, allow_nan=False)
        out['blocks'] = s
    except Exception as exc:
        out['error'] = f'{type(exc).__name__}: {exc}'
    return out


def stats(rows):
    counts = rb.overview(rows, 'blocks')
    valid = [r['blocks'] for r in rows if 'blocks' in r]
    items = [it for s in valid for it in s['items'].values()]
    fallen = [it for it in items if not it['standing']]
    for key in ('physics_steps', 'frames', 'full_blocks', 'tail_steps', 'tail_ok', 'full_check',
                'command_mismatch_steps', 'pad_mismatch_steps', 'qpos_mismatch_frames', 'exact_record_match'):
        counts[key] = sum(s[key] for s in valid)
    for key in DELTAS:
        counts[key] = max((s[key] for s in valid), default=None)
    counts.update(
        failed_full_check=[r['plan_id'] for r in rows if not r.get('blocks', {}).get('full_check')],
        failed_process=[r['plan_id'] for r in rows if not r.get('blocks', {}).get('sequence_and_pose_complete')],
        full_check_rate=counts['full_check']/len(rows),
        tail_cases=sum(s['tail_steps'] > 0 for s in valid),
        strict_slots=sum(it['strict_slot'] for it in items),
        carry_upright=sum(it['carry_upright'] for it in items),
        fallen_lock_bilateral=sum(it['bilateral_last_sample']['lock'] for it in fallen))
    for key, values in [('final_slot_xy_mm', [it['final_slot_xy_mm'] for it in items]),
                        ('fallen_lock_deg', [it['tilt_deg_last_sample']['lock'] for it in fallen])]:
        counts[key] = (dict(zip(('median', 'p95', 'max'), np.percentile(values, [50,95,100]).tolist()))
                       if values else None)
    return counts


def save(rows, root, out):
    rows.sort(key=lambda r: r['plan_id'])
    total = stats(rows)
    total['by_k'] = {k: stats([r for r in rows if r['k_drinks'] == k]) for k in range(1,7)}
    total['by_source'] = {key: stats([r for r in rows if r['source'] == key]) for key in ('pilot', 'new')}
    summary = dict(action_schema=SCHEMA, mujoco=mj.__version__, policy_inference=False,
                   manifest_sha256=hashlib.sha256((root/'manifest.jsonl').read_bytes()).hexdigest(),
                   episodes=len(rows), errors=sum('error' in r for r in rows), blocks=total,
                   full_blocks=total['full_blocks'], tail_steps=total['tail_steps'],
                   definitions=dict(
                       full_check='Unchanged replay_blocks.score full_check, including HOME tail.',
                       exact_record_match='2 ms actuator controls and fingertip pressures, 96 ms qpos.',
                       max_g_command_delta='Gripper actuator units, range 0 to 255.',
                       source='pilot: FP64 recording with FP32 sidecar. new: FP32 commands embedded.'))
    with (out/'cases.jsonl.tmp').open('w') as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    keys = ('plan_id', 'seed', 'source', 'k_drinks', 'n_lying', 'error')
    cols = ('full_check', 'complete', 'sequence_and_pose_complete', 'strict_pose_complete',
            'ordered', 'stable_slots', 'prefilled_stable', 'returned_home', 'tail_ok',
            'frames', 'physics_steps', 'full_blocks', 'tail_steps', 'peak_pad_N',
            'exact_record_match', 'command_mismatch_steps', 'pad_mismatch_steps',
            'qpos_mismatch_frames', *DELTAS)
    with (out/'cases.csv.tmp').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow((*keys, 'prefilled', *cols))
        for r in rows:
            writer.writerow([*(r.get(k) for k in keys), len(r['prefilled_indices']),
                             *(r.get('blocks', {}).get(k) for k in cols)])
    (out/'summary.json.tmp').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    for filename in ('cases.jsonl', 'cases.csv', 'summary.json'):
        (out/(filename+'.tmp')).replace(out/filename)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--root', type=Path, default=DATA)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error('Use a positive worker count')
    jobs = tasks(args.root)
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    rows = []
    passed = 0
    with ProcessPoolExecutor(args.workers, initializer=rb.init) as pool:
        for job in as_completed([pool.submit(one, j) for j in jobs]):
            r = job.result()
            rows.append(r)
            ok = r.get('blocks', {}).get('full_check', False)
            passed += ok
            if not ok or len(rows) % 10 == 0:
                print(f"{len(rows)}/{len(jobs)}  passed={passed}  id={r['plan_id']}  "
                      f"ok={ok}  {time.monotonic()-start:.1f}s", r.get('error', ''), flush=True)
    summary = save(rows, args.root, args.out)
    s = summary['blocks']
    print({k:s[k] for k in ('cases', 'evaluated', 'full_check', 'failed_full_check',
                             'physics_steps', 'exact_record_match', 'peak_pad_N')}, flush=True)
    if summary['errors'] or s['full_check_rate'] < .99:
        raise SystemExit('Errors or strict success rate below 99%. See cases.jsonl')
    new = s['by_source']['new']
    if new['exact_record_match'] != new['cases']:
        raise SystemExit('New recordings have nonzero deviations. See cases.csv')


if __name__ == '__main__':
    main()
