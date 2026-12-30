"""Read-only inspection of the frozen 1440 Panda v2 / wrist A episodes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time

for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import audit_pilot as pilot
import h5py
import mujoco as mj
import numpy as np
import sampling_plan as sp
from show_layout import BASE, _seg_gap
from audit_pilot import require

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / '03_数据集/panda_ik_v2_A_1440'
REPORT = PROJECT / '04_训练结果/IK全量1440_20261230'
FROZEN = '79f411a4c6b7f98f95e24be68c778e4e2708852e57d75053c9bb645da2b71894'
sys.path.insert(0, str(PROJECT / '02_训练与评估'))
import panda_actions as pa

FILES = ('trajectory.h5', 'meta.json', 'video.json', 'global_cam.mp4', 'wrist_cam.mp4')
PILOT_FILES = (*FILES, pa.BLOCK_FILE)


def init_worker():
    pilot.ALLOWED_SHIFTS = (-10, -4, -2, 0, 2, 4)
    pilot.cv2.setNumThreads(1)


def episode_path(row):
    return f"episodes/k{row['k_drinks']}/ep_{row['plan_id']:05d}"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settled(scene, row):
    """Project the axes after settlement. Layout quotas refer to pre-settlement geometry."""
    segments = []
    m, d = scene.model, scene.data
    result = {}
    for i in row['combo_indices']:
        name = pilot.NAMES[i]
        radius, height = pilot.DRINK_GEOM[name]
        j = m.jnt_qposadr[m.body_jntadr[scene.drink_bids[i]]]
        a = d.qpos[j:j+2]
        R = np.empty(9)
        mj.mju_quat2Mat(R, d.qpos[j+3:j+7])
        axis = R.reshape(3, 3)[:2, 2]
        segments.append((a, a + height * axis, radius))
        if i == row['anchor']:
            grip = a + (height - pilot.DRINK_INSET[name]) * axis
            band = 'near' if np.linalg.norm(grip - BASE) < .53 else 'far'
            vec = axis if i in row['lying_indices'] else R.reshape(3, 3)[:2, 0]
            yaw = np.arctan2(vec[1], vec[0])
            result['region'] = ('neg_' if grip[1] < 0 else 'pos_') + band
            result['yaw_bin'] = int(np.floor((yaw + np.pi) / (np.pi / 2))) % 4
    gap = min((float(_seg_gap(a, b, c, d)) - r - s
               for (a, b, r), (c, d, s) in combinations(segments, 2)), default=None)
    result['gap_mm'] = None if gap is None else round(1000 * gap, 5)
    result['density'] = ('single' if gap is None else 'dense' if gap < .02 else
                         'wide' if gap >= .05 else 'normal')
    flags = [k for k in ('region', 'yaw_bin') if result[k] != row[k]]
    if row['clearance_goal'] not in ('free', result['density']):
        flags.append('clearance_goal')
    if gap is not None and gap < .005:
        flags.append('gap_below_5mm')
    result['flags'] = flags
    return result


def check_actions(h, meta, migrated):
    # read_blocks accepts raw fallback on older datasets. Require explicit blocks here.
    require(('action_blocks' in h) != migrated, '动作块存储位置错误')
    if not migrated:
        require(meta['action_schema'] == pa.SCHEMA, '动作格式与部署不一致')
    blocks, valid = pa.read_blocks(h)
    raw = h['audit/ctrl_2ms'][:]
    n = len(raw)
    require(n == int(valid.sum()) and n % 4 == 0, '2 ms 物理步数或 8 ms 周期不符')
    require(abs(meta['duration_s'] - n * pa.DT) < 1e-8, '物理总时长不符')
    require((raw[:, 7] >= 0).all() and (raw[:, 7] <= 255).all(), '高频夹爪控制超出范围')
    require(h['audit/phase_label'][-1] == b'home'
            and 4 * int(h['audit/phase_tick_8ms'][-1]) <= n - (n % pa.STEPS), '尾块未回到 HOME')
    flat = blocks.reshape(-1, 8)
    require(np.array_equal(flat[:n, :7], raw[:, :7].astype('f4'))
            and np.array_equal(flat[:n, 7], (raw[:, 7] / 255).astype('f4')), '动作块与逐步控制记录不同步')
    require(np.all(flat[n:] == flat[n-1]), '无效尾部未按末条指令填充')
    as_sent = flat[:n].astype('f8')
    as_sent[:, 7] *= 255.
    delta = np.abs(raw - as_sent)
    require(migrated or not delta.any(), '新采数据未达到部署精度下指令逐值一致')
    return dict(storage='sidecar' if migrated else 'embedded', steps=n, complete=n // pa.STEPS,
                tail=n % pa.STEPS, arm_max_rad=float(delta[:, :7].max()),
                gripper_max_raw=float(delta[:, 7].max()), exact=not delta.any())


def check_replan(root, row, meta):
    """Allow signed axial shifts and fixed yaw only after a logged failure on this layout."""
    history = meta.get('replan_history', [])
    shifts, yaws = meta.get('cap_shift_mm', {}), meta.get('grasp_yaw_deg', {})
    widths = meta.get('preopen_mm', {})
    targets = {pilot.NAMES[i] for i in row['order']}
    fallen = {pilot.NAMES[i] for i in row['lying_indices']}

    def bounds(offsets, rotations):
        require(all(n in fallen and v in pilot.ALLOWED_SHIFTS for n, v in offsets.items()),
                '偏移超限或目标并未横倒')
        require(all(n in targets and abs(v) <= (6 if n in fallen else 90)
                    for n, v in rotations.items()), '重试偏航超限')

    bounds(shifts, yaws)
    if history:
        path = root / 'failures' / f"{row['plan_id']:05d}.json"
        first = json.loads(path.read_text())
        require(not first['success'] and all(first[k] == v for k, v in row.items())
                and all(first[k] == meta[k] for k in ('mass_scale', 'fric_scale', 'clearance_mm'))
                and all(history[0][k] == first[k] for k in ('phase', 'failure'))
                and history[0]['target'] == first['items'][-1]['name'], '重试未对应原始失败布局')
        for trial in history:
            require(trial['target'] in targets and trial['failure'], '重试缺少失败依据')
            bounds(trial['shifts_mm'], trial.get('grasp_yaw_deg', {}))
    require((set(shifts) | set(yaws) | set(widths)) <= {r['target'] for r in history}, '抓点或偏航调整缺少重试记录')
    for item in meta['items']:
        name = item['name']
        approach = item['approach']
        require(approach['clearance_mm'] >= 4 and
                abs(approach['yaw_delta_deg']) <= (6 if name in fallen else 90), '下探净空不足或偏航超限')
        if name in yaws:
            require(approach['yaw_delta_deg'] == yaws[name], '下探偏航与指定重试角度不符')
        require(item.get('preopen_mm',40)==widths.get(name,40), '预收开度和目标不一致')
        if shifts.get(name)==-10:
            require(widths.get(name)==34 and any(t['target']==name and t['failure']=='approach_blocked'
                                                  for t in history), '延长的轴向偏移缺少密集下探记录')
        if name in widths:
            require(widths[name] in (38,35,34,32,29,26) and
                    item['scan_half_gap_mm']==widths[name]+.5 and
                    item['measured_half_gap_max_mm']<=item['scan_half_gap_mm'], '预收开度超出扫掠范围')
    return dict(retries=len(history), cap_shift_mm=shifts, grasp_yaw_deg=yaws, preopen_mm=widths)


def inspect(root, row, meta, copy_hashes):
    pid = row['plan_id']
    rel = episode_path(row)
    folder = root / rel
    migrated = pid in sp.PILOT_IDS
    require(meta['rel_path'] == rel, '清单轨迹路径异常')
    result = pilot.inspect((root, row, meta))
    result.update(seed=row['seed'], rel_path=rel)
    result.update(check_replan(root, row, meta))
    expected = set(PILOT_FILES if migrated else FILES)
    files = {p.name for p in folder.iterdir() if p.is_file()}
    require(files == expected, f'文件缺失或多余 {sorted(files ^ expected)}')
    if migrated:
        for filename in expected:
            require(sha(folder / filename) == copy_hashes[filename], f'试采副本内容变化 {filename}')
    require(meta['scene_xml'] == 'supermarket_panda_v2.xml' and meta['failure'] is None
            and meta['phase'] == 'home' and meta['prefilled'] == row['prefilled_indices'], '场景或阶段异常')
    scene = pilot.get_scene()
    info = pilot.prepare(scene, row)
    pa.validate_model(scene.model)
    require(info['clearance_met'] and info['clearance_mm'] == meta['clearance_mm']
            and info['mass'] == meta['mass_scale'] and info['friction'] == meta['fric_scale'],
            '净空、质量或摩擦系数与计划种子不一致')
    with h5py.File(folder / 'trajectory.h5', 'r') as h:
        require(np.allclose(h['audit/qvel'][0], scene.data.qvel, atol=1e-9, rtol=0), '初始速度不一致')
        result['actions'] = check_actions(h, meta, migrated)
        for name,width in result['preopen_mm'].items():
            a = h['audit']
            rank = row['order'].index(pilot.NAMES.index(name))+1
            i, = np.flatnonzero((a['phase_item_index'][:]==rank) & (a['phase_label'][:]==b'descend'))
            start, end = a['phase_tick_8ms'][i:i+2]*4
            require(not a['pad_N_2ms'][start:end].any(), '预收下探期间提前接触')
            require(np.allclose(a['ctrl_2ms'][start:end,7],width*255./40.,atol=1e-5,rtol=0), '预收命令不符')
            require(a['qpos'][start//48+1:end//48+1,7:9].max()*1000.<=width+.5, '预收实测开度超限')
    result['settled'] = settled(scene, row)
    return result


def inventory(root, plan, copies, errors):
    def lines(filename):
        return [json.loads(x) for x in (root / filename).read_text().splitlines() if x.strip()]
    if lines('plan.jsonl') != plan:
        errors.append('计划快照与冻结的 1,440 条计划不同')
    manifest = lines('manifest.jsonl')
    if lines('simulation.jsonl') != manifest:
        errors.append('仿真清单与最终视频清单不一致')
    for key in ('plan_id', 'episode_id', 'seed', 'rel_path'):
        if len({row[key] for row in manifest}) != len(manifest):
            errors.append(f'清单中 {key} 存在重复')
    index = {m['plan_id']: m for m in manifest}
    ids = {r['plan_id'] for r in plan}
    if not index.keys() <= ids:
        errors.append(f'未计划的编号 {sorted(index.keys() - ids)}')
    expected = {episode_path(p) for p in plan}
    found = {str(p.relative_to(root)) for p in (root / 'episodes').glob('*/ep_*') if p.is_dir()}
    if found != expected:
        errors.append(f'磁盘轨迹目录异常 {sorted(found ^ expected)}')
    if set(copies) != {f"{episode_path(row)}/{name}" for row in sp.pilot_rows(plan) for name in PILOT_FILES}:
        errors.append('试采原文件校验清单不完整')
    first = []
    for f in sorted((root / 'failures').glob('*.json')):
        record = json.loads(f.read_text())
        i = record['plan_id']
        first.append({k: record[k] for k in ('plan_id', 'seed', 'phase', 'failure')})
        if (i not in ids or f.stem != f'{i:05d}' or record['success'] or not record['failure']
                or any(record[k] != v for k, v in plan[i].items())):
            errors.append(f'首次失败日志与原布局不符 {f.name}')
    if {r['plan_id'] for r in first if r['plan_id'] in index} != {
            i for i, m in index.items() if m.get('replan_history')}:
        errors.append('首次失败编号与成功示范的重试记录不一致')
    return index, first


def summarize(checked, plan, first, errors):
    # Reuse the original pilot metrics, replacing the pilot's fixed episode-count test.
    summary = pilot.summary(checked, plan, first, errors)
    valid = [r for r in checked if not r['issues']]
    ids = {r['plan_id'] for r in valid}
    rows = [r for r in plan if r['plan_id'] in ids]
    summary['subsets'] = len({tuple(r['combo_indices']) for r in rows})
    summary['configs'] = len({(tuple(r['combo_indices']), r['n_lying']) for r in rows})
    summary['prefilled'] = sum(len(r['prefilled_indices']) for r in rows)
    summary['fallen'] = sum(r['n_lying'] for r in rows)
    summary['replans'] = sum(bool(r['retries']) for r in valid)
    summary['signed_shifts_mm'] = dict(Counter(v for r in valid for v in r['cap_shift_mm'].values()))
    summary['preopen_mm'] = dict(Counter(v for r in valid for v in r['preopen_mm'].values()))
    summary['fixed_yaw_deg'] = dict(Counter(v for r in valid for v in r['grasp_yaw_deg'].values()))
    summary['first_failure_types'] = dict(Counter(r['failure'].split()[0] for r in first))
    summary['actions'] = {}
    for storage in ('sidecar', 'embedded'):
        acts = [r['actions'] for r in valid if r['actions']['storage'] == storage]
        summary['actions'][storage] = dict(
            episodes=len(acts), exact_episodes=sum(a['exact'] for a in acts),
            steps=sum(a['steps'] for a in acts), complete=sum(a['complete'] for a in acts),
            tail_steps=sum(a['tail'] for a in acts), tails=sum(bool(a['tail']) for a in acts),
            arm_max_rad=max((a['arm_max_rad'] for a in acts), default=0.),
            gripper_max_raw=max((a['gripper_max_raw'] for a in acts), default=0.))
    layouts = [r['settled'] for r in valid]
    summary['settled'] = {k: dict(Counter(x[k] for x in layouts)) for k in ('region', 'yaw_bin', 'density')}
    summary['settled']['gap_mm'] = pilot.stats([x['gap_mm'] for x in layouts if x['gap_mm'] is not None])
    summary['settled']['flags'] = dict(Counter(f for x in layouts for f in x['flags']))
    summary['accepted_by_batch'] = dict(pilot=sum(i in sp.PILOT_IDS for i in ids),
                                        new=sum(i not in sp.PILOT_IDS for i in ids))
    summary['passed'] = (len(ids) == len(checked) == len(plan) == 1440 and not errors
        and summary['accepted_labels'] == 728 and summary['configs'] == 255 and summary['subsets'] == 63
        and summary['accepted_items'] == 5040 and summary['fallen'] == 2520 and summary['prefilled'] == 1800
        and summary['videos'] == 2880 and summary['decoded'] == 2 * summary['frames']
        and summary['rerendered'] == 10080 and summary['actions']['embedded']['exact_episodes'] == 1320
        and summary['actions']['sidecar']['episodes'] == 120)
    return summary


def markdown(s):
    status = '通过' if s['passed'] else '未通过'
    lines = ['# 六商品全量数据质检', '',
        f"**整体{status}**。清单已检查 {s['checked']:,} 场，合格 {s['accepted']:,} / 1,440 场，"
        f"包含 {s['accepted_items']:,} 次抓放，覆盖 {s['accepted_labels']} 种直立与横倒状态、"
        f"{s['configs']} 种子集和横倒数配置、{s['subsets']} 个商品子集。",
        f"首次仿真失败记录共 {len(s['first_failures'])} 场，合格轨迹中有 {s['replans']} 场经过重试。"
        "这里统计采集文件和记录状态，独立物理回放见单独报告。", '',
        '## 相机与动作', '',
        f"- 共 {s['frames']:,} 组观测和 {s['steps']:,} 个物理步。逐帧解码 {s['videos']:,} 路双相机视频，"
        f"共 {s['decoded']:,} 张 RGB 图像，按路比较编码前后整段 RGB 字节的 SHA-256。"
        f"检查 96 ms 时间戳和黑屏，最长完全重复 {s['longest_repeat']} 帧，连续 12 帧算异常。",
        f"- 用原种子验证初态、光照、相机和物理参数，独立渲染每件商品末个闭爪观测，"
        f"共 {s['rerendered']:,} 张。单通道最大偏差 {s['rerender_peak']}，全图平均绝对偏差最高 {s['rerender_mae']:.6f}。"
        "标准为单通道偏差不超过 1 且全图平均绝对偏差小于 0.001。",
        "- 将所有 48×8 的 FP32 动作块与 2 ms 控制记录比对，复核归一化、观测对应关系和尾块长度。"
        "末尾不满 48 步的 HOME 片段按有效步数统计。试采数据另核对六个文件的原始校验值。",
        '', '| 数据 | 场次 | 物理步 | 完整块 | 尾块 | 有效尾步 | 关节最大差 (rad) | 夹爪最大差 (0–255) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, name in [('sidecar', '试采'), ('embedded', '新增')]:
        a = s['actions'][key]
        lines.append(f"| {name} | {a['episodes']} | {a['steps']:,} | {a['complete']:,} | {a['tails']} | "
                     f"{a['tail_steps']:,} | {a['arm_max_rad']:.4g} | {a['gripper_max_raw']:.4g} |")
    lines += ['', '## 抓放记录', '',
        f"逐件检查直立优先、横倒扶正再握、提升搬运、承托放置、预摆稳定性及收臂。"
        f"闭爪期间双侧各达 1 N 的商品在 2 ms 记录中为 {s['close_touch_raw']:,} 件，"
        f"在 96 ms 观测中为 {s['close_touch']:,} 件。搬运时双触达标的观测为 "
        f"{s['carry_touch']:,}/{s['carry_frames']:,} 帧。高频记录中 {s['carry_weak_items']:,} 件出现过"
        f"至少一侧低于 1 N，最长连续 {s['longest_weak_ms']} ms。",
        '', '| 指标 | 最小 | 中位 | P95 | 最大 |', '|---|---:|---:|---:|---:|']
    for k, label in [('aim_mm', '专家闭爪前 TCP 偏差 (mm)'), ('sampled_aim_mm', '下探末帧 TCP 偏差 (mm)'),
                     ('final_xy_mm', '末帧水平货位误差 (mm)'), ('support_N', '释放前承托力 (N)'),
                     ('peak_N', '逐场指垫峰值 (N)'), ('max_ik_mm', '逐场最大 IK 位置残差 (mm)')]:
        if s['metrics'][k]:
            lines.append('| ' + label + ' | ' + ' | '.join(f'{x:.4f}' for x in s['metrics'][k].values()) + ' |')
    lines += ['', '## 通过的样本分布', '', '| 件数 | 场次 | 件次 | 横倒 | 观测组数 |', '|---:|---:|---:|---:|---:|']
    for k in s['by_k']:
        lines.append('| {k} | {episodes} | {items} | {fallen} | {frames} |'.format(**k))
    lines += ['', '| 商品 | 直立 | 横倒 | 预摆 |', '|---|---:|---:|---:|']
    for sku in s['by_sku']:
        lines.append('| {name} | {upright} | {fallen} | {prefilled} |'.format(**sku))
    flags = s['settled']['flags']
    lines += ['', f"空间配额按生成布局统计。自然沉降后复测，{flags.get('region',0)} 场锚点跨区，"
             f"{flags.get('yaw_bin',0)} 场朝向跨区，{flags.get('clearance_goal',0)} 场密度跨档，"
             f"{flags.get('gap_below_5mm',0)} 场商品轴线投影包络间隙低于 5 mm。"
             "这些变化单独记录，包络间隙不能直接代表实体接触。",
             '', '[逐场结果](cases.jsonl) · [指标汇总](summary.json) · [异常和复查清单](issues.json)', '']
    return '\n'.join(lines)


def save(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--out', type=Path, default=REPORT / 'audit')
    ap.add_argument('--copies', type=Path, default=REPORT / 'pilot_copy_sha256.json')
    ap.add_argument('--jobs', type=int, default=8)
    args = ap.parse_args()
    if not __debug__ or args.jobs < 1:
        ap.error('需要启用断言并指定正数进程数')
    root, out = args.root.resolve(), args.out.resolve()
    require(root not in (out, *out.parents), '报告需保存至数据集之外')
    t0 = time.monotonic()
    require(sha(sp.PLAN) == FROZEN, '冻结配额表变化')
    plan = sp.read_plan()
    sp.check(plan)
    copies = json.loads(args.copies.read_text())
    errors, checked = [], []
    index, first = inventory(root, plan, copies, errors)
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker) as pool:
        futures = {}
        for p in sorted(plan, key=lambda r: -r['k_drinks']):
            pid = p['plan_id']
            if pid in index:
                hashes = {name: copies.get(f"{episode_path(p)}/{name}") for name in PILOT_FILES}
                futures[pool.submit(inspect, root, p, index[pid], hashes)] = p
        for j, job in enumerate(as_completed(futures), 1):
            p = futures[job]
            try:
                row = job.result()
            except Exception as ex:
                row = dict(plan_id=p['plan_id'], seed=p['seed'], k=p['k_drinks'],
                           videos={}, issues=[f'{type(ex).__name__} {ex}'])
            checked.append(row)
            if row['issues'] or j % 20 == 0 or j == len(futures):
                print(f"{j}/{len(futures)} id={row['plan_id']} {time.monotonic()-t0:.1f}s",
                      row['issues'] or 'ok', flush=True)
    checked.sort(key=lambda r: r['plan_id'])
    s = summarize(checked, plan, first, errors)
    issues = dict(errors=errors, missing=s['missing'], rejected={r['plan_id']: r['issues'] for r in checked if r['issues']},
        first_failures=first, settled={r['plan_id']: r['settled'] for r in checked if r.get('settled', {}).get('flags')},
        touch_samples=[dict(plan_id=r['plan_id'], **i) for r in checked for i in r.get('items', [])
                       if not i['close_touch'] or i['dual_frames'] != i['carry_frames']])
    for name, data in (('summary', s), ('issues', issues)):
        save(out / (name + '.json'), json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    save(out / 'cases.jsonl', ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in checked))
    save(out / '质检.md', markdown(s))
    print(f"passed={s['passed']} accepted={s['accepted']} rejected={s['rejected']} missing={s['missing']} errors={errors}")
    print(out / '质检.md')
    return int(not s['passed'])


if __name__ == '__main__':
    sys.exit(main())
