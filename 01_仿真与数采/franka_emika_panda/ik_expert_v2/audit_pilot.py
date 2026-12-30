"""Read-only check of the 120-scene Panda v2 / wrist A pilot. No expert runs or writes to episodes."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

os.environ.update(PANDA_DRINK_MODEL="v2", MUJOCO_GL="egl", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import cv2
import h5py
import numpy as np

PANDA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANDA))
from demo_all6_panda_upright import DRINK_SPECS, DRINK_GEOM, DRINK_INSET, PANDA_HOME, PANDA_SHELF_SLOTS
from collect_panda_supermarket_dataset import PandaEpisodeCollector
from show_layout import prepare
import mujoco as mj

NAMES = [s[0] for s in DRINK_SPECS]
LABELS = [s[1] for s in DRINK_SPECS]
SLOTS = np.asarray([PANDA_SHELF_SLOTS[n] for n in NAMES])
CAMS = ('global_cam', 'wrist_cam')
DT = .096
ALLOWED_SHIFTS = (0, 2, 4)
SCENE = None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def get_scene():
    """Build a renderer once per worker, independent from the collector's rendering process."""
    global SCENE
    if SCENE is None:
        cv2.setNumThreads(1)
        SCENE = PandaEpisodeCollector(img_size=256, record_every=12)
        m = SCENE.model
        cam = m.camera("wrist_cam")
        R = np.empty(9)
        mj.mju_quat2Mat(R, cam.quat)
        a = np.deg2rad(37)
        require(SCENE.scene_xml == "supermarket_panda_v2.xml" and cam.fovy[0] == 75 and
                np.allclose(cam.pos, [.054, 0., .052]) and
                np.allclose(-R.reshape(3, 3)[:, 2], [-np.sin(a), 0., np.cos(a)]), '当前场景并非 v2 方案 A')
    return SCENE


def video(path, t, refs):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    count = still = longest = 0
    last = None
    errors = {}
    digest = hashlib.sha256()
    try:
        require(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-1/DT) < 1e-5, '无法读取或帧率异常')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            require(frame.shape == (256, 256, 3) and frame.dtype == np.uint8, 'RGB 尺寸或类型异常')
            require(count < t and abs(cap.get(cv2.CAP_PROP_POS_MSEC)-count*96) < .1, f'第 {count} 帧时间戳异常')
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            digest.update(rgb)
            lo, hi = cv2.minMaxLoc(frame.reshape(-1))[:2]
            require(hi-lo > 3, f'第 {count} 帧纯色或黑屏')
            still = still+1 if last is not None and np.array_equal(frame, last) else 1
            longest = max(longest, still)
            if count in refs:
                diff = cv2.absdiff(rgb, refs[count])
                errors[count] = dict(max_abs=int(diff.max()), mean_abs=round(float(diff.mean()), 6))
            count += 1
            last = frame
    finally:
        cap.release()
    require(count == t, f'解码帧数 {count}，应为 {t}')
    require(longest < 12, f'连续 {longest} 帧完全相同，疑似冻结')
    return dict(frames=count, longest_repeat=longest, checks=errors, rgb_sha256=digest.hexdigest())


def check_h5(h, meta, plan, result):
    t = meta["num_frames"]
    def read(name, shape):
        data = h[name][:]
        require(data.shape == shape, f'{name} 形状 {data.shape} 应为 {shape}')
        if data.dtype.kind != "S":
            require(np.isfinite(data).all(), f'{name} 含 NaN 或 Inf')
        return data

    for k, expected in meta.items():
        raw = h.attrs[k]
        value = json.loads(raw) if isinstance(expected, (dict,list)) or expected is None else raw
        require(value == expected, f'HDF5 属性 {k} 与清单不一致')
    stamps = read('timestamp_s', (t,))
    require(np.allclose(stamps, DT*np.arange(t), rtol=0, atol=1e-7), '时间戳间隔应为 96 ms')
    scene = get_scene()
    m, d = scene.model, scene.data
    info = prepare(scene, plan)
    require(info['clearance_actual'] == meta['clearance_actual'], '空间密度与种子复现结果不符')
    for k in ('cam_pos','cam_quat','cam_fovy','light_diffuse','light_specular','light_pos'):
        require(np.allclose(h['audit/'+k][:], getattr(m,k), rtol=0, atol=1.e-10), f'相机或光照与原种子不符 {k}')
    q = read('audit/qpos', (t, m.nq))
    read('audit/qvel', (t, m.nv))
    require(np.allclose(q[0], d.qpos, atol=1e-6, rtol=0), '初始位姿与计划种子不符')
    n = len(h['audit/ctrl_2ms'])
    require(48*(t-1) <= n < 48*t, '物理步数与观察帧数不匹配')
    ctrl = read('audit/ctrl_2ms', (n, 8))
    forces = read('audit/pad_N_2ms', (n, 2))
    obs = read('observation/robot_state/joint_positions', (t, 7))
    grip = read('observation/robot_state/gripper_position', (t, 1))[:, 0]
    pads = read('observation/tactile/fingertip_pressure', (t, 2))
    cmd = read('action/joint_position', (t, 7))
    opening = read('action/gripper_position', (t, 1))[:, 0]
    phase = read('audit/phase', (t,)).astype('U')
    target = read('audit/target', (t,))
    e = len(h['audit/phase_tick_8ms'])
    ticks = read('audit/phase_tick_8ms',(e,))
    stages = read('audit/phase_label',(e,)).astype('U')
    ranks = read('audit/phase_item_index',(e,))
    require(ticks[0] == 0 and (np.diff(ticks)>0).all() and ticks[-1]*4 < n, '阶段时间戳异常')
    # Events refer to the beginning of an interval. Recorded samples follow its final substep.
    idx = np.searchsorted(ticks, np.arange(1,t)*12, side='left')-1
    require(np.array_equal(stages[idx], phase[1:]), '阶段标签与 8 ms 事件不符')
    ids = np.array([-1 if s=='home' else plan['order'][r-1] for s,r in zip(stages,ranks)])
    require(np.array_equal(ids[idx], target[1:]), '目标编号与 8 ms 事件不符')
    require(np.allclose(obs, q[:, :7], atol=2e-6, rtol=0), '关节观测偏离物理位姿')
    require(np.allclose(grip, np.clip(q[:, 7:9].sum(1)/.08, 0, 1), atol=1e-6), '开度与关节状态不符')
    require(np.all((grip>=0)&(grip<=1)&(opening>=0)&(opening<=1)), '开度超出 [0, 1]')
    require(np.all((cmd>=m.jnt_range[:7,0]-1e-6)&(cmd<=m.jnt_range[:7,1]+1e-6)), '关节位置指令越界')
    require(np.all((obs>=m.jnt_range[:7,0]-.005)&(obs<=m.jnt_range[:7,1]+.005)), '关节状态越界')
    require(np.max(abs(np.diff(cmd, axis=0))) <= 1.80001*DT, '采样动作超速')
    require(np.max(abs(ctrl[47::48,:7]-cmd[1:])) <= .01501, '积分补偿超出 0.015 rad')
    require(np.allclose(ctrl[47::48,7]/255, opening[1:], atol=1e-6), '夹爪命令与高频控制不同步')
    require(np.allclose(forces[47::48], pads[1:], atol=1e-5), '触觉与高频读数不同步')
    require(forces.min() >= 0 and forces.max() <= 100 and pads.min() >= 0, '触觉读数越界')
    require(abs(forces.max()-meta['peak_pad_N']) < .002, '高频峰值与清单不符')
    require(np.linalg.norm(obs[0]-PANDA_HOME) <= .03 and np.linalg.norm(obs[-1]-PANDA_HOME) <= .03
            and grip[-1] > .98, '起点或收臂状态异常')
    result.update(steps=n, frame_count=t, stage_frames=dict(Counter(phase.tolist())),
                  peak_N=float(forces.max()), speed_rad_s=meta['max_cmd_rad_s'], max_ik_mm=meta['max_ik_mm'])
    require(result['speed_rad_s'] <= 1.80001 and result['max_ik_mm'] <= 1.001, '高频速度或 IK 误差越界')

    # Use the saved seven free-body coordinates, not the success flag, to check placement.
    base = np.array([m.jnt_qposadr[m.body_jntadr[i]] for i in scene.drink_bids])
    obj = q[:, base[:, None]+np.arange(7)]
    require(np.allclose(np.linalg.norm(obj[:,:,3:], axis=-1), 1, atol=1e-6), '商品四元数异常')
    up = 1-2*(obj[:,:,4]**2+obj[:,:,5]**2)
    offsets = obj[:,:,:3]-SLOTS
    xy = np.linalg.norm(offsets[:,:,:2], axis=-1)
    on_shelf = (xy <= .020) & (abs(offsets[:,:,2]) <= .005) & (up >= .985)
    require(on_shelf[:, plan['prefilled_indices']].all(), '货架预摆商品中途偏离')
    require(on_shelf[-4:, plan['order']].all(), '收臂末 4 帧存在未放稳商品')
    require([i for i in plan['combo_indices'] if up[0,i]<.85] == plan['lying_indices'], '初始横倒商品错误')
    require(len(meta['items']) == plan['k_drinks'], '专家日志商品数量错误')
    require([int(x) for x, _ in groupby(target) if x >= 0] == plan['order'], '抓取顺序与目标编号不符')
    require(phase[-1] == 'home' and np.all(target[phase=='home']==-1), 'HOME 标注有误')
    result['items'] = []
    indices = set()
    for rank, (i, item) in enumerate(zip(plan['order'], meta['items']),1):
        active = target == i
        fallen = i in plan['lying_indices']
        required = ['approach','descend','close','lift'] + (['pivot','lock'] if fallen else []) + [
            'carry','lower','support','release','withdraw']
        got = [k for k, _ in groupby(phase[active]) if k != 'verify']
        require(got == required, f'{LABELS[i]} 阶段不符 {got}')
        require(item['name']==NAMES[i] and item['upright']==(not fallen), '专家物品或初始姿态不符')
        require(0 <= item['aim_mm'] <= 2 and item['support_N'] >= .25, '闭合前误差或承托异常')
        carry = active & (phase=='carry')
        close = active & (phase=='close')
        def force_window(name):
            event, = np.flatnonzero((ranks==rank)&(stages==name))
            start, end = ticks[event:event+2]*4
            return forces[start:end].min(axis=1) >= 1
        close_raw, carry_raw = force_window('close'), force_window('carry')
        require(close_raw.any(), f'{LABELS[i]} 整个闭爪阶段没有双触')
        weak_steps = int((~carry_raw).sum())
        longest_weak = max((len(list(g)) for ok,g in groupby(carry_raw) if not ok), default=0)
        touch = (pads.min(axis=1) >= 1)
        dual = touch[carry]
        require(any(len(list(g)) >= 3 for ok, g in groupby(dual) if ok), f'{LABELS[i]} 搬运无连续双触')
        require(up[carry,i].min() > .95 and obj[carry,i,2].max()-obj[0,i,2] >= .10, f'{LABELS[i]} 提升或扶正异常')
        require(on_shelf[np.flatnonzero(active)[-1]:, i].all(), f'{LABELS[i]} 放置后未持续稳定')
        # Independently recompute the TCP offset at the last recorded pre-close observation.
        j = np.flatnonzero(close)[0]-1
        d.qpos[:] = q[j]
        mj.mj_forward(m,d)
        axis = d.xmat[scene.drink_bids[i]].reshape(3,3)[:,2]
        shift = item.get('cap_shift_mm', 0)
        require(shift in ALLOWED_SHIFTS and (fallen or shift==0) and
                shift == meta.get('cap_shift_mm', {}).get(NAMES[i], 0), '瓶盖方向偏移与重试日志不一致')
        point = obj[j,i,:3] + (DRINK_GEOM[NAMES[i]][1]-DRINK_INSET[NAMES[i]]+shift*.001)*axis
        if fallen:
            point[2] = max(.022, point[2]-.001)
        err = np.linalg.norm(d.site_xpos[scene.tcp_sid]-point)*1000
        result['items'].append(dict(sku=i, fallen=fallen, cap_shift_mm=shift, aim_mm=item['aim_mm'], sampled_aim_mm=round(float(err),4),
              support_N=item['support_N'], final_xy_mm=round(float(xy[-1,i])*1000,4),
              close_touch_steps=int(close_raw.sum()), carry_weak_steps=weak_steps,
              max_carry_weak_ms=2*longest_weak, first_lift_touch=bool(touch[np.flatnonzero(close)[-1]+1]),
              close_touch=bool(touch[close].any()), dual_frames=int(dual.sum()), carry_frames=len(dual)))
        indices.add(int(np.flatnonzero(close)[-1]))
    # Match one independent render per grasp for both cameras to the decoded lossless frame.
    refs = {cam:{} for cam in CAMS}
    for j in sorted(indices):
        d.qpos[:] = q[j]
        mj.mj_forward(m,d)
        for cam in CAMS:
            scene.renderer.update_scene(d, camera=cam)
            refs[cam][j] = scene.renderer.render().copy()
    return refs


def inspect(job):
    root, plan, m = job
    res = dict(plan_id=plan['plan_id'], k=plan['k_drinks'], issues=[], videos={})
    try:
        for k,v in plan.items():
            require(m[k]==v, f'{k} 与计划冲突')
        require(m['success'] and m['episode_id']==plan['plan_id'], '成功状态或编号错误')
        require(m['drink_model']=='v2' and m['wrist_profile']=='A' and m['record_every']==12
                and m['expert']=='ik_expert_v2' and m['wrist_tilt_deg']==37 and m['wrist_fovy_deg']==75, '采集配置错误')
        require(m['clearance_met'], '间距未满足计划')
        require(abs(m['fps']-1/DT) < .005, '帧率与采样周期不一致')
        for k, indices in [('combo_names','combo_indices'),('lying_names','lying_indices'),
                           ('shelf_prefilled_names','prefilled_indices')]:
            require(m[k] == [NAMES[i] for i in m[indices]], f'{k} 不一致')
        path = root / m['rel_path']
        require(json.loads((path/'meta.json').read_text())==m, '目录元数据与总清单不一致')
        video_meta = json.loads((path/'video.json').read_text())
        require(video_meta['num_frames']==m['num_frames'], '视频帧数清单不一致')
        with h5py.File(path/'trajectory.h5','r') as h:
            refs = check_h5(h, m, plan, res)
        for cam in CAMS:
            try:
                v = video(path/(cam+'.mp4'), m['num_frames'], refs[cam])
                res['videos'][cam] = v
                require(v['rgb_sha256']==video_meta['rgb_sha256'][cam], '解码后的像素与编码前不一致')
                require(all(x['max_abs']<=1 and x['mean_abs']<.001 for x in v['checks'].values()), '闭爪帧与方案 A 独立渲染不一致')
            except Exception as ex:
                res['issues'].append(f'{cam} {type(ex).__name__} {ex}')
    except Exception as ex:
        res['issues'].append(f'{type(ex).__name__} {ex}')
    return res


def stats(values):
    return dict(zip(('min','median','p95','max'),
                    np.percentile(values,[0,50,95,100]).round(5).tolist())) if values else {}


def summary(checked, plan, failures, errors):
    valid = [r for r in checked if not r['issues']]
    ids = {r['plan_id'] for r in valid}
    passed = [r for r in plan if r['plan_id'] in ids]
    items = [x for r in valid for x in r['items']]
    videos = [v for r in checked for v in r['videos'].values()]
    matches = [x for v in videos for x in v['checks'].values()]
    phases = sum((Counter(r['stage_frames']) for r in valid), Counter())
    by_k, by_sku = [], []
    for k in range(1,7):
        group = [r for r in passed if r['k_drinks']==k]
        by_k.append(dict(k=k, episodes=len(group), items=k*len(group), fallen=sum(r['n_lying'] for r in group),
                         frames=sum(r['frame_count'] for r in valid if r['k']==k)))
    for i, name in enumerate(LABELS):
        picks = [x for x in items if x['sku']==i]
        by_sku.append(dict(name=name, upright=sum(not x['fallen'] for x in picks),
                           fallen=sum(x['fallen'] for x in picks), count=len(picks),
                           close_touch=sum(x['close_touch'] for x in picks),
                           prefilled=sum(i in r['prefilled_indices'] for r in passed)))
    metrics = {k: stats([v[k] for v in items]) for k in ('aim_mm','sampled_aim_mm','final_xy_mm','support_N')}
    metrics.update({k: stats([r[k] for r in valid]) for k in ('peak_N','speed_rad_s','max_ik_mm')})
    phases = dict(phases)
    return dict(passed=len(valid)==len(plan)==120 and not errors, planned=len(plan),
          checked=len(checked), accepted=len(valid), rejected=[r['plan_id'] for r in checked if r['issues']],
          missing=sorted({r['plan_id'] for r in plan}-{r['plan_id'] for r in checked}),
          first_failures=failures, errors=errors, accepted_items=len(items),
          accepted_labels=len({(tuple(r['combo_indices']),tuple(r['lying_indices'])) for r in passed}),
          by_k=by_k, by_sku=by_sku, frames=sum(phases.values()), phase_counts=phases,
          steps=sum(r['steps'] for r in valid), videos=len(videos), decoded=sum(v['frames'] for v in videos),
          longest_repeat=max((v['longest_repeat'] for v in videos), default=0),
          rerendered=len(matches), rerender_peak=max((x['max_abs'] for x in matches), default=0),
          rerender_mae=max((x['mean_abs'] for x in matches), default=0.),
          close_touch=sum(v['close_touch'] for v in items), carry_touch=sum(v['dual_frames'] for v in items),
          close_touch_raw=sum(v['close_touch_steps']>0 for v in items),
          carry_weak_items=sum(v['carry_weak_steps']>0 for v in items),
          longest_weak_ms=max((v['max_carry_weak_ms'] for v in items),default=0),
          carry_frames=sum(v['carry_frames'] for v in items), metrics=metrics)


def markdown(s, checked):
    lines = ['# Panda 新版 IK 与腕部方案 A 试采质检', '',
        f"计划 {s['planned']} 场，清单 {s['checked']} 场，逐场检查通过 **{s['accepted']} 场**。"
        f"通过的场次覆盖 {s['accepted_labels']} 种桌面商品状态，含 {s['accepted_items']} 次抓放。",
        "检查范围是试采记录、编码视频和专家执行状态。策略效果和仅使用降采样动作的闭环表现需单独测试。",
        '', '## 完整性与一致性', '',
        f"- 合格轨迹含 {s['frames']:,} 组双相机观测和 {s['steps']:,} 个 2 ms 物理步。"
        "逐帧比对关节、开度、触觉与命令，核对 8 ms 阶段事件和 96 ms 观测的时间关系。",
        f"- 解码 {s['videos']} 路 256×256 RGB 视频，共 {s['decoded']:,} 帧。"
        f"逐帧核对时间戳、纯色及连续重复，最长重复 {s['longest_repeat']} 帧，连续 12 帧相同列为异常。"
        "解码后的整路 RGB 字节流按 SHA-256 与编码前核对。",
        f"- 按计划种子复原初态、光照和相机，从记录位姿独立渲染每件商品闭爪阶段末帧，共 {s['rerendered']} 张。"
        f"单通道最大差 {s['rerender_peak']}，单帧平均绝对差最大 {s['rerender_mae']:.6f}。"
        "允许独立渲染单通道差至多 1 灰阶且全帧平均绝对差小于 0.001。原始视频哈希须完全相同。",
        "- 每件商品检查直立优先顺序、倒瓶扶正与复握、双指触觉、起提和放稳。"
        "用商品位姿检查预摆全程及目标商品撤手后的稳定性，水平偏差至多 20 mm，竖向至多 5 mm，瓶轴竖直分量至少 0.985。",
        '', '## 触觉与采样', '',
        f"在 96 ms 采样下，{s['close_touch']}/{s['accepted_items']} 件在闭爪阶段至少记录到一帧双侧均达到 1 N。"
        f"搬运阶段满足同一触觉阈值的帧数为 {s['carry_touch']}/{s['carry_frames']}。"
        "触觉帧统计只反映采样时刻，不能证明间隔内始终保持接触。",
        f"检查 2 ms 物理步，闭爪阶段有双侧达标记录的商品共 {s['close_touch_raw']} 件。"
        f"搬运中有 {s['carry_weak_items']} 件至少出现一次单侧或双侧低于 1 N，最长连续 {s['longest_weak_ms']} ms。"]
    for r in checked:
        for v in r.get('items',[]):
            name = f"计划 {r['plan_id']} 的{LABELS[v['sku']]}"
            if not v['close_touch']:
                next_frame = '达标' if v['first_lift_touch'] else '未达标'
                lines.append(f"- {name}在闭爪阶段的观测未捕捉到双触，高频记录有 {v['close_touch_steps']} 个双触物理步，首帧提起时双侧{next_frame}。")
            if v['dual_frames'] != v['carry_frames']:
                lines.append(f"- {name}有 {v['carry_frames']-v['dual_frames']} 个搬运观测未达到双触阈值，"
                             f"高频记录中最长连续低于阈值 {v['max_carry_weak_ms']} ms。")
    lines += ['', '| 指标 | 最小 | 中位 | P95 | 最大 |','|---|---:|---:|---:|---:|']
    for key, label in [('aim_mm','专家闭爪前 TCP 三维误差 (mm)'),('sampled_aim_mm','末个下探观测的 TCP 误差 (mm)'),
                       ('final_xy_mm','末帧货位水平误差 (mm)'),('support_N','松手前承托力 (N)'),
                       ('peak_N','逐场指垫峰值 (N)'),('speed_rad_s','逐场指令速度峰值 (rad/s)'),
                       ('max_ik_mm','逐场最大 IK 位置残差 (mm)')]:
        if s['metrics'][key]:
            lines.append('| '+label+' | '+' | '.join(f'{v:.4f}' for v in s['metrics'][key].values())+' |')
    lines += ['', '## 合格样本分布', '', '| 桌面件数 | 场次 | 目标件次 | 横倒 | 观测帧 |',
              '|---:|---:|---:|---:|---:|']
    for k in s['by_k']:
        lines.append('| {k} | {episodes} | {items} | {fallen} | {frames} |'.format(**k))
    lines += ['', '| 商品 | 直立 | 横倒 | 合计 | 闭爪双触可见 | 预摆 |','|---|---:|---:|---:|---:|---:|']
    for row in s['by_sku']:
        lines.append('| {name} | {upright} | {fallen} | {count} | {close_touch} | {prefilled} |'.format(**row))
    lines += ['', '## 异常与重试记录', '', f"首次仿真失败记录共 {len(s['first_failures'])} 场。最终质检通过数单独统计。"]
    for f in s['first_failures']:
        rerun = next((r for r in checked if r['plan_id']==f['plan_id']), {})
        shifts = [LABELS[v['sku']]+f" {v['cap_shift_mm']} mm" for v in rerun.get('items',[]) if v['cap_shift_mm']]
        note = ' 同布局复测向瓶盖方向移动抓点，'+'、'.join(shifts)+'。' if shifts else ''
        lines.append(f"- 计划 {f['plan_id']} 首次在 {f['phase']} 阶段发生 `{f['failure']}`。"+note)
    for msg in s['errors']:
        lines.append('- '+msg)
    if s['missing']:
        lines.append(f"- 缺少的计划编号为 {s['missing']}。")
    for r in checked:
        if r['issues']:
            lines.append(f"- 计划 {r['plan_id']} 出现 "+'、'.join(r['issues']))
    lines += ['', '完整逐场指标、各阶段帧数及校验值见 [quality.json](quality.json)。', '']
    return '\n'.join(lines)


def main():
    from sampling_plan import pilot_rows
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--jobs', type=int, default=6)
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out or root/'audit'
    plan = pilot_rows()
    require(len(plan)==120 and len({p['plan_id'] for p in plan})==120, '需要 120 场固定试采计划')
    def load(name):
        return [json.loads(x) for x in (root/name).read_text().splitlines() if x.strip()]
    manifest = load('manifest.jsonl')
    idx = {r['plan_id']:r for r in manifest}
    errors = []
    if plan != load('pilot.jsonl'):
        errors.append('试采计划快照与当前计划不一致')
    if not set(idx).issubset(r['plan_id'] for r in plan):
        errors.append('清单含未计划编号')
    for key in ('plan_id','seed','episode_id','rel_path'):
        if len({r[key] for r in manifest})!=len(manifest):
            errors.append(f'清单 {key} 存在重复')
    actual = {str(p.parent.relative_to(root)) for p in (root/'episodes').glob('k*/ep_*/trajectory.h5')}
    if actual != {r['rel_path'] for r in manifest}:
        errors.append('清单与磁盘轨迹目录不一致')
    failures = []
    for path in sorted((root/'failures').glob('*.json')):
        log = json.loads(path.read_text())
        failures.append({k:log[k] for k in ('plan_id','phase','failure','seed')})
        if log['plan_id'] in idx and idx[log['plan_id']]['seed'] != log['seed']:
            errors.append(f"失败布局 {log['plan_id']} 存在换种子复测")
    jobs = [(root,p,idx[p['plan_id']]) for p in plan if p['plan_id'] in idx]
    checked = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for j, row in enumerate(pool.map(inspect,jobs),1):
            checked.append(row)
            if row['issues'] or j%20==0:
                print(f"{j}/{len(jobs)} id={row['plan_id']}", row['issues'] or 'ok',flush=True)
    s = summary(checked, plan, failures, errors)
    out.mkdir(parents=True, exist_ok=True)
    (out/'quality.json').write_text(json.dumps(dict(summary=s,episodes=checked),indent=2,ensure_ascii=False,
                                                 allow_nan=False)+'\n',encoding='utf-8')
    (out/'试采质检.md').write_text(markdown(s,checked),encoding='utf-8')
    print(json.dumps(s,ensure_ascii=False))
    print(out/'试采质检.md')
    return int(not s['passed'])


if __name__ == '__main__':
    sys.exit(main())
