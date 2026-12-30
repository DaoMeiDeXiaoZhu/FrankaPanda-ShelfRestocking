"""Combine the original full audit with documented independent RGB reviews.

This never replaces a primary audit or accepts a missing trajectory, wrong
hash, physical discrepancy, failed grasp or mismatched action clock.
"""
import json
from audit_full import ROOT, REPORT, sp, inventory, summarize, markdown, save, require
from recheck_video_full import run

raw=REPORT/'audit'
out=REPORT/'audit_review'
out.mkdir(exist_ok=True)
plan=sp.read_plan()
errors=[]
index, first=inventory(ROOT,plan,json.loads((REPORT/'pilot_copy_sha256.json').read_text()),errors)
rows=list(map(json.loads,(raw/'cases.jsonl').read_text().splitlines()))
original=json.loads((raw/'summary.json').read_text())
require([r['plan_id'] for r in rows]==list(range(1440)) and
        not original['errors'] and not errors,'Incomplete or inconsistent input')
notes=[]
reviews={}
for pid,old in enumerate(rows):
    if not old['issues']:
        continue
    if not all(msg.endswith('ValueError 闭爪帧与方案 A 独立渲染不一致') for msg in old['issues']):
        print('Non-render issue retained',pid,old['issues'])
        continue
    path=REPORT/f'rgb_recheck/{pid:05d}.json'
    if not path.exists():
        run(pid)
    review=json.loads(path.read_text())
    check,views=review['repeat_audit'],review['cameras']
    require(check['seed']==old['seed']==index[pid]['seed'] and check['plan_id']==pid,'Different scene')
    video=json.loads((ROOT/old['rel_path']/'video.json').read_text())
    require(all(old['videos'][cam]['rgb_sha256']==check['videos'][cam]['rgb_sha256']==video['rgb_sha256'][cam]
            for cam in ('global_cam','wrist_cam')), 'Decoded pixels changed')
    require(old['actions']==check['actions'] and old['items']==check['items'], 'Recorded grasp metrics changed')
    peak=max(v['max_abs'] for v in views.values())
    mae=max(v['max_mae'] for v in views.values())
    variation=max(v['repeated_render_max_variation'] for v in views.values())
    fewest=min(v['ten_repeat_passes'] for v in views.values())
    first_peak=max(e['max_abs'] for v in old['videos'].values() for e in v['checks'].values())
    first_mae=max(e['mean_abs'] for v in old['videos'].values() for e in v['checks'].values())
    ok=not check['issues'] and fewest==10
    reviews[pid]=dict(first_issues=old['issues'],first_close_peak=first_peak,first_close_mae=first_mae,
                      repeat_issues=check['issues'],worst_cam_ten_passes=fewest,
                      repeat_variation=variation,all_frames_peak=peak,all_frames_max_mae=mae,resolved=ok)
    if ok:
        rows[pid]=check
    notes.append(f"| [{pid}](../rgb_recheck/{pid:05d}.json) | {first_peak} | {fewest}/10 | {peak} | {mae:.7f} | {variation} | {'通过' if ok else '复查'} |")
s=summarize(rows,plan,first,errors)
s.update(first_file_audit_passed=original['accepted'],rgb_reviews=reviews)
issues=json.loads((raw/'issues.json').read_text())
issues.update(rgb_reviews=reviews,first_rejected=issues['rejected'],
              rejected={r['plan_id']:r['issues'] for r in rows if r['issues']})
text=markdown(s)
text+='\n## 双相机复核\n\n'
text+=f"[首次质检](../audit/质检.md)通过 {original['accepted']:,} 场。原始数据与首次检查均保留。"
if notes:
    text+=('对独立渲染超限的记录，以相同阈值完整重做检查，逐帧解码并比对两轮 RGB 哈希，'
           '按部署渲染方式重绘整段。每个闭爪检查点保持输入不动再渲染 10 次，每次均须满足单通道最大差 ≤ 1、单帧平均绝对差 < 0.001。'
           '表中整段为额外诊断，包含非闭爪帧，数值单位为 8 位像素灰度级。\n\n'
           '| 编号 | 首次闭爪最大差 | 双相机闭爪复核 | 整段最大差 | 整段最大单帧平均绝对差 | 相同输入重复绘制最大差 | 结果 |\n'
           '|---|---:|---:|---:|---:|---:|---|\n'+'\n'.join(notes))
for name,data in [('summary',s),('issues',issues)]:
    save(out/(name+'.json'),json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
save(out/'cases.jsonl',''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))
save(out/'质检.md',text+'\n')
print(s['passed'],s['accepted'],s['rejected'],s['rgb_reviews'])
if not s['passed']:
    raise SystemExit('Unresolved review cases')
