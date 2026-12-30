"""Join the completed audit and deployment replay by plan ID. Reads saved results only."""
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/'03_数据集/panda_ik_v2_A_1440'
OUT=HERE.parents[2]/'04_训练结果/IK全量1440_20261230'
LINK='../../03_数据集/panda_ik_v2_A_1440/'
REASONS={'pivot_timeout':'扶正超时','no_stable_dual_contact':'双指接触不稳','ik_branch_change':'关节路径跳变',
         'ik_residual':'IK 误差超限','approach_blocked':'下探受阻'}


def records(path):
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(rows)==1440 and [r['plan_id'] for r in rows]==list(range(1440))
    return rows


def save(name,header,rows):
    with (OUT/name).open('w', encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def main():
    a=json.loads((OUT/'audit_review/summary.json').read_text())
    q=json.loads((OUT/'replay/summary.json').read_text())
    cov=json.loads((OUT/'coverage.json').read_text())
    b=q['blocks']
    assert q['manifest_sha256']==hashlib.sha256((DATA/'manifest.jsonl').read_bytes()).hexdigest()
    assert b['evaluated']==1440 and a['accepted']==1440 and a['passed']
    assert a['steps']==b['physics_steps'] and b['frames']==a['frames']
    assert b['full_blocks']==cov['full_blocks']
    assert b['physics_steps']==b['full_blocks']*48+b['tail_steps']
    items,table,retries=[],[],[]
    sku=Counter()
    for m,t,r in zip(records(DATA/'manifest.jsonl'),records(OUT/'audit_review/cases.jsonl'),records(OUT/'replay/cases.jsonl'),strict=True):
        assert m['seed']==t['seed']==r['seed'] and not t['issues']
        s=r['blocks']
        pid=m['plan_id']
        assert s['physics_steps']==t['actions']['steps']
        history=m.get('replan_history',[])
        reason=''
        if history:
            first=history[0]
            reason=REASONS.get(first['failure'].split()[0],first['failure'])
            sku[first['target']]+=1
            retries.append([pid,m['seed'],m['k_drinks'],first['target'],reason,len(history),
                            json.dumps(m['cap_shift_mm']),json.dumps(m.get('grasp_yaw_deg',{})),
                            json.dumps(m.get('preopen_mm',{})),s['full_check']])
        sequence=[]
        for rank,(target,source,observed) in enumerate(zip(m['order'],m['items'],t['items'],strict=True),1):
            it=s['items'][str(target)]
            assert target==observed['sku'] and source['upright']==it['standing']
            seq=it['name']+('' if it['standing'] else '↓')
            sequence.append(seq)
            items.append([pid,m['seed'],rank,it['name'],int(not it['standing']),source.get('cap_shift_mm',0),
                source.get('preopen_mm',40),source['approach']['yaw_delta_deg'],source['approach']['clearance_mm'],
                source['aim_mm'],observed['close_touch_steps']*2,int(observed['close_touch']),source['support_N'],
                observed['max_carry_weak_ms'],int(it['upright_grip_high'] is not None),
                it['tilt_deg_last_sample'].get('lock',''),round(math.degrees(math.acos(min(1,max(-1,it['carry_min_cosine'])))),4),
                int(it['carry_upright']),it['final_slot_xy_mm'],it['final_tilt_deg'],int(it['stable_slot'] and it['strict_slot']),
                int(s['full_check'])])
        table.append([pid,m['k_drinks'],m['n_lying'],' → '.join(sequence),reason,s['full_check'],
                      round(max(i['final_slot_xy_mm'] for i in s['items'].values()),2),
                      round(s['peak_pad_N'],2),m['rel_path'],m['seed'],round(m['duration_s'],2),
                      r['source']=='pilot',len(history),t['settled']['flags']])
    assert len(items)==5040 and len(retries)==a['replans']
    save('逐件质检.csv','计划编号 种子 顺位 商品 横倒 抓点偏移mm 单侧预开mm 偏航度 下探净空mm 闭爪前偏差mm 闭爪双触时长ms 96ms捕获双触 放置承托N 搬运单侧低力最长ms 持稳提起 复握末帧倾角度 搬运最大倾角度 搬运姿态合格 货位水平误差mm 末帧倾角度 放稳 整场严格通过',items)
    save('首轮失败与重试.csv','计划编号 种子 件数 首次目标 首次失败原因 失败方案数 最终抓点偏移mm 最终指定偏航度 最终单侧预开mm 回放严格通过',retries)
    stats=dict(full=b['full_check'],rate=f"{100*b['full_check_rate']:.2f}%",frames=f"{a['frames']:,}",
               count=a['accepted'],covered=a['accepted_labels'],p95=round(b['final_slot_xy_mm']['p95'],2),
               groups=[[x['k'],x['episodes']-cov['by_k_retries'][str(x['k'])],x['episodes'],
                         b['by_k'][str(x['k'])]['full_check'],cov['by_k_full_blocks'][str(x['k'])]] for x in a['by_k']],
               causes=[[REASONS.get(k,k),v] for k,v in sorted(a['first_failure_types'].items(),key=lambda v:-v[1])])
    html=(HERE/'report_full.html').read_text().replace('__DATA__',json.dumps(table,ensure_ascii=False)).replace('__STATS__',json.dumps(stats,ensure_ascii=False)).replace('__LINK__',LINK)
    (OUT/'回放看板.html').write_text(html)
    print(stats,sku)


if __name__=='__main__':
    main()
