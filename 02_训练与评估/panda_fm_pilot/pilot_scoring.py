"""Offline scoring for complete, independently rolled out v2 scenes.

This module never supplies inputs, events or termination signals to the policy.
All frame indices refer to the 96 ms observations incl. frame zero, except the
2 ms pressure/contact index which is the zero-based post-step sample.
"""
from collections import Counter
import numpy as np
from show_layout import DRINK_GEOM, DRINK_INSET, DRINK_SPECS, PANDA_SHELF_SLOTS, PANDA_HOME


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def consecutive(mask, n):
    """Indicator at the end of a run of at least n observations."""
    result = np.zeros_like(mask, bool)
    if len(mask) >= n:
        result[n-1:] = np.lib.stride_tricks.sliding_window_view(mask, n).all(axis=1)
    return result


def score_item(t, i, lying, shift_mm):
    name, cn, *_ = DRINK_SPECS[i]
    pos, z_axis = t["pos"][:,i], t["rot"][:,i][:,[2,5,8]]
    cosine = z_axis[:,2]
    grasp = pos + (DRINK_GEOM[name][1]-DRINK_INSET[name]+shift_mm*.001)*z_axis
    if lying:
        grasp[0,2] = max(.022,grasp[0,2]-.001)
    rise = t["com"][:,i,2] - t["com"][0,i,2]
    delta = t["tcp"] - grasp[0]
    low = first(delta[:,2] <= .020)
    nearest = int(np.argmin(np.linalg.norm(delta,axis=1)))
    xy = np.linalg.norm(delta[:,:2],axis=1)*1000
    # Each bit identifies which object's geometry is touching a finger pad.
    touch2 = (t["touch_bits_2ms"] & (1<<i)) != 0
    dual2 = np.all(touch2 & (t["pad_2ms"] >= 1.), axis=1)
    first_dual = first(dual2)
    dual = np.r_[False,dual2[47::48]]
    after = None if first_dual is None else first_dual//48+1
    started = after is not None and bool(dual[after])
    held = bool(dual[after+1]) if started and after+1<len(dual) else None
    # A tipped or knocked-aside bottle alone must not count as an intentional lift.
    high = (rise >= .1) & dual
    lift = first(high)
    upright = high & (cosine >= .99)
    stable_high = first(consecutive(high & (cosine > .95),3))
    # Infer a regrip from a rise in recent per-finger pressure during a high,
    # vertical, bilateral grasp. This is a measured proxy, never an IK stage label.
    regrip = None
    if lying and lift is not None:
        pressure = np.r_[0., t["pad_2ms"].reshape(-1,48,2).mean(axis=(1,2))]
        min_so_far = np.minimum.accumulate(np.where(high,pressure,np.inf))
        regrip = first(upright & (pressure >= min_so_far+1.))
    off = pos-np.asarray(PANDA_SHELF_SLOTS[name])
    xy_slot = np.linalg.norm(off[:,:2],axis=1)
    slot = ((xy_slot <= .020) & (np.abs(off[:,2]) <= .005) & (cosine >= .985)
            & (np.linalg.norm(t["tcp"]-grasp,axis=1) > .065) & ~dual)
    stable = consecutive(slot,4)
    for idx in np.flatnonzero(stable):
        stable[idx] = np.max(np.linalg.norm(pos[idx-3:idx+1]-pos[idx],axis=1)) < .005
    place = first(stable)
    drop = False
    if lift is not None:
        stop = place if place is not None and place>lift else len(rise)
        drop = bool(np.any(rise[lift:stop] < .055))
    return dict(sku=i,name=cn,lying=lying,low_frame=low,
                xy_mm=None if low is None else round(float(xy[low]),3),
                nearest_mm=round(float(np.linalg.norm(delta[nearest])*1e3),3),
                nearest_frame=nearest,first_touch_2ms=first(touch2.any(axis=1)),
                dual_2ms=first_dual,dual_ms=int(2*dual2.sum()),
                dual_start=started,held_next=held,lift_frame=lift,
                peak_rise_mm=round(float(rise.max()*1e3),2),
                high_upright_frame=first(upright),held_upright_frame=stable_high,
                regrip_proxy_frame=regrip,dropped=drop,first_slot_frame=place,
                final_slot=bool(stable[-1]),slot_xy_mm=round(float(xy_slot[-1]*1e3),2),
                final_tilt_deg=round(float(np.degrees(np.arccos(np.clip(cosine[-1],-1,1)))),3))


def failure(r):
    if r['complete']:
        return '全过程通过'
    if r['wrong_first_dual']:
        return '首先双触其他商品'
    if not r['first_dual']:
        if r['first_xy_mm'] is None:
            return '未到首件抓取高度'
        if r['first_xy_mm']>20:
            return '下探偏离首件'
        return '首件无双指接触'
    if not r['first_lift']:
        if r['first_held_next'] is False:
            return '首件双触后下一拍失稳'
        if not r['first_dual_start']:
            return '首件瞬时双触未保持到决策点'
        return '首件未提起'
    if r['items'][0]['dropped']:
        return '首件提起后掉落'
    if not r['first_held_upright']:
        return '首件未稳定直立持握'
    if r['first_lying'] and not r['first_regrip_proxy']:
        return '首件复握证据不足'
    if not r['first_placed']:
        return '首件未稳定上架'
    if not r['ordered']:
        return '后续取放不完整或顺序错误'
    if r['stable_slots']!=r['k_drinks'] or not r['stock_ok']:
        return '货位未保持稳定'
    if not r['all_grips']:
        return '后续持握或复握不足'
    if not r['returned_home']:
        return '未张爪回到起点'
    return '压力上限或中途掉落'


def score(t,row,subset):
    order = row["order"]
    lying = set(row["lying_indices"])
    shifts = {it["name"]:it.get("cap_shift_mm",0) for it in row["items"]}
    def item(i):
        return score_item(t,i,i in lying,shifts.get(DRINK_SPECS[i][0],0))
    items = [item(i) for i in order]
    stock = [item(i) for i in row["prefilled_indices"]]
    stock_ok = all(it["final_slot"] for it in stock)
    stable = sum(it['final_slot'] for it in items)
    ordered = True
    cursor = 0
    for it in items:
        lift,slot = it['lift_frame'],it['first_slot_frame']
        if lift is None or slot is None or not cursor<lift<slot:
            ordered=False
            break
        cursor=slot
    end = t['q'][-1]
    err = float(np.linalg.norm(end[:7]-PANDA_HOME))
    home = bool(err<=.03 and end[7:9].sum()>.0784)
    peak = float(t["pad_2ms"].max())
    grips = all(it['held_upright_frame'] is not None and
                (not it['lying'] or it['regrip_proxy_frame'] is not None) for it in items)
    drops = sum(it["dropped"] for it in items)
    success = bool(ordered and stable==len(order) and stock_ok)
    active = [(it["dual_2ms"],it["sku"]) for it in items+stock if it["dual_2ms"] is not None]
    wrong = bool(active and min(active)[1]!=order[0])
    complete = bool(success and home and peak<=100 and grips and not drops and not wrong)
    it = items[0]
    r = dict(set=subset,plan_id=row['plan_id'],seed=row['seed'],k_drinks=len(order),
             n_lying=len(lying),steps=len(t["act"]),order=order,items=items,stock=stock,
             first_name=it['name'],first_lying=it['lying'],first_xy_mm=it['xy_mm'],
             first_nearest_mm=it['nearest_mm'],first_dual=it['dual_2ms'] is not None,
             first_dual_start=it['dual_start'],first_held_next=it['held_next'],
             first_lift=it['lift_frame'] is not None,first_placed=it['final_slot'],
             first_held_upright=it['held_upright_frame'] is not None,
             first_regrip_proxy=it['regrip_proxy_frame'] is not None,
             wrong_first_dual=wrong,stable_slots=stable,stock_ok=stock_ok,ordered=ordered,
             dropped=drops,returned_home=home,home_error_rad=err,peak_pad_N=peak,
             all_grips=grips,success=success,complete=complete,
             min_g_command=float(t['act'][:,:,7].min()),
             min_g_measured=float(np.clip(t["q"][:,7:9].sum(axis=1)/.08,0,1).min()),
             min_tcp_z_mm=float(t['tcp'][:,2].min()*1000))
    r['reason']=failure(r)
    return r


def aggregate(rows):
    fields=['complete','success','ordered','returned_home','stable_slots','k_drinks',
            'first_dual','first_dual_start','first_lift','first_placed','first_held_upright',
            'first_regrip_proxy','first_lying','wrong_first_dual','dropped']
    d={k:sum(r[k] for r in rows) for k in fields}
    xy=[r['first_xy_mm'] for r in rows if r['first_xy_mm'] is not None]
    follow=[r['first_held_next'] for r in rows if r['first_held_next'] is not None]
    items=[it for r in rows for it in r['items']]
    d.update(cases=len(rows),items=d.pop('k_drinks'),first_xy_n=len(xy),
             first_xy_mm_p50=float(np.median(xy)) if xy else None,
             first_xy_mm_p95=float(np.percentile(xy,95)) if xy else None,
             first_nearest_mm_p50=float(np.median([r['first_nearest_mm'] for r in rows])),
             first_held_total=len(follow),first_held_next=sum(follow),
             item_dual=sum(it['dual_2ms'] is not None for it in items),
             item_lift=sum(it['lift_frame'] is not None for it in items),
             item_upright_held=sum(it['held_upright_frame'] is not None for it in items),
             lying_lift=sum(it['lying'] and it['lift_frame'] is not None for it in items),
             lying_regrip_proxy=sum(it['regrip_proxy_frame'] is not None for it in items),
             lying_total=sum(it['lying'] for it in items),
             reason_counts=dict(Counter(r['reason'] for r in rows)))
    return d
