"""Independent RGB re-examination, preserving the first audit unchanged.

Re-render every frame from the seeded model, repeat the original per-grasp
tests, and quantify any differences among identically rendered frames.
"""
import argparse
import hashlib
import json
import numpy as np
import audit_full as audit
from audit_full import ROOT, REPORT, pilot, require, h5py, mj, sp
from panda_actions import image_state
import cv2


def run(pid):
    audit.init_worker()
    row=sp.read_plan()[pid]
    dest=ROOT/audit.episode_path(row)
    meta=json.loads((dest/'meta.json').read_text())
    video=json.loads((dest/'video.json').read_text())
    copies=json.loads((REPORT/'pilot_copy_sha256.json').read_text())
    hashes={name:copies.get(meta['rel_path']+'/'+name) for name in audit.PILOT_FILES}
    check=audit.inspect(ROOT,row,meta,hashes)
    scene=pilot.get_scene()
    data=scene.data
    scratch=mj.MjData(scene.model)
    with h5py.File(dest/'trajectory.h5') as f:
        q=f['audit/qpos'][:]
        phase=f['audit/phase'][:]
        target=f['audit/target'][:]
    close={int(np.flatnonzero((target==i)&(phase==b'close'))[-1]) for i in row['order']}
    summary={}
    for cam in pilot.CAMS:
        cap=cv2.VideoCapture(str(dest/(cam+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        frames=[]
        h=hashlib.sha256()
        for j,pose in enumerate(q):
            ret,bgr=cap.read()
            require(ret and abs(cap.get(cv2.CAP_PROP_POS_MSEC)-96*j)<.1, 'RGB clock')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            h.update(rgb)
            data.qpos[:]=pose
            view=image_state(scene.model,data,scratch)
            scene.renderer.update_scene(view,camera=cam)
            trials=[]
            # All frames get a fresh render. The closing frame is also
            # repeatedly drawn without modifying the prepared scene.
            first=None
            for _ in range(10 if j in close else 1):
                img=scene.renderer.render().copy()
                if first is None:
                    first=img
                diff=cv2.absdiff(img,rgb)
                trials.append([int(diff.max()),float(diff.mean()),int((diff>1).sum()),
                               int(cv2.absdiff(img,first).max())])
            frames.append(trials)
        require(not cap.read()[0] and h.hexdigest()==video['rgb_sha256'][cam], 'Stored pixels changed')
        cap.release()
        main=[x[0] for x in frames]
        passes=[[frames[j][t] for j in sorted(close)] for t in range(10)]
        summary[cam]=dict(frames=len(main),decoded_rgb_hash_matches=True,
            max_abs=max(x[0] for x in main),max_mae=max(x[1] for x in main),
            channel_values_gt_one=sum(x[2] for x in main),channel_values=len(main)*256*256*3,
            close_frames=sorted(close),
            ten_repeat_passes=sum(all(x[0]<=1 and x[1]<.001 for x in test) for test in passes),
            repeated_render_max_variation=max(x[3] for test in passes for x in test),
            repeated_close_checks=passes)
    out=REPORT/'rgb_recheck'
    out.mkdir(exist_ok=True)
    audit.save(out/f'{pid:05d}.json',json.dumps(dict(plan_id=pid,repeat_audit=check,cameras=summary),
                                      ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print(pid,check['issues'],{k:{key:v for key,v in x.items() if key!='repeated_close_checks'} for k,x in summary.items()},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ids',nargs='+',type=int)
    for pid in ap.parse_args().ids:
        run(pid)
