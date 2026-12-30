"""Temporary one-scene smoke test. No training, no permanent dataset output."""
import os
import sys
import subprocess
import tempfile
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
ik = root / '01_仿真与数采' / 'franka_emika_panda' / 'ik_expert_v2'
sys.path.insert(0,str(ik))

def main():
    if not __debug__:
        raise ValueError("请关闭 Python 的 -O 模式，以启用完整校验。")
    for test in ('sampling_plan.py','check_block_roundtrip.py'):
        subprocess.run([sys.executable,'-B',str(ik / test)],check=True)
    import collect_pilot as c
    import cv2
    from panda_actions import read_blocks
    row = next(r for r in c.sampling_plan.pilot_rows() if r['plan_id']==19)
    with tempfile.TemporaryDirectory(prefix='panda_ik_check_') as temp:
        c.ROOT = Path(temp)
        c.setup(True)
        try:
            meta=c.simulate(row)
            assert meta['success'],meta['failure']
            c.render(meta)
            folder=c.directory(row)
            with c.h5py.File(folder/'trajectory.h5','r') as f:
                actions,steps=read_blocks(f)
                assert actions.shape[1:] == (48,8) and steps.sum()==len(f['audit/ctrl_2ms'])
            video=json.loads((folder/'video.json').read_text())
            for camera in ('global_cam','wrist_cam'):
                cap=cv2.VideoCapture(str(folder/(camera+'.mp4')))
                digest=hashlib.sha256()
                count=0
                try:
                    while True:
                        ok,frame=cap.read()
                        if not ok:break
                        digest.update(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                        count+=1
                finally:
                    cap.release()
                assert count==video['num_frames']==meta['num_frames']
                assert digest.hexdigest()==video['rgb_sha256'][camera]
                print(camera,count,'frames, RGB SHA-256 OK')
        finally:
            c.SCENE.close()
    print("数采、双相机编解码和动作回放自检通过。临时示范已清理。")

if __name__=='__main__':
    main()
