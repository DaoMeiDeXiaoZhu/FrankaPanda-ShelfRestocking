"""Build only the 8 / 32 / 8 pilot cache from original lossless RGB."""
from pathlib import Path
import sys, os, time, json, hashlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import h5py
import cv2
import torch
import numpy as np
from project_paths import DATA,RUNS,ENCODER_CKPT
from panda_actions import read_blocks, STEPS, SCHEMA
from vision import encode_pair,load_encoder

ROOT=DATA/'panda_ik_v2_A_1440'
DEST=RUNS/'FM小样本_20261230'
CACHE=DEST/'cache'

def read(row):
    path=ROOT/row["rel_path"]
    count=row['num_frames']
    with h5py.File(path/'trajectory.h5','r') as h:
        assert h.attrs["episode_id"]==row["plan_id"] and h.attrs["seed"]==row["seed"]
        assert h.attrs['wrist_profile']=='A' and h.attrs['action_schema']==SCHEMA
        a,v=read_blocks(h)
        a=a[v==STEPS]
        st=np.column_stack([h["observation/robot_state/joint_positions"][:],
                            h["observation/robot_state/gripper_position"][:],
                            h["observation/tactile/fingertip_pressure"][:]]).astype('f4')
        assert st.shape==(count,10) and a.shape==(count-1,STEPS,8)
        am=h["audit"]
        phase=am["phase"][1:].astype("U")
        target=am["target"][1:].astype("i4")
        ts=am["phase_tick_8ms"][:]*4
        names=am["phase_label"][:].astype("U")
        pad=am["pad_N_2ms"][:]
        dual=np.min(pad,axis=1)>=1.
        focus=np.zeros(len(a),bool)
        events=[]
        for j in np.flatnonzero(names=="close"):
            p,q=ts[j:j+2]
            k=p+int(np.flatnonzero(dual[p:q])[0])
            b=k//STEPS
            events.append(b)
            focus[max(0,b-3):b+4]=True
        for j in np.flatnonzero(names=="lock"):
            p,q=ts[j:j+2]
            focus[p//STEPS:(q+STEPS-1)//STEPS]=True
        assert len(events)==row["k_drinks"]
    meta=dict(states=st,acts=a,phase=phase,contact=focus,target=target,
              dual_blocks=np.array(events),action_schema=SCHEMA,seed=row['seed'],plan_id=row['plan_id'])
    rgb=np.empty((count,2,256,256,3),dtype=np.uint8)
    hashes=json.loads((path/'video.json').read_text())['rgb_sha256']
    for cam,name in enumerate(("global_cam","wrist_cam")):
        cap=cv2.VideoCapture(str(path/(name+'.mp4')), cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        digest=hashlib.sha256()
        try:
            for i in range(count):
                ok,x=cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)-i*96)>=.1:
                    raise ValueError(f"{path} frame {i}")
                cv2.cvtColor(x,cv2.COLOR_BGR2RGB,dst=rgb[i,cam])
                digest.update(rgb[i,cam])
            assert not cap.read()[0] and digest.hexdigest()==hashes[name]
        finally:
            cap.release()
    return meta,rgb

def run(enc):
    cv2.setNumThreads(1)
    s=json.loads((DEST/'split.json').read_text())
    assert s["train32"][:8]==s["train8"] and len(s['train8'])==len(s["val"])==8
    ids=s["train8"]+s["val"]+s["train32"][8:]
    assert len(ids)==len(set(ids))==40
    rows={r['plan_id']:r for r in map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines())}
    assert len(set(rows[p]['seed'] for p in ids))==40
    CACHE.mkdir(exist_ok=True)
    start=time.monotonic()
    done=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        future={i:pool.submit(read,rows[p]) for i,p in enumerate(ids[:2])}
        for i,pid in enumerate(ids):
            data,rgb=future.pop(i).result()
            if i+2<len(ids):future[i+2]=pool.submit(read,rows[ids[i+2]])
            name=f"{pid:05d}"
            f=CACHE/(name+'.npy')
            g=CACHE/(name+'.npz')
            N=len(rgb)
            if f.exists() and g.exists():
                assert np.load(f,mmap_mode='r').shape==(N,512,1408)
                print(f"skip complete {pid}",flush=True)
                continue
            x=torch.from_numpy(rgb).cuda()
            z=np.empty((N,512,1408),np.float16)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for j in range(0,N,16):
                    cur=x[j:j+16]
                    prev=x[j-1:j-1+len(cur)] if j else torch.cat((cur[:1],cur[:-1]),0)
                    z[j:j+len(cur)]=encode_pair(enc,cur,prev).cpu().numpy()
            assert np.isfinite(z).all()
            np.save(f.with_suffix('.tmp.npy'),z)
            f.with_suffix('.tmp.npy').replace(f)
            np.savez(g.with_suffix('.tmp.npz'),**data)
            g.with_suffix('.tmp.npz').replace(g)
            done+=N
            print(f"{i+1}/40 pid={pid} frames={N} pairs_done={done} elapsed_s={time.monotonic()-start:.2f} peak_GPU_GB={torch.cuda.max_memory_allocated()/1e9:.2f}",flush=True)
            del rgb,x,z,cur,prev
if __name__=='__main__':
    run(load_encoder(ENCODER_CKPT))
