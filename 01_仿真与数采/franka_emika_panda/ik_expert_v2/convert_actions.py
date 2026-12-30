"""Materialize deployable action blocks from the fixed pilot without touching the original HDF5."""
import hashlib
import json
from pathlib import Path
import sys
import h5py
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'02_训练与评估'))
from panda_actions import BLOCK_FILE, SCHEMA, STEPS, encode_blocks, read_blocks, write_blocks
from sampling_plan import pilot_rows

PILOT = ROOT/'03_数据集/panda_ik_v2_A_pilot120'


def convert(root=PILOT):
    index=[]
    rows=list(map(json.loads,(root/'manifest.jsonl').read_text().splitlines()))
    plan={r['plan_id']:r for r in pilot_rows()}
    if len(rows)!=120 or set(plan)!={r['plan_id'] for r in rows}:
        raise ValueError('Use only the 120 completed pilot cases')
    for r in rows:
        if not r['success'] or any(r[key]!=val for key,val in plan[r['plan_id']].items()):
            raise ValueError('Unexpected pilot row')
        path=root/r['rel_path']/BLOCK_FILE
        with h5py.File(path.with_name('trajectory.h5'),'r') as f:
            if (f.attrs['seed']!=r['seed'] or f.attrs['episode_id']!=r['plan_id'] or
                    f.attrs['wrist_profile']!='A' or f.attrs['drink_model']!='v2'):
                raise ValueError('Pilot metadata mismatch')
            raw=f['audit/ctrl_2ms'][:]
            if not path.exists():
                tmp=path.with_suffix('.tmp')
                with h5py.File(tmp,'w') as out:
                    for k in ('episode_id','seed','num_frames'):
                        out.attrs[k]=f.attrs[k]
                    write_blocks(out,raw)
                tmp.replace(path)
            acts,valid=read_blocks(f)
            ref,lengths=encode_blocks(raw)
            np.testing.assert_array_equal(acts,ref)
            np.testing.assert_array_equal(valid,lengths)
            assert int(valid.sum())==len(raw)
        index.append(dict(plan_id=r['plan_id'],seed=r['seed'],file=str(path.relative_to(root)),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),steps=len(raw),
                          complete=int((valid==STEPS).sum()),tail=len(raw)%STEPS))
    summary=dict(action_schema=SCHEMA, episodes=len(rows),
                 full_blocks=sum(i['complete'] for i in index),
                 tail_steps=sum(i['tail'] for i in index),steps=sum(i['steps'] for i in index))
    dest=root/'action_index.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(**summary,entries=index),indent=2)+'\n')
    tmp.replace(dest)
    print(summary)
if __name__=='__main__':
    convert()
