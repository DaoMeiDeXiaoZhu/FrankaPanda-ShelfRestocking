"""In-memory collector → deploy check on one existing pilot layout. No episode writer."""
import os
os.environ.update(MUJOCO_GL='disable', PANDA_DRINK_MODEL='v2')
from unittest.mock import patch
import json
import h5py
import mujoco as mj
import numpy as np
from replay_blocks import Scene, prepare, pilot_rows, SCHEMA, STEPS, select_action
from panda_actions import read_blocks, write_blocks
from expert import DryExpert


def main():
    row=next(r for r in pilot_rows() if r['plan_id']==19)
    with patch.object(mj,'Renderer',return_value=None):
        scene=Scene(img_size=256,record_every=12)
    info=prepare(scene,row)
    expert=DryExpert(scene,info)
    d=scene.data
    state=[]
    def sample():
        state.append((d.ctrl.copy(),d.qpos.copy(),d.qvel.copy(),d.sensordata.copy()))
    expert.on_substep=sample
    result=expert.run()
    if not result['success']:
        raise ValueError(result['failure'])
    raw=np.asarray([v[0] for v in state])
    with h5py.File('memory_only.h5','w',driver='core',backing_store=False) as f:
        n=len(raw)//STEPS+1
        f.attrs.update(num_frames=n,record_every=12)
        f['timestamp_s']=np.arange(n)*.096
        write_blocks(f,raw)
        blocks,lengths=read_blocks(f)
    prepare(scene,row)
    cursor=0
    def verify():
        nonlocal cursor
        for actual,expected in zip((d.ctrl,d.qpos,d.qvel,d.sensordata),state[cursor]):
            if not np.array_equal(actual,expected):
                raise ValueError(f'State mismatch at substep {cursor+1}')
        cursor+=1
    for chunk,valid in zip(blocks,lengths,strict=True):
        scene.advance(select_action(chunk,SCHEMA),None,schema=SCHEMA,valid_steps=valid,on_step=verify)
    if cursor!=len(state):
        raise ValueError('Incomplete replay')
    print(json.dumps(dict(plan_id=row['plan_id'],physics_steps=cursor,blocks=len(blocks),
                          equal=['ctrl','qpos','qvel','sensordata'],written_episodes=0)))

if __name__=='__main__':
    main()
