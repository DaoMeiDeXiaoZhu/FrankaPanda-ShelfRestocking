"""Temporary round trip through the packer. No feature extraction, training, or data collection."""
import sys
import subprocess
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import h5py
import numpy as np
from convert_actions import PILOT, ROOT
from panda_actions import read_blocks, SCHEMA, STEPS


def main():
    pack=ROOT/'02_训练与评估/pack_panda_training_shards.py'
    rows={r['plan_id']:r for r in map(json.loads,(PILOT/'manifest.jsonl').read_text().splitlines())}
    checked=set()
    counts=0
    with TemporaryDirectory(prefix='panda_pack_test_') as temp:
        subprocess.run([sys.executable,'-B',str(pack),'--data_dir',str(PILOT),
                        '--out_dir',temp,'--workers','6'],check=True)
        for p in sorted(Path(temp).glob('shard_*.npz')):
            with np.load(p) as z:
                assert str(z['action_schema']) == SCHEMA and int(z['chunk']) == STEPS
                actions,ids,indices,states=z['acts'],z['ep_ids'],z['frame_index'],z['states']
                assert actions.dtype==np.float32 and states.dtype==np.float32
                for pid in np.unique(ids):
                    assert pid not in checked
                    with h5py.File(PILOT/rows[pid]['rel_path']/'trajectory.h5','r') as f:
                        blocks,valid=read_blocks(f)
                        expected=np.column_stack([f['observation/robot_state/joint_positions'][:],
                             f['observation/robot_state/gripper_position'][:],f['observation/tactile/fingertip_pressure'][:]])
                    take=ids==pid
                    np.testing.assert_array_equal(indices[take],np.arange(len(expected)-1))
                    np.testing.assert_array_equal(states[take],expected[:-1])
                    np.testing.assert_array_equal(actions[take],blocks[valid==STEPS])
                    checked.add(pid)
                    counts+=int(take.sum())
    if checked!=set(rows) or len(checked)!=120 or counts!=47530:
        raise ValueError('Unexpected pilot size')
    print(json.dumps(dict(episodes=len(rows),matched=counts,action_schema=SCHEMA,errors=0)))


if __name__=='__main__':
    main()
