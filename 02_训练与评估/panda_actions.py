"""Panda action formats shared by IK recording, training data and MuJoCo inference.

An observation at t owns the actuator inputs over (t,t+96ms], including the
arm servo correction exactly once. There are no future poses in the payload.
"""
from pathlib import Path

import numpy as np

SCHEMA = "panda_ctrl_2ms_v1"
LEGACY = "panda_endpoint_96ms_v1"
STEPS = 48
DT = .002
PERIOD = DT * STEPS
BLOCK_FILE = 'action_blocks.h5'


def checkpoint_schema(ckpt):
    schema = ckpt.get('action_schema', LEGACY)
    if schema not in (SCHEMA, LEGACY):
        raise ValueError(f"Unknown Panda action schema {schema!r}")
    if schema == SCHEMA:
        if ckpt.get('chunk') != STEPS or ckpt.get('action_dim', 8) != 8:
            raise ValueError("Control blocks need a 48 x 8 action head")
        mean, std = ckpt['stats'][2:]
        if not (np.array_equal(np.asarray(mean), np.zeros(8)) and
                np.array_equal(np.asarray(std), np.ones(8))):
            raise ValueError("Control blocks expect identity output normalization")
    elif ckpt.get('chunk') == STEPS and 'action_schema' not in ckpt:
        raise ValueError("Ambiguous unversioned 48-row checkpoint")
    return schema


def validate_model(m):
    if abs(m.opt.timestep-DT) > 1.e-12 or m.nu != 8:
        raise ValueError("Expected Panda with 8 actuators and a 2 ms physics clock")
    import mujoco as mj
    c = m.camera('wrist_cam')
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, c.quat)
    a = np.deg2rad(37.)
    if not (c.fovy[0] == 75 and np.array_equal(c.pos,[.054,0.,.052])
            and np.allclose(-mat.reshape(3,3)[:,2], [-np.sin(a),0,np.cos(a)], atol=1.e-10)):
        raise ValueError("Control blocks require the v2 scene and wrist A (PANDA_DRINK_MODEL=v2)")


def encode_blocks(ctrl_2ms):
    raw = np.asarray(ctrl_2ms, dtype=np.float64)
    if (raw.ndim != 2 or raw.shape[1] != 8 or not len(raw) or not np.isfinite(raw).all()
            or np.any((raw[:,7]<0.) | (raw[:,7]>255.))):
        raise ValueError("Expected finite N x 8 actuator targets, gripper in [0,255]")
    n = len(raw)
    count = (n+STEPS-1)//STEPS
    values = np.empty((count*STEPS,8), np.float32)
    values[:n,:7] = raw[:,:7]
    values[:n,7] = raw[:,7]/255.
    if not np.isfinite(values[:n]).all():
        raise ValueError("Control targets exceed float32 range")
    values[n:] = values[n-1]
    valid = np.full(count,STEPS,dtype=np.uint8)
    valid[-1] = n - (count-1)*STEPS
    return values.reshape(count,STEPS,8),valid


def write_blocks(hf,ctrl_2ms):
    actions,valid = encode_blocks(ctrl_2ms)
    g = hf.create_group('action_blocks')
    g.attrs.update(action_schema=SCHEMA, step_s=DT, observation_s=PERIOD,
                   n_steps=len(ctrl_2ms), first_step=1)
    g.create_dataset('commands',data=actions,compression='lzf',shuffle=True)
    g['valid_steps'] = valid


def load_block_group(g):
    if (g.attrs['action_schema'] != SCHEMA or g.attrs['step_s'] != DT or
            g.attrs['observation_s'] != PERIOD or g.attrs['first_step'] != 1):
        raise ValueError("Wrong action schema or time base")
    actions, valid = g['commands'][:],g['valid_steps'][:]
    if (actions.dtype != np.float32 or valid.dtype != np.uint8 or valid.ndim!=1
            or actions.shape != (len(valid),STEPS,8) or not len(valid)
            or not np.isfinite(actions).all() or np.any((actions[:,:,7]<0.)|(actions[:,:,7]>1.))
            or not (0 < valid[-1] <= STEPS) or not np.all(valid[:-1]==STEPS)
            or valid.sum()!=g.attrs['n_steps']):
        raise ValueError("Invalid command data or tail length")
    return actions, valid


def read_blocks(hf):
    """Read aligned labels for a trajectory. A migrated pilot has an adjacent action file."""
    import h5py
    path = Path(hf.filename).with_name(BLOCK_FILE)
    if 'action_blocks' in hf:
        actions, valid = load_block_group(hf['action_blocks'])
    elif path.is_file():
        with h5py.File(path,'r') as af:
            if any(af.attrs[k] != hf.attrs[k] for k in ('episode_id','seed','num_frames')):
                raise ValueError("Action file belongs to a different episode")
            actions,valid = load_block_group(af['action_blocks'])
    else:
        actions,valid = encode_blocks(hf['audit/ctrl_2ms'][:])
    n = int(hf.attrs['num_frames'])
    if (n != 1+np.count_nonzero(valid==STEPS) or hf.attrs['record_every'] != 12
            or not np.allclose(hf['timestamp_s'][:],np.arange(n)*PERIOD,rtol=0,atol=1e-8)):
        raise ValueError("Observation clock differs from action clock")
    return actions,valid


def image_state(m, d, scratch):
    """Render the same post-integration qpos as IK recording, without modifying contacts."""
    if scratch is None:
        return d
    import mujoco as mj
    scratch.qpos[:] = d.qpos
    mj.mj_forward(m, scratch)
    return scratch


def step_actuators(m, d, command):
    """One FP32 step, identical for expert and policy. Gripper is in [0,1]."""
    import mujoco as mj
    d.ctrl[:7] = command[:7]
    d.ctrl[7] = min(1., max(0., float(command[7]))) * 255.
    d.qfrc_applied[:7] = d.qfrc_bias[:7]
    mj.mj_step(m,d)


def select_action(chunk, schema, index=0):
    """Return one observation interval of commands, preserving all its substeps."""
    values = np.asarray(chunk)
    if schema == SCHEMA:
        if index or values.shape != (STEPS,8):
            raise ValueError("One prediction must provide the full 48 x 8 block")
        return values
    if schema == LEGACY and values.ndim==2 and values.shape[1]==8 and 0<=index<len(values):
        return values[index].copy()
    raise ValueError("Invalid schema or action chunk")


def execute(m,d,action,integral,*,schema=LEGACY,valid_steps=STEPS,on_step=None):
    """Advance one interval. Only offline replay can have a shorter final interval."""
    import mujoco as mj
    if not isinstance(valid_steps,(int,np.integer)) or not 1<=valid_steps<=STEPS:
        raise ValueError("Invalid physics step count")
    if abs(m.opt.timestep-DT)>1.e-12 or m.nu!=8:
        raise ValueError("Incompatible control clock or actuator count")
    if schema == SCHEMA:
        block = np.asarray(action,dtype=np.float32)
        if block.shape != (STEPS,8) or not np.isfinite(block).all():
            raise ValueError("Expected one finite 48 x 8 control block")
        for command in block[:valid_steps]:
            step_actuators(m,d,command)
            if on_step is not None:
                on_step()
        return
    # Existing checkpoints predict one uncorrected endpoint per visual interval.
    action = np.asarray(action)
    if schema!=LEGACY or valid_steps!=STEPS or action.shape!=(8,) or not np.isfinite(action).all():
        raise ValueError("Expected one finite legacy endpoint")
    q0,g0=d.ctrl[:7].copy(),float(d.ctrl[7])
    q1,g1=action[:7].astype(np.float64),float(np.clip(action[7],0.,1.))*255.
    for sub in range(1,STEPS+1):
        alpha=sub/STEPS
        qc=(1.-alpha)*q0+alpha*q1
        integral[:]=np.clip(.96*integral+.006*(qc-d.qpos[:7]),-.015,.015)
        d.ctrl[:7]=qc+integral
        d.ctrl[7]=(1.-alpha)*g0+alpha*g1
        d.qfrc_applied[:7]=d.qfrc_bias[:7]
        mj.mj_step(m,d)
        if on_step is not None:
            on_step()
