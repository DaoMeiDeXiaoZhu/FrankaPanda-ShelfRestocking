"""Pure-MuJoCo (no torch) 1x Real-Time Interactive Playback Viewer for Panda VJEPA-Policy Rollouts."""
import argparse
import os
import time
import mujoco
import mujoco.viewer
import numpy as np

from project_paths import PANDA_DIR, RUNS

PANDA_SCENE_PATH = os.path.join(PANDA_DIR, "supermarket_panda.xml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(RUNS / "panda_5090_run" / "out" / "eval_playback.npz"))
    ap.add_argument("--fps", type=float, default=10.4)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
    data = mujoco.MjData(model)
    z = np.load(args.npz)
    keys = list(z.keys())
    print(f"[Playback] Loaded {len(keys)} policy rollouts from {args.npz}: {keys}", flush=True)

    dt_frame = 1.0 / args.fps
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.15, -0.05, 0.25]
        viewer.cam.distance = 2.15
        viewer.cam.azimuth = -35
        viewer.cam.elevation = -18
        while viewer.is_running():
            for k in keys:
                if not viewer.is_running():
                    break
                qseq = z[k]
                print(f"==> Playing unseen rollout: {k} ({len(qseq)} frames @ {args.fps:.1f}Hz, 1x real-time)", flush=True)
                for i in range(len(qseq)):
                    if not viewer.is_running():
                        break
                    t0 = time.perf_counter()
                    data.qpos[:] = qseq[i]
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                    rem = dt_frame - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
                time.sleep(1.5)


if __name__ == "__main__":
    main()
