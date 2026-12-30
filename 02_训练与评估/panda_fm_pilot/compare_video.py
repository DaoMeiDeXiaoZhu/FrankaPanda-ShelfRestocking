"""Re-render a preselected independent layout from expert and evaluated trajectories.

From the project root, after both evaluation runs have finished:
  MUJOCO_GL=egl python3 -B 02_训练与评估/panda_fm_pilot/compare_video.py
Only saved qpos and pressure data are displayed. No network or inference is run.
"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

os.environ["PANDA_DRINK_MODEL"] = "v2"
os.environ.setdefault("MUJOCO_GL", "egl")
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM = ROOT / "01_仿真与数采/franka_emika_panda"
sys.path[:0] = list(map(str, (HERE, HERE.parent, SIM, SIM / "ik_expert_v2")))
import h5py
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from panda_actions import read_blocks, execute, STEPS, SCHEMA
from pilot_scene import PilotScene
from show_layout import DRINK_SPECS

RUN = ROOT / "04_训练结果/FM小样本_20261230"
DATA = ROOT / "03_数据集/panda_ik_v2_A_1440"
W, H, SIDE = 1920, 1080, 416
FPS, INTERVAL = 25, 20  # 20 x 2 ms
COLORS = ["#64dbc0", "#83b9fb", "#fec58a"]
WHITE, MUTED = "#f4f8fb", "#adbfce"
STAGES = dict(approach="接近", descend="下探", close="闭爪", lift="提起",
              pivot="扶正", lock="复握", carry="搬运", lower="下放",
              support="承托", release="松爪", withdraw="撤离", home="回起点")


@dataclass
class Trace:
    name: str
    q: np.ndarray
    force: np.ndarray

    @property
    def end(self):
        return len(self.q) - 1


def choose(train_id=None):
    test = json.loads((RUN / "test.json").read_text())
    s = json.loads((RUN / "split.json").read_text())
    ids = test["test"]
    if set(ids) & set(s["train32"] + s["val"]) or len(set(ids)) != 8:
        raise ValueError("Expected 8 disjoint test layouts")
    rows = {r["plan_id"]: r for r in map(json.loads, (DATA / "manifest.jsonl").read_text().splitlines())}
    if train_id is not None:
        if train_id not in s['train8'] or train_id not in s['train32']:
            raise ValueError("Expected a shared training layout")
        return rows[train_id],None
    # min keeps the first occurrence in the frozen list. No success-based selection.
    pid = min(ids, key=lambda i: rows[i]["k_drinks"])
    return rows[pid], pid in test["seen"]


def expert(scene, row):
    """Use high-frequency saved commands between exact 96 ms expert poses."""
    with h5py.File(DATA / row["rel_path"] / "trajectory.h5", "r") as h:
        if h.attrs["seed"] != row["seed"] or h.attrs["episode_id"] != row["plan_id"]:
            raise ValueError("Expert trajectory does not match selected scene")
        blocks, valid = read_blocks(h)
        sparse = h["audit/qpos"][:]
        forces = h["audit/pad_N_2ms"][:]
        ticks = h["audit/phase_tick_8ms"][:] * 4
        phases = h["audit/phase_label"][:].astype("U")
    scene.reset(row, len(blocks))
    m, d = scene.m, scene.d
    if not np.array_equal(d.qpos, sparse[0]):
        raise ValueError("Expert initial state differs from the frozen layout")
    q = np.empty((int(valid.sum()) + 1, m.nq), np.float64)
    q[0] = sparse[0]
    pad = np.vstack((d.sensordata[scene.pressure], forces))
    counter = 0

    def record():
        nonlocal counter
        counter += 1
        q[counter] = d.qpos

    for commands, steps in zip(blocks, valid, strict=True):
        execute(m, d, commands, None, schema=SCHEMA, valid_steps=int(steps), on_step=record)
    if (counter != len(q)-1 or len(pad) != len(q)
            or not np.array_equal(q[::STEPS], sparse)):
        raise ValueError("Expert physical replay diverges from audit/qpos")
    q[::STEPS] = sparse
    start = int(ticks[np.flatnonzero(phases == "close")[0]])
    return Trace("IK 专家", q, pad), start, ticks, phases


def evaluated(folder, row, baseline, ntrain, train=False, handoff=False):
    pid = row["plan_id"]
    path = folder / (f"train{ntrain}" if train else "test") / f"ep_{pid:05d}.npz"
    if handoff:
        path = folder / "test" / "pre" / path.name
    with np.load(path, allow_pickle=False) as d:
        if (int(d["plan_id"]) != pid or int(d["seed"]) != row["seed"]
                or not np.array_equal(d["order"], row["order"])
                or str(d["action_schema"]) != SCHEMA or float(d["frame_s"]) != .096):
            raise ValueError(f"Trajectory identity or time base mismatch in {path}")
        states, dense = d["q"], d["qpos_2ms"]
        forces = np.vstack((d["force"][0], d["pad_2ms"]))
    if (not np.array_equal(states[0], baseline.q[0])
            or dense.shape != ((len(states)-1)*STEPS, baseline.q.shape[1])
            or not np.array_equal(dense[STEPS-1::STEPS], states[1:].astype(dense.dtype))
            or forces.shape != (len(dense)+1,2) or not np.isfinite(forces).all()
            or not np.isfinite(dense).all()):
        raise ValueError(f"Initial state, 2 ms trace or sensor clock mismatch in {path}")
    q = np.vstack((states[0], dense))
    q[::STEPS] = states
    return Trace(f"训练 {ntrain} 条", q, forces)


@lru_cache(None)
def font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc",
                              size, index=2)


def text(draw, x, y, value, size=24, color=WHITE, bold=False, anchor="lm"):
    draw.text((x,y), value, font=font(size,bold), fill=color, anchor=anchor)


class Poster:
    def __init__(self, scene, renderer, row, seen, traces, close, ticks, phases, seconds=None, cut=None):
        self.model, self.view = scene.m, scene.scratch
        self.renderer = renderer
        self.traces = traces
        self.cut=cut
        self.end = max(t.end for t in traces)
        if seconds is not None:
            self.end=min(self.end,round(seconds/.002))
            if self.end<close: raise ValueError("Clip does not include the expert first close")
        self.close, self.ticks, self.phases = close, ticks, phases
        self.target = scene.env.drink_bids[row["order"][0]]
        self.tcp = scene.env.tcp_sid
        self.set_pose(traces[0].q[0])
        self.z0 = self.view.xipos[self.target,2]
        self.previous = {}
        self.base = Image.new("RGB", (W,H), "#0c1824")
        draw = ImageDraw.Draw(self.base)
        pid, sku = row["plan_id"], row["order"][0]
        posture = "横倒" if sku in row["lying_indices"] else "直立"
        label = "同组合新位姿" if seen else "未见组合"
        split="独立测试"
        if seen is None:
            split,label="训练示例","两组均见过"
        heading="同场离线回放" if cut is None else "交接诊断    ·    右列含专家前段，不计自主成绩"
        text(draw,32,33,"V-JEPA   /   Panda    ·    "+heading,33,WHITE,True)
        text(draw,32,75,f"{split}  #{pid}     {label}     ·     {row['k_drinks']} 件     ·     {DRINK_SPECS[sku][1]}   {posture}     ·     种子 {row['seed']}",22,MUTED)
        timing="短轨迹结束后保持末帧" if seconds is None else f"前 {self.end*.002:g} 秒节选"
        if cut is not None:
            timing=f"右列在 {cut*.002:.3f} 秒切换至模型"
        text(draw,W-32,75,"模拟时间同步    ·    "+timing,22,MUTED,anchor="rm")
        for i,t in enumerate(traces):
            x = 24 + 630*i
            draw.rounded_rectangle((x,104,x+611,1023),16,fill="#162838")
            draw.rounded_rectangle((x+18,121,x+24,153),3,fill=COLORS[i])
            text(draw,x+38,136,t.name,29,COLORS[i],True)
            for y,tag in ((170,"全局相机"),(596,"腕部相机 A")):
                text(draw,x+445,y+31,tag,23,MUTED,True)
                draw.line((x+445,y+61,x+594,y+61),fill="#385061",width=1)
            for y,tag in zip((274,387,500,700,813,926),
                             ("末端高度","商品高度变化","指间距","左指压力","右指压力","轨迹时长")):
                text(draw,x+445,y,tag,21,MUTED)
            text(draw,x+445,968,f"{t.end*.002:.3f} s",26,WHITE,True)
        draw.rounded_rectangle((32,1047,W-32,1056),5,fill="#385061")

    def set_pose(self, q):
        self.view.qpos[:] = q
        mj.mj_forward(self.model, self.view)

    def draw(self, step):
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        text(draw,W-32,34,f"{step*.002:06.3f}  /  {self.end*.002:.3f}  s",32,WHITE,True,"rm")
        for i,trace in enumerate(self.traces):
            x = 24 + i*630
            k = min(step, trace.end)
            if step > trace.end:
                stage = "末帧保持"
            elif i==0:
                idx = max(0, int(np.searchsorted(self.ticks,k,side="right"))-1)
                stage = STAGES.get(self.phases[idx],self.phases[idx])
                if step==self.close:
                    stage = "首次闭爪开始"
            elif i==2 and self.cut is not None:
                stage="专家对准" if step<self.cut else "模型控制"
            else:
                stage = "纯策略"
            text(draw,x+591,136,stage,23, COLORS[i] if step<=trace.end else MUTED,anchor="rm")
            cached = self.previous.get(i)
            if cached is None or cached[0]!=k:
                self.set_pose(trace.q[k])
                frames=[]
                for cam in ("global_cam","wrist_cam"):
                    self.renderer.update_scene(self.view, camera=cam)
                    frames.append(Image.fromarray(self.renderer.render().copy()))
                z = self.view.site_xpos[self.tcp,2]*1000
                rise = (self.view.xipos[self.target,2]-self.z0)*1000
                gap = trace.q[k,7:9].sum()*1000
                left,right = trace.force[k]
                values=[f"{z:.1f} mm",f"{rise:+.1f} mm",f"{gap:.1f} mm",
                        f"{left:.1f} N",f"{right:.1f} N"]
                self.previous[i] = (k,frames,values)
            _,frames,values = self.previous[i]
            for y,frame in zip((170,596),frames):
                image.paste(frame,(x+12,y))
            for y,value in zip((316,429,542,742,855),values):
                text(draw,x+445,y,value,24,WHITE,True)
        if step:
            draw.rounded_rectangle((32,1047,32+round(step/self.end*(W-64)),1056),5,fill=COLORS[0])
        return image

def save(movie, still, poster):
    # Preserve both endpoints. The last fractional 40 ms interval is held.
    movie_tmp = movie.with_suffix(".part.mp4")
    still_tmp = still.with_suffix(".part.png")
    indices = list(range(0,poster.end,INTERVAL)) + [poster.end]
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
           "-s",f"{W}x{H}","-framerate",str(FPS),"-i","pipe:0","-an",
           "-c:v","libx264","-preset","fast","-crf","17","-threads","6",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(movie_tmp)]
    try:
        poster.draw(poster.close).save(still_tmp)
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
            for frame,idx in enumerate(indices):
                writer.stdin.write(poster.draw(idx).tobytes())
                if frame % 100 == 0:
                    print(f"rendered {frame+1}/{len(indices)}",flush=True)
        if writer.returncode:
            raise RuntimeError(f"ffmpeg exited {writer.returncode}")
        probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-of","json",
               "-select_streams","v:0","-show_entries","stream=width,height,nb_frames,pix_fmt,codec_name",
               str(movie_tmp)]))["streams"][0]
        if (probe["width"]!=W or probe["height"]!=H or int(probe["nb_frames"])!=len(indices)
                or probe["codec_name"]!="h264" or probe["pix_fmt"]!="yuv420p"):
            raise RuntimeError(f"Unexpected output format {probe}")
        movie_tmp.replace(movie)
        still_tmp.replace(still)
    finally:
        movie_tmp.unlink(missing_ok=True)
        still_tmp.unlink(missing_ok=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval8",type=Path,default=RUN/"eval8")
    ap.add_argument("--eval32",type=Path,default=RUN/"eval32")
    ap.add_argument("--out",type=Path,default=RUN)
    ap.add_argument("--train-id",type=int)
    ap.add_argument("--seconds",type=float)
    ap.add_argument("--verify-only",action="store_true",help="Check trajectories on CPU, without a renderer")
    args=ap.parse_args()
    row,seen=choose(args.train_id)
    pid=row["plan_id"]
    scene=PilotScene(render=False)
    try:
        ref,close,ticks,phases=expert(scene,row)
        traces=[ref,evaluated(args.eval8,row,ref,8,seen is None),evaluated(args.eval32,row,ref,32,seen is None)]
        print(f"case={pid}, first close={close*.002:.3f}s, end times={[t.end*.002 for t in traces]}",flush=True)
        if args.verify_only:
            return
        args.out.mkdir(parents=True,exist_ok=True)
        kind='三列离线回放' if args.seconds is None else f'前{args.seconds:g}秒三列对比'
        movie=args.out/f"{pid}号_{kind}.mp4"
        still=args.out/f"{pid}号_专家首次闭爪.png"
        scene.m.vis.global_.offwidth=max(scene.m.vis.global_.offwidth,SIDE)
        scene.m.vis.global_.offheight=max(scene.m.vis.global_.offheight,SIDE)
        with mj.Renderer(scene.m,height=SIDE,width=SIDE) as renderer:
            save(movie,still,Poster(scene,renderer,row,seen,traces,close,ticks,phases,args.seconds))
        print(movie,still,sep="\n")
    finally:
        scene.close()


if __name__=="__main__":
    main()
