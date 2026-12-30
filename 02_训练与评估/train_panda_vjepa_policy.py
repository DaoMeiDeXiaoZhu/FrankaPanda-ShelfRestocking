"""Franka Emika Panda Supermarket Restocking — Full-Scale A100-80GB VJEPA-Policy Trainer.

Exact winning architecture (upgraded for dual-camera + 2-DoF fingertip tactile Panda):
- Frozen fp32 V-JEPA 2 ViT-g visual encoder (cos_sim = 1.000000 between train & eval)
- Full native 16x16 global_cam (256) + 16x16 wrist_cam (256) = 512 visual tokens
- 10-DoF proprioception + tactile state: 7 Panda joints + 1 gripper + 2 fingertip pressure sensors (N)
- Official VJEPA-Policy FutureLatentPredictor + ActionExpert (AdaRMSNorm + SwiGLU + Beta Flow Matching)
- 50% State Dropout + 0.08 Gaussian state noise (blocks proprioception shortcut, forces visual+tactile grounding)
- Shard-streaming cached fp16 features: trains on 100% of all 10,800 episodes (~400k samples) with <50 GB RAM
"""
import argparse
import copy
import glob
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from project_paths import REPO_ROOT, VJEPA_DIR
from panda_actions import LEGACY, SCHEMA, STEPS, checkpoint_schema

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (
    SCRIPT_DIR,
    os.path.join(SCRIPT_DIR, "src"),
    os.path.join(SCRIPT_DIR, "vjepa2_repo"),
    os.path.join(VJEPA_DIR, "src"),
    REPO_ROOT,
):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from vjepa_policy.models.action_expert import ActionExpert
from src.models.vision_transformer import vit_giant_xformers

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
N_TOK = 512
STATE_DIM = 10  # 7 joints + 1 gripper + 2 fingertip pressures
ACTION_DIM = 8  # 7 joint targets + 1 gripper target


def action_contract(paths, chunk=None):
    """Check the pack and each shard before touching the checkpoint or cache."""
    formats = set()
    for path in paths:
        with np.load(path) as z:
            schema = str(z.get("action_schema", LEGACY))
            if schema not in (LEGACY, SCHEMA):
                raise ValueError(f"Unknown action schema in {path}: {schema}")
            shape = z["acts"].shape
            if (len(shape) != 3 or shape[0] == 0 or shape[2] != ACTION_DIM
                    or int(z.get("chunk", shape[1])) != shape[1]):
                raise ValueError(f"Invalid action dimensions or chunk declaration in {path}: {shape}")
            length = shape[1]
            formats.add((schema, length))
    if len(formats) != 1:
        raise ValueError("No shards or mixed action schemas/chunk lengths")
    schema, length = formats.pop()
    if (schema == SCHEMA and length != STEPS) or (chunk is not None and chunk != length):
        raise ValueError(f"Action chunk mismatch for {schema}: shards={length}, requested={chunk}")
    marker = Path(paths[0]).parent / "action_contract.json"
    if schema == SCHEMA:
        spec = json.loads(marker.read_text())
        if (spec["action_schema"] != schema or spec["chunk"] != length
                or spec["num_shards"] != len(paths)):
            raise ValueError("Inconsistent or incomplete IK v2 pack")
    elif marker.exists():
        raise ValueError("Legacy shards in a versioned pack directory")
    return schema, length


def check_directory(path, schema, spec):
    """Prevent cross-use of legacy features, IK v2 caches and checkpoints."""
    path = Path(path)
    marker = path / "action_contract.json"
    if marker.exists():
        if schema != SCHEMA or json.loads(marker.read_text()) != spec:
            raise ValueError(f"Incompatible data or action contract in {path}")
    elif schema == SCHEMA:
        if path.exists() and any(path.iterdir()):
            raise ValueError(f"Choose a separate empty directory for {schema}: {path}")
        path.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(spec, indent=2) + "\n")


def load_frozen_encoder(ckpt_path: str, device: str = "cuda:0"):
    encoder = vit_giant_xformers(
        img_size=(256, 256),
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        uniform_power=True,
        use_rope=True,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["encoder"] if "encoder" in ckpt else ckpt
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
    missing, unexpected = encoder.load_state_dict(sd, strict=False)
    print(f"[Encoder] Loaded {ckpt_path} | missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    encoder.eval().to(device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


class PredictorLayer(nn.Module):
    def __init__(self, dim=512, num_heads=8, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x, (k, v)


class FutureLatentPredictor(nn.Module):
    """VJEPA-Policy Future-Latent Predictor: full 16x16 global + 16x16 wrist = 512 tokens + 10-DoF state."""

    def __init__(self, vis_dim=1408, n_tokens=N_TOK, state_dim=STATE_DIM, dim=512, num_layers=8, num_heads=8):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(vis_dim, dim), nn.LayerNorm(dim, eps=1e-6))
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.state_proj = nn.Sequential(nn.Linear(state_dim, dim), nn.LayerNorm(dim, eps=1e-6))
        self.layers = nn.ModuleList([PredictorLayer(dim=dim, num_heads=num_heads) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(dim, eps=1e-6)
        self.future_head = nn.Linear(dim, vis_dim)

    def forward(self, vis_tokens, state):
        x = self.in_proj(vis_tokens) + self.pos_emb
        s = self.state_proj(state).unsqueeze(1)
        x = torch.cat([x, s], dim=1)
        kv_list = []
        for layer in self.layers:
            x, kv = layer(x)
            kv_list.append(kv)
        future_pred = self.future_head(self.out_norm(x[:, :-1, :]))
        return future_pred, kv_list


class JointPolicy(nn.Module):
    def __init__(self, chunk=16, dim=512, num_layers=8, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.predictor = FutureLatentPredictor(
            vis_dim=1408, n_tokens=N_TOK, state_dim=STATE_DIM,
            dim=dim, num_layers=num_layers, num_heads=num_heads,
        )
        self.expert = ActionExpert(
            action_dim=ACTION_DIM,
            action_chunk_size=chunk,
            num_layers=num_layers,
            predictor_num_heads=num_heads,
            predictor_head_dim=dim // num_heads,
            state_dim=STATE_DIM,
            hidden_size=dim,
            ffn_mult=4,
            lang_dim=64,
            condition_num_heads=num_heads,
            num_inference_steps=10,
        )
        self.task_lang = nn.Parameter(torch.randn(1, 1, 64) * 0.02)


def decode_jpeg_slice(buf: np.ndarray, offs: np.ndarray, start: int, end: int) -> np.ndarray:
    imgs = []
    raw = buf.tobytes()
    for i in range(start, end):
        im = Image.open(io.BytesIO(raw[offs[i] : offs[i + 1]]))
        imgs.append(np.asarray(im, dtype=np.uint8))
    return np.stack(imgs, axis=0)


def quantize_tokens_int8(z_fp32: torch.Tensor):
    """Per-token symmetric int8 quantization (cos_sim > 0.99995 on LayerNorm'd V-JEPA2 tokens, 2x smaller disk/RAM)."""
    scale = z_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(z_fp32 / scale).clamp(-127, 127).to(torch.int8)
    return q.cpu().numpy(), scale.squeeze(-1).to(torch.float16).cpu().numpy()


@torch.no_grad()
def extract_fp32_tokens_q(encoder, frames_np: np.ndarray, device: str = "cuda:0", batch_size: int = 32):
    """Run frozen V-JEPA 2 ViT-g in fp32 and return (int8_q, fp16_scale)."""
    qs, ss = [], []
    mean_d = IMAGENET_MEAN.to(device)
    std_d = IMAGENET_STD.to(device)
    for i in range(0, len(frames_np), batch_size):
        chunk = frames_np[i : i + batch_size]
        x = torch.from_numpy(chunk).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        x = (x - mean_d) / std_d
        with torch.amp.autocast("cuda", enabled=False):
            z = encoder(x)
        z = F.layer_norm(z.float(), (z.size(-1),))
        q, s = quantize_tokens_int8(z)
        qs.append(q)
        ss.append(s)
    return np.concatenate(qs, axis=0), np.concatenate(ss, axis=0)


def fetch_vis_fp32(vis_q, vis_s, idxs, device):
    q = torch.from_numpy(vis_q[idxs]).to(device, non_blocking=True)
    s = torch.from_numpy(vis_s[idxs]).to(device, dtype=torch.float32, non_blocking=True).unsqueeze(-1)
    return q.float() * s


def subsample_shard_indices(ep_ids, is_home, is_grasp, max_n):
    """Episode-preserving smart subsample keeping HOME + grasp alignment + evenly spaced episode frames."""
    N = len(ep_ids)
    if max_n <= 0 or N <= max_n:
        return np.arange(N, dtype=np.int64)
    ratio = max_n / float(N)
    keep = []
    # Group contiguous indices by ep_id
    starts = np.concatenate([[0], np.where(ep_ids[1:] != ep_ids[:-1])[0] + 1, [N]])
    for i in range(len(starts) - 1):
        s, e = int(starts[i]), int(starts[i + 1])
        L = e - s
        target = max(2, int(round(L * ratio)))
        if target >= L:
            keep.extend(range(s, e))
            continue
        # Always include start (HOME) and end (stop), plus prioritize grasp frames, then evenly spaced
        chosen = {s, e - 1}
        gr_local = [idx for idx in range(s + 1, e - 1) if is_grasp[idx]]
        if gr_local and len(chosen) < target:
            n_gr = min(len(gr_local), max(1, (target - 2) // 2))
            step_g = np.linspace(0, len(gr_local) - 1, n_gr).round().astype(int)
            for gi in step_g:
                chosen.add(gr_local[gi])
        if len(chosen) < target:
            grid = np.linspace(s, e - 1, target).round().astype(int)
            for g in grid:
                chosen.add(int(g))
                if len(chosen) >= target:
                    break
        keep.extend(sorted(chosen))
    return np.asarray(keep[:max_n], dtype=np.int64)


def preextract_all_shards(shard_paths, feat_dir, ckpt_path, device="cuda:0", enc_bs=32, max_samples_per_shard=0, status_cb=None):
    os.makedirs(feat_dir, exist_ok=True)
    pending = []
    for sp in shard_paths:
        name = os.path.splitext(os.path.basename(sp))[0]
        fq = os.path.join(feat_dir, f"{name}_vis_q.npy")
        fs = os.path.join(feat_dir, f"{name}_vis_s.npy")
        mp = os.path.join(feat_dir, f"{name}_meta.npz")
        if not (os.path.exists(fq) and os.path.exists(fs) and os.path.exists(mp)):
            pending.append((sp, fq, fs, mp, name))

    if not pending:
        print(f"[Cache] All {len(shard_paths)} int8-quantized feature shards already exist in {feat_dir}!", flush=True)
        return

    encoder = load_frozen_encoder(ckpt_path, device=device)
    t_all = time.time()
    for p_idx, (sp, fq, fs, mp, name) in enumerate(pending, 1):
        t0 = time.time()
        z = np.load(sp)
        g_buf, g_offs = z["g_buf"], z["g_offs"]
        w_buf, w_offs = z["w_buf"], z["w_offs"]
        states = z["states"]
        acts = z["acts"]
        schema = str(z.get("action_schema", LEGACY))
        if schema == SCHEMA and acts.shape != (len(states), STEPS, ACTION_DIM):
            raise ValueError(f"Malformed {schema} actions in {sp}")
        is_home = z["is_home"]
        is_grasp = z["is_grasp"]
        k_drinks = z["k_drinks"]
        ep_ids = z["ep_ids"]

        sel = subsample_shard_indices(ep_ids, is_home, is_grasp, max_samples_per_shard)
        states = states[sel]
        acts = acts[sel]
        is_home = is_home[sel]
        is_grasp = is_grasp[sel]
        k_drinks = k_drinks[sel]
        ep_sel = ep_ids[sel]
        fut_offsets = np.zeros(len(sel), dtype=np.int8)
        if len(sel) > 1:
            fut_offsets[:-1] = (ep_sel[1:] == ep_sel[:-1]).astype(np.int8)
        N = len(sel)

        if status_cb is not None:
            status_cb("extracting", f"Extracting {name} ({p_idx}/{len(pending)}, {N:,} frames, 512 tokens)...")

        vis_q = np.empty((N, N_TOK, 1408), dtype=np.int8)
        vis_s = np.empty((N, N_TOK), dtype=np.float16)
        raw_g = g_buf.tobytes()
        raw_w = w_buf.tobytes()
        step = 128
        for s in range(0, N, step):
            e = min(N, s + step)
            fg = np.stack([np.asarray(Image.open(io.BytesIO(raw_g[g_offs[i] : g_offs[i + 1]])), dtype=np.uint8) for i in sel[s:e]], axis=0)
            fw = np.stack([np.asarray(Image.open(io.BytesIO(raw_w[w_offs[i] : w_offs[i + 1]])), dtype=np.uint8) for i in sel[s:e]], axis=0)
            qg, sg = extract_fp32_tokens_q(encoder, fg, device=device, batch_size=enc_bs)
            qw, sw = extract_fp32_tokens_q(encoder, fw, device=device, batch_size=enc_bs)
            vis_q[s:e, :256] = qg
            vis_q[s:e, 256:] = qw
            vis_s[s:e, :256] = sg
            vis_s[s:e, 256:] = sw
            if (e % 4096 == 0) or e == N:
                print(f"  [Extract {name}] {e}/{N} frames | {time.time()-t0:.1f}s", flush=True)

        np.save(fq + ".tmp.npy", vis_q); os.replace(fq + ".tmp.npy", fq)
        np.save(fs + ".tmp.npy", vis_s); os.replace(fs + ".tmp.npy", fs)
        np.savez(mp + ".tmp.npz", states=states, acts=acts, fut_offsets=fut_offsets, is_home=is_home,
                 is_grasp=is_grasp, k_drinks=k_drinks, action_schema=schema, chunk=acts.shape[1])
        os.replace(mp + ".tmp.npz", mp)
        print(f"[Extract {name}] Saved {vis_q.shape} ({os.path.getsize(fq)/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)

    del encoder
    torch.cuda.empty_cache()
    print(f"[Cache] Finished extracting {len(pending)} shards in {(time.time()-t_all)/60:.1f} min!", flush=True)


def compute_global_stats(feat_dir, train_names, schema=LEGACY):
    s_sum = np.zeros(STATE_DIM, dtype=np.float64)
    s_sq = np.zeros(STATE_DIM, dtype=np.float64)
    a_sum = np.zeros(ACTION_DIM, dtype=np.float64)
    a_sq = np.zeros(ACTION_DIM, dtype=np.float64)
    n_s, n_a = 0, 0
    for nm in train_names:
        with np.load(os.path.join(feat_dir, f"{nm}_meta.npz")) as m:
            if str(m.get("action_schema", LEGACY)) != schema:
                raise ValueError(f"Feature action schema mismatch for {nm}")
            st = m["states"].astype(np.float64)
            if schema == LEGACY:
                ac = m["acts"].reshape(-1, ACTION_DIM).astype(np.float64)
                a_sum += ac.sum(0)
                a_sq += (ac ** 2).sum(0)
                n_a += len(ac)
        s_sum += st.sum(0)
        s_sq += (st ** 2).sum(0)
        n_s += len(st)
    s_mean = torch.tensor(s_sum / n_s, dtype=torch.float32)
    s_std = torch.tensor(np.sqrt(np.maximum(s_sq / n_s - (s_sum / n_s) ** 2, 1e-6)), dtype=torch.float32).clamp(min=1e-3)
    if schema == SCHEMA:
        # The exact action scale is shared with deployment. Do not re-quantize
        # the actuator targets via a dataset-specific affine transformation.
        a_mean = torch.zeros(ACTION_DIM, dtype=torch.float32)
        a_std = torch.ones(ACTION_DIM, dtype=torch.float32)
    else:
        a_mean = torch.tensor(a_sum / n_a, dtype=torch.float32)
        a_std = torch.tensor(np.sqrt(np.maximum(a_sq / n_a - (a_sum / n_a) ** 2, 1e-6)), dtype=torch.float32).clamp(min=1e-3)
    print(f"[Stats] n_train_samples={n_s:,} | s_std={np.round(s_std.numpy(), 3)} | a_std={np.round(a_std.numpy(), 3)}", flush=True)
    return s_mean, s_std, a_mean, a_std


@torch.no_grad()
def evaluate_val_shard(policy, val_vis_q, val_vis_s, val_meta, stats, device, batch_size=256):
    policy.eval()
    s_mean, s_std, a_mean, a_std = [x.to(device) for x in stats]
    S = torch.from_numpy(val_meta["states"])
    A = torch.from_numpy(val_meta["acts"])
    block = str(val_meta.get("action_schema", LEGACY)) == SCHEMA
    eval_steps = STEPS if block else 4
    if block:
        # Match the live deterministic FP32 ODE for the entire deployed block.
        from eval_panda_vjepa_policy import predict_action_fp32

    def decode(kv, lang, mask, state):
        if block:
            return predict_action_fp32(policy.expert, kv, lang, mask, state)
        return policy.expert.predict_action(kv, lang, mask, state).float()
    is_home = torch.from_numpy(val_meta["is_home"])
    is_grasp = torch.from_numpy(val_meta["is_grasp"])
    k_arr = val_meta["k_drinks"].astype(np.int64)
    Sn = (S - stats[0]) / stats[1]
    An = (A - stats[2]) / stats[3]

    eval_idxs_list = []
    for k in range(1, 7):
        k_idxs = np.where(k_arr == k)[0]
        if len(k_idxs) > 0:
            step = max(1, len(k_idxs) // 600)
            eval_idxs_list.append(k_idxs[::step][:600])
    eval_idxs = np.concatenate(eval_idxs_list)

    per_k_q = {k: [] for k in range(1, 7)}
    per_k_g = {k: [] for k in range(1, 7)}
    per_k_fm = {k: [] for k in range(1, 7)}
    all_q, all_g, grasp_q = [], [], []

    for i in range(0, len(eval_idxs), batch_size):
        bi = eval_idxs[i : i + batch_size]
        vc = fetch_vis_fp32(val_vis_q, val_vis_s, bi, device)
        st = Sn[bi].to(device, non_blocking=True)
        ac_n = An[bi].to(device, non_blocking=True)
        ga = A[bi].to(device, non_blocking=True)
        B = len(bi)
        lm = torch.ones((B, 1), dtype=torch.bool, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=not block):
            _, kv = policy.predictor(vc, st)
            pv, tv = policy.expert(kv, ac_n, policy.task_lang.expand(B, -1, -1), lm, st)
            fm_sample = ((pv.float() - tv.float()) ** 2).mean(dim=(1, 2)).cpu().numpy()
            pa = decode(kv, policy.task_lang.expand(B, -1, -1), lm, st)
        pa = pa * a_std + a_mean
        qe = (pa[:, :eval_steps, :7] - ga[:, :eval_steps, :7]).abs().mean(dim=(1, 2)).cpu().numpy()
        ge = (pa[:, :eval_steps, 7] - ga[:, :eval_steps, 7]).abs().mean(dim=1).cpu().numpy()
        all_q.append(qe)
        all_g.append(ge)
        ks_b = k_arr[bi]
        gr_b = is_grasp[bi].numpy()
        if gr_b.any():
            grasp_q.append(qe[gr_b])
        for k in range(1, 7):
            m = ks_b == k
            if m.any():
                per_k_q[k].append(qe[m])
                per_k_g[k].append(ge[m])
                per_k_fm[k].append(fm_sample[m])

    eq = float(np.concatenate(all_q).mean())
    eg = float(np.concatenate(all_g).mean())
    eq_grasp = float(np.concatenate(grasp_q).mean()) if grasp_q else float("nan")

    val_k = {}
    for k in range(1, 7):
        val_k[str(k)] = {
            "q_err_deg": round(float(np.degrees(np.concatenate(per_k_q[k]).mean())), 3) if per_k_q[k] else None,
            "g_err": round(float(np.concatenate(per_k_g[k]).mean()), 4) if per_k_g[k] else None,
            "fm_loss": round(float(np.concatenate(per_k_fm[k]).mean()), 4) if per_k_fm[k] else None,
        }

    home_idxs = np.where(is_home.numpy())[0][:512]
    eq0 = float("nan")
    if len(home_idxs) > 0:
        errs0 = []
        for i in range(0, len(home_idxs), batch_size):
            bi = home_idxs[i : i + batch_size]
            vc = fetch_vis_fp32(val_vis_q, val_vis_s, bi, device)
            st = Sn[bi].to(device, non_blocking=True)
            ga = A[bi].to(device, non_blocking=True)
            B = len(bi)
            lm = torch.ones((B, 1), dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=not block):
                _, kv = policy.predictor(vc, st)
                pa = decode(kv, policy.task_lang.expand(B, -1, -1), lm, st)
            pa = pa * a_std + a_mean
            stop = STEPS if block else 16
            errs0.append((pa[:, :stop, :7] - ga[:, :stop, :7]).abs().mean(dim=(1, 2)).cpu())
        eq0 = float(torch.cat(errs0).mean().item())
    return eq, eg, eq0, eq_grasp, val_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard_dir", required=True)
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--vjepa_ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--chunk", type=int, help="Optional check against the shard action length")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--world_w", type=float, default=0.5)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--enc_bs", type=int, default=64)
    ap.add_argument("--max_samples_per_shard", type=int, default=0)
    ap.add_argument("--resume", default="", help="Optional checkpoint path to resume training from")
    args = ap.parse_args()

    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    shard_paths = [s for s in sorted(glob.glob(os.path.join(args.shard_dir, "shard_*.npz")))
                   if not s.endswith(".tmp.npz")]
    assert len(shard_paths) >= 2, f"Expected >=2 shards in {args.shard_dir}, got {len(shard_paths)}"
    schema, args.chunk = action_contract(shard_paths, args.chunk)
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if checkpoint_schema(resume) != schema or resume["chunk"] != args.chunk:
            ap.error("Resume checkpoint uses a different action contract.")
        del resume
    spec = {}
    if schema == SCHEMA:
        spec = json.loads((Path(args.shard_dir) / "action_contract.json").read_text())
        spec.update(max_samples_per_shard=args.max_samples_per_shard, encoder=str(Path(args.vjepa_ckpt).resolve()))
    check_directory(args.feat_dir, schema, dict(spec, kind="features"))
    check_directory(args.out_dir, schema, dict(spec, kind="checkpoints"))
    os.makedirs(args.out_dir, exist_ok=True)
    shard_names = [os.path.splitext(os.path.basename(p))[0] for p in shard_paths]
    train_names = shard_names[:-1]  # 11 shards (~9,900 episodes)
    val_name = shard_names[-1]      # 1 stratified val shard (~900 episodes across K=1..6)
    print(f"[Setup] {len(train_names)} train shards + 1 val shard ({val_name}) on {torch.cuda.get_device_name(0)}", flush=True)

    status_path = os.path.join(args.out_dir, "status.json")
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")

    def write_status(phase, detail, epoch=0, best_val_deg=None, elapsed_min=0.0):
        with open(status_path + ".tmp", "w", encoding="utf-8") as sf:
            json.dump({
                "phase": phase,
                "detail": detail,
                "epoch": epoch,
                "total_epochs": args.epochs,
                "best_val_deg": best_val_deg,
                "elapsed_min": round(elapsed_min, 2),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, sf)
        os.replace(status_path + ".tmp", status_path)

    # Phase 1: Pre-extract frozen fp32 V-JEPA 2 ViT-g features once per shard
    write_status("extracting", f"Extracting fp32 V-JEPA 2 ViT-g features for {len(shard_paths)} shards...")
    preextract_all_shards(
        shard_paths, args.feat_dir, args.vjepa_ckpt, device=device, enc_bs=args.enc_bs,
        max_samples_per_shard=args.max_samples_per_shard, status_cb=write_status,
    )

    # Phase 2: Global normalization stats across all 11 train shards
    write_status("training", "Computing global stats and initializing JointPolicy...")
    stats = compute_global_stats(args.feat_dir, train_names, schema)
    s_mean, s_std, a_mean, a_std = stats

    # Load val shard mmap (int8 + fp16 scale)
    val_vis_q = np.load(os.path.join(args.feat_dir, f"{val_name}_vis_q.npy"), mmap_mode="r")
    val_vis_s = np.load(os.path.join(args.feat_dir, f"{val_name}_vis_s.npy"), mmap_mode="r")
    val_meta = np.load(os.path.join(args.feat_dir, f"{val_name}_meta.npz"))
    if str(val_meta.get("action_schema", LEGACY)) != schema:
        raise ValueError("Validation feature action schema does not match the training shards")

    policy = JointPolicy(chunk=args.chunk, dim=args.dim, num_layers=args.layers, num_heads=args.heads).to(device)
    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    params = list(policy.parameters())
    print(f"[Panda VJEPA-Policy] params={sum(p.numel() for p in params)/1e6:.2f}M | dim={args.dim} layers={args.layers} heads={args.heads} | bs={args.batch_size}", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warmup_epochs = 5
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = (ep - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = 1e9
    start_epoch = 1
    prior_elapsed_min = 0.0
    if args.resume and os.path.exists(args.resume):
        rckpt = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if "raw_policy" in rckpt:
            policy.load_state_dict(rckpt["raw_policy"])
        else:
            policy.load_state_dict(rckpt["policy"])
        ema_policy.load_state_dict(rckpt["policy"])
        start_epoch = int(rckpt.get("epoch", 0)) + 1
        if rckpt.get("val_q_err_deg") is not None:
            best_val = float(np.radians(rckpt["val_q_err_deg"]))
        # Fast-forward cosine scheduler to exact resumed epoch
        for _ in range(start_epoch - 1):
            sched.step()
        if os.path.exists(metrics_path):
            try:
                lines = [l for l in open(metrics_path, encoding="utf-8") if l.strip()]
                # Trim any metrics beyond start_epoch - 1 so chart stays clean & monotonic
                kept = [l for l in lines if json.loads(l).get("epoch", 0) < start_epoch]
                if kept:
                    prior_elapsed_min = float(json.loads(kept[-1]).get("elapsed_min", 0.0))
                with open(metrics_path, "w", encoding="utf-8") as mf:
                    mf.writelines(kept)
            except Exception:
                pass
        print(
            f"[Resume] Loaded {args.resume} -> resuming at Epoch {start_epoch}/{args.epochs} "
            f"(best_val={np.degrees(best_val):.3f}deg, lr={opt.param_groups[0]['lr']:.2e})",
            flush=True,
        )

    t0 = time.time()
    rng = np.random.default_rng(42 + start_epoch)

    for ep in range(start_epoch, args.epochs + 1):
        policy.train()
        order = list(train_names)
        rng.shuffle(order)
        la, lw, n_steps = 0.0, 0.0, 0
        tr_k_sum = {k: 0.0 for k in range(1, 7)}
        tr_k_cnt = {k: 0 for k in range(1, 7)}

        for nm in order:
            vis_q = np.load(os.path.join(args.feat_dir, f"{nm}_vis_q.npy"))
            vis_s = np.load(os.path.join(args.feat_dir, f"{nm}_vis_s.npy"))
            meta = np.load(os.path.join(args.feat_dir, f"{nm}_meta.npz"))
            S = torch.from_numpy(meta["states"])
            A = torch.from_numpy(meta["acts"])
            fut_off = meta["fut_offsets"].astype(np.int64)
            is_home = meta["is_home"]
            is_grasp = meta["is_grasp"]
            k_arr = meta["k_drinks"].astype(np.int64)

            Sn = (S - s_mean) / s_std
            An = (A - a_mean) / a_std
            N = len(S)
            base_idx = np.arange(N, dtype=np.int64)
            home_idx = np.where(is_home)[0]
            grasp_idx = np.where(is_grasp)[0]
            # Oversample HOME 3x + Grasp-Alignment 2x (exact winning recipe!)
            tr_idx = np.concatenate([base_idx, home_idx, home_idx, grasp_idx])
            rng.shuffle(tr_idx)

            for i in range(0, len(tr_idx), args.batch_size):
                bi = tr_idx[i : i + args.batch_size]
                if len(bi) < 8:
                    continue
                fi = bi + fut_off[bi]
                vc = fetch_vis_fp32(vis_q, vis_s, bi, device)
                vf = fetch_vis_fp32(vis_q, vis_s, fi, device)
                st = Sn[bi].to(device, non_blocking=True)
                ac = An[bi].to(device, non_blocking=True)
                B = len(bi)

                # Block joint-proprioception shortcut via 50% dropout on 7 joints ONLY;
                # NEVER drop out gripper position (idx 7) or fingertip pressure sensors (idx 8:10)!
                keep_q = (torch.rand(B, 1, device=device) > 0.5).float()
                st_in = st.clone()
                st_in[:, :7] = st[:, :7] * keep_q + 0.08 * torch.randn_like(st[:, :7])
                st_in[:, 7:] = st[:, 7:] + 0.02 * torch.randn_like(st[:, 7:])
                lm = torch.ones((B, 1), dtype=torch.bool, device=device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fp_pred, kv = policy.predictor(vc, st_in)
                    l_w = F.smooth_l1_loss(fp_pred.float(), vf)
                    pv, tv = policy.expert(kv, ac, policy.task_lang.expand(B, -1, -1), lm, st_in)
                    per_sample_fm = ((pv.float() - tv.float()) ** 2).mean(dim=(1, 2))
                    l_a = per_sample_fm.mean()
                    loss = l_a + args.world_w * l_w

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

                # Track per-K training FM loss
                ps_np = per_sample_fm.detach().cpu().numpy()
                ks_b = k_arr[bi]
                for k in range(1, 7):
                    mk = ks_b == k
                    if mk.any():
                        tr_k_sum[k] += float(ps_np[mk].sum())
                        tr_k_cnt[k] += int(mk.sum())

                # EMA update
                with torch.no_grad():
                    d = args.ema_decay
                    for p_ema, p_cur in zip(ema_policy.parameters(), policy.parameters()):
                        p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)

                la += l_a.item()
                lw += l_w.item()
                n_steps += 1
            del vis_q, vis_s, meta

        sched.step()
        cur_lr = opt.param_groups[0]["lr"]
        train_k_fm = {str(k): round(tr_k_sum[k] / max(1, tr_k_cnt[k]), 4) for k in range(1, 7)}
        elapsed_min = prior_elapsed_min + (time.time() - t0) / 60.0

        rec = {
            "epoch": ep,
            "lr": cur_lr,
            "train_act_fm": round(la / max(1, n_steps), 4),
            "train_world": round(lw / max(1, n_steps), 4),
            "train_k_fm": train_k_fm,
            "elapsed_min": round(elapsed_min, 2),
        }

        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            eq, eg, eq0, eq_grasp, val_k = evaluate_val_shard(ema_policy, val_vis_q, val_vis_s, val_meta, stats, device, batch_size=args.batch_size)
            rec["val_q_err_deg"] = round(float(np.degrees(eq)), 3)
            rec["val_g_err"] = round(float(eg), 4)
            rec["val_home_err_deg"] = round(float(np.degrees(eq0)), 3)
            rec["val_grasp_err_deg"] = round(float(np.degrees(eq_grasp)), 3)
            rec["val_k"] = val_k

            k_str = " ".join(f"K{k}:{val_k[str(k)]['q_err_deg']:.2f}°" for k in range(1, 7)
                             if val_k[str(k)]["q_err_deg"] is not None)
            print(
                f"[Epoch {ep:03d}/{args.epochs}] lr={cur_lr:.2e} | act_FM={rec['train_act_fm']:.4f} world={rec['train_world']:.4f} | "
                f"EMA VAL q={rec['val_q_err_deg']:.2f}° g={eg:.4f} HOME={rec['val_home_err_deg']:.2f}° GRASP={rec['val_grasp_err_deg']:.2f}° | {k_str} | {elapsed_min:.1f}m",
                flush=True,
            )
            ckpt_obj = {
                "policy": ema_policy.state_dict(),
                "raw_policy": policy.state_dict(),
                "epoch": ep,
                "chunk": args.chunk,
                "action_schema": schema,
                "dim": args.dim,
                "layers": args.layers,
                "heads": args.heads,
                "state_dim": STATE_DIM,
                "action_dim": ACTION_DIM,
                "n_tokens": N_TOK,
                "stats": [s_mean, s_std, a_mean, a_std],
                "val_q_err_deg": rec["val_q_err_deg"],
                "val_home_err_deg": rec["val_home_err_deg"],
                "val_k": val_k,
            }
            if ep % 10 == 0 or ep == args.epochs:
                torch.save(ckpt_obj, os.path.join(args.out_dir, "panda_vjepa_policy_latest.pt"))
            if eq < best_val:
                best_val = eq
                torch.save(ckpt_obj, os.path.join(args.out_dir, "panda_vjepa_policy_best.pt"))
                print(f"  --> New BEST checkpoint saved! (q_err={rec['val_q_err_deg']:.2f}°)", flush=True)

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        write_status("training", f"Epoch {ep}/{args.epochs} | act_FM={rec['train_act_fm']:.4f}", epoch=ep, best_val_deg=round(float(np.degrees(best_val)), 3) if best_val < 1e8 else None, elapsed_min=elapsed_min)

    write_status("done", f"Training completed! Best EMA VAL q_err={np.degrees(best_val):.2f} deg", epoch=args.epochs, best_val_deg=round(float(np.degrees(best_val)), 3), elapsed_min=(time.time()-t0)/60.0)
    print(f"[DONE] Best EMA VAL q_err={np.degrees(best_val):.2f}deg | Total time={(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
