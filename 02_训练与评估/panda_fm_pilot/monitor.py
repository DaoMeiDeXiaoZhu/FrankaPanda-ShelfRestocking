"""Read-only loopback monitor for the v2 Panda FM pilot. Python standard library only."""
import argparse
import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
EXPERIMENT = "FM小样本_20261230"
RUN = PROJECT / "04_训练结果" / EXPERIMENT
WEIGHTS = PROJECT / "05_检查点" / EXPERIMENT
GROUPS = ("train8", "train32", "val")
TRAIN_KEYS = ("step total loss fm world lr elapsed_s train_q_deg train_g "
              "val_q_deg val_g train_contact_deg val_contact_deg vram_gib "
              "train_xy_mm val_xy_mm train_contact_xy_mm val_contact_xy_mm "
              "train_contact_g val_contact_g train_p95_mm val_p95_mm train_contact_p95_mm "
              "val_contact_p95_mm geo grad_norm score best_score best_step").split()
CASE_KEYS = ("set plan_id seed k_drinks n_lying steps complete ordered returned_home "
             "stable_slots first_xy_mm first_dual first_held_next first_lift "
             "first_placed reason combination_seen").split()


def raw(path):
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return ""


def obj(line):
    try:
        d = json.loads(line, parse_constant=lambda x: None)
    except (ValueError, TypeError):
        return {}
    return d if isinstance(d, dict) else {}


def records(path, keys, index):
    # Concurrent writers may have an incomplete last JSON line.
    history = {}
    for line in raw(path).splitlines():
        row = obj(line)
        idx = tuple(row.get(k) for k in index)
        if any(not isinstance(k, (int, str)) for k in idx):
            continue
        history.setdefault(idx, {}).update({k: row[k] for k in keys if k in row})
    return list(history.values())


def file_details(path):
    try:
        s = path.stat()
        return {"bytes": s.st_size, "mtime": s.st_mtime}
    except OSError:
        return {}


def section(group):
    folder = RUN / group
    evaluation = RUN / group.replace("train", "eval")
    latest = file_details(folder / "metrics.jsonl")
    return dict(
        history=records(folder / "metrics.jsonl", TRAIN_KEYS, ("step",)),
        modified=latest.get("mtime"),
        config=obj(raw(folder / "config.json")),
        status=obj(raw(folder / "status.json")),
        checkpoints={key: file_details(WEIGHTS / group / (key + ".pt"))
                     for key in ("best", "latest")},
        evaluation=dict(
            progress=obj(raw(evaluation / "progress.json")),
            cases=records(evaluation / "cases.jsonl", CASE_KEYS, ("set", "plan_id")),
            summary=obj(raw(evaluation / "summary.json")),
        ),
    )


def safe(data):
    if isinstance(data, dict):
        return {k: safe(v) for k, v in data.items()}
    if isinstance(data, list):
        return [safe(v) for v in data]
    if isinstance(data, float) and not math.isfinite(data):
        return None
    return data


def snapshot():
    split = obj(raw(RUN / "split.json"))
    groups = {k: [p for p in split.get(k, []) if isinstance(p, int)] for k in GROUPS}
    ids = sorted(set().union(*groups.values()))
    # The independent evaluation set is never part of the feature-cache count.
    test = obj(raw(RUN / "test.json"))
    test = {k: [v for v in test.get(k, []) if isinstance(v, int)]
            for k in ("test", "seen", "unseen")}
    ready = []
    size = 0
    for pid in ids:
        paths = [RUN / "cache" / f"{pid:05d}.{suffix}" for suffix in ("npz", "npy")]
        sizes = [file_details(p).get("bytes", 0) for p in paths]
        if all(sizes):
            ready.append(pid)
            size += sum(sizes)
    return safe(dict(experiment=EXPERIMENT, now=time.time(), split=groups, test=test, unique=len(ids),
                     ready=ready, cache_bytes=size, train8=section("train8"),
                     train32=section("train32")))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            body = (HERE / "monitor.html").read_bytes()
            ctype = "text/html; charset=utf-8"
        elif path == "/api/status":
            body = json.dumps(snapshot(), ensure_ascii=False,
                              allow_nan=False, separators=(",", ":")).encode()
            ctype = "application/json; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; img-src data:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"FM pilot monitor  http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
