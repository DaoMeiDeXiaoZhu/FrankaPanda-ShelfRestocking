"""Local Real-Time Web Dashboard for Local RTX 5090 Zero-Compromise Panda VJEPA-Policy Training."""
import argparse
import glob
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from project_paths import DATA, FULL_RUN

RUN_DIR = str(FULL_RUN)
SHARD_DIR = str(DATA / "panda_train_shards")


def read_local_state():
    status = {"phase": "initializing", "detail": "Starting local RTX 5090 zero-compromise trainer...", "epoch": 0, "total_epochs": 100}
    sp = os.path.join(RUN_DIR, "out", "status.json")
    if os.path.exists(sp):
        try:
            with open(sp, "r", encoding="utf-8") as f:
                status = json.load(f)
        except Exception:
            pass

    metrics = []
    mp = os.path.join(RUN_DIR, "out", "metrics.jsonl")
    if os.path.exists(mp):
        try:
            with open(mp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("{"):
                        try:
                            metrics.append(json.loads(line))
                        except Exception:
                            pass
        except Exception:
            pass

    gpu = {"name": "RTX 5090", "mem_used": 0, "mem_total": 32607, "util": 0, "temp": 0}
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            vals = [v.strip() for v in res.stdout.strip().splitlines()[0].split(",")]
            if len(vals) >= 5:
                gpu = {
                    "name": vals[0],
                    "mem_used": int(float(vals[1])),
                    "mem_total": int(float(vals[2])),
                    "util": int(float(vals[3])),
                    "temp": int(float(vals[4])),
                }
    except Exception:
        pass

    n_shards = len(glob.glob(os.path.join(SHARD_DIR, "shard_*.npz")))
    n_feats = len(glob.glob(os.path.join(RUN_DIR, "feats", "*_vis_q.npy")))
    return {
        "status": status,
        "gpu": gpu,
        "metrics": metrics,
        "local_shards": n_shards,
        "local_feats": n_feats,
        "last_sync": time.strftime("%H:%M:%S"),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Panda VJEPA-Policy 本机 RTX 5090 满血全量训练监控</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding:20px; }
  .header { display:flex; justify-content:space-between; align-items:center; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:12px; }
  .header h1 { font-size:20px; font-weight:600; }
  .badge { background:#23863633; color:var(--green); border:1px solid #23863688; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(195px, 1fr)); gap:12px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .kpi-label { font-size:12px; color:var(--muted); margin-bottom:6px; }
  .kpi-val { font-size:22px; font-weight:700; }
  .kpi-sub { font-size:12px; color:var(--muted); margin-top:4px; }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(520px, 1fr)); gap:16px; margin-bottom:18px; }
  .chart-title { font-size:14px; font-weight:600; margin-bottom:10px; color:#c9d1d9; }
  canvas { max-height:300px; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
  th, td { border-bottom:1px solid var(--border); padding:8px 10px; text-align:center; }
  th { color:var(--muted); font-weight:600; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Franka Panda V-JEPA 2 Policy — 本机 RTX 5090 满血全量训练监控</h1>
      <div style="font-size:12px;color:#8b949e;margin-top:4px;">全量 428,610 密集关键帧 (10,800 条轨迹零抽样) · 双相机全分辨率 512 tokens (99.996% 精度 int8) + 指尖压力永不丢弃 · 本机刷新: <span id="sync">--</span></div>
    </div>
    <span id="phase-badge" class="badge">初始化中</span>
  </div>

  <div class="kpis">
    <div class="card"><div class="kpi-label">当前阶段 / 轮次</div><div class="kpi-val" id="kpi-ep">--</div><div class="kpi-sub" id="kpi-detail">--</div></div>
    <div class="card"><div class="kpi-label">最佳验证关节误差 (EMA)</div><div class="kpi-val" style="color:var(--green)" id="kpi-best">--</div><div class="kpi-sub" id="kpi-home">HOME: -- | GRASP: --</div></div>
    <div class="card"><div class="kpi-label">最新训练 Loss (FM / World)</div><div class="kpi-val" id="kpi-loss">--</div><div class="kpi-sub" id="kpi-lr">LR: --</div></div>
    <div class="card"><div class="kpi-label">本机 RTX 5090 状态</div><div class="kpi-val" id="kpi-gpu">--</div><div class="kpi-sub" id="kpi-gpu-sub">--</div></div>
    <div class="card"><div class="kpi-label">全量特征缓存进度</div><div class="kpi-val" id="kpi-prep">--</div><div class="kpi-sub">428,610 帧 · 512 tokens · ~309 GB</div></div>
  </div>

  <div class="grid2">
    <div class="card"><div class="chart-title">1. 总训练损失曲线 (Action Flow Matching & World Latent Loss)</div><canvas id="c-loss"></canvas></div>
    <div class="card"><div class="chart-title">2. 验证集关键物理误差 (全局 vs HOME 零泄漏 vs Grasp 抓取对准, deg)</div><canvas id="c-val"></canvas></div>
    <div class="card"><div class="chart-title">3. 按饮料瓶数 (K=1..6) 拆分 — 训练 Flow Matching Loss</div><canvas id="c-trk"></canvas></div>
    <div class="card"><div class="chart-title">4. 按饮料瓶数 (K=1..6) 拆分 — 验证集关节角误差 (deg)</div><canvas id="c-valk"></canvas></div>
  </div>

  <div class="card">
    <div class="chart-title">最新一轮各瓶数 (K=1..6) 详细指标对比</div>
    <table>
      <thead><tr><th>桌上瓶数</th><th>训练 FM Loss</th><th>验证 FM Loss</th><th>验证关节误差 (deg)</th><th>验证夹爪误差</th></tr></thead>
      <tbody id="k-table"><tr><td colspan="5" style="color:#8b949e">正在提取全量 428,610 帧冻结 V-JEPA 2 特征，首轮训练结束后自动显示...</td></tr></tbody>
    </table>
  </div>

<script>
const K_COLORS = ['#58a6ff', '#3fb950', '#d29922', '#f78166', '#bc8cff', '#ff7b72'];
function makeChart(id, datasets, yLabel) {
  return new Chart(document.getElementById(id), {
    type: 'line',
    data: { labels: [], datasets },
    options: {
      animation: false, responsive: true, interaction: { mode:'index', intersect:false },
      plugins: { legend: { labels: { color:'#c9d1d9', boxWidth:12 } } },
      scales: {
        x: { ticks:{ color:'#8b949e' }, grid:{ color:'#21262d' } },
        y: { ticks:{ color:'#8b949e' }, grid:{ color:'#21262d' }, title:{ display:true, text:yLabel, color:'#8b949e' } }
      }
    }
  });
}

const cLoss = makeChart('c-loss', [
  { label:'Action FM Loss', data:[], borderColor:'#58a6ff', tension:0.2, pointRadius:1 },
  { label:'World Latent Loss', data:[], borderColor:'#d29922', tension:0.2, pointRadius:1 }
], 'Loss');

const cVal = makeChart('c-val', [
  { label:'全局 Val q_err (°)', data:[], borderColor:'#3fb950', tension:0.2, pointRadius:2 },
  { label:'HOME 零泄漏误差 (°)', data:[], borderColor:'#58a6ff', tension:0.2, pointRadius:2 },
  { label:'Grasp 抓取对齐误差 (°)', data:[], borderColor:'#f78166', tension:0.2, pointRadius:2 }
], 'Degrees (°)');

const cTrK = makeChart('c-trk', [1,2,3,4,5,6].map((k,i)=>({
  label:`K=${k} 瓶`, data:[], borderColor:K_COLORS[i], tension:0.2, pointRadius:1
})), 'Train FM Loss');

const cValK = makeChart('c-valk', [1,2,3,4,5,6].map((k,i)=>({
  label:`K=${k} 瓶`, data:[], borderColor:K_COLORS[i], tension:0.2, pointRadius:2
})), 'Val q_err (°)');

async function refresh() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    document.getElementById('sync').textContent = d.last_sync;
    const st = d.status || {};
    document.getElementById('phase-badge').textContent = (st.phase || 'initializing').toUpperCase();
    document.getElementById('kpi-ep').textContent = st.epoch ? `${st.epoch} / ${st.total_epochs || 100}` : (st.phase || '准备中');
    document.getElementById('kpi-detail').textContent = st.detail || '--';
    document.getElementById('kpi-best').textContent = st.best_val_deg != null ? `${st.best_val_deg.toFixed(2)}°` : '--';

    const g = d.gpu || {};
    document.getElementById('kpi-gpu').textContent = `${g.util || 0}% · ${(g.mem_used/1024).toFixed(1)}/${(g.mem_total/1024).toFixed(0)} GB`;
    document.getElementById('kpi-gpu-sub').textContent = `温度: ${g.temp || 0}°C · ${g.name || 'RTX 5090'}`;
    document.getElementById('kpi-prep').textContent = `特征 ${d.local_feats}/${d.local_shards}`;

    const ms = d.metrics || [];
    if (ms.length > 0) {
      const last = ms[ms.length - 1];
      document.getElementById('kpi-loss').textContent = `${last.train_act_fm.toFixed(4)} / ${last.train_world.toFixed(4)}`;
      document.getElementById('kpi-lr').textContent = `LR: ${last.lr.toExponential(2)} · 已用 ${last.elapsed_min} min`;

      const eps = ms.map(m => 'E' + m.epoch);
      cLoss.data.labels = eps;
      cLoss.data.datasets[0].data = ms.map(m => m.train_act_fm);
      cLoss.data.datasets[1].data = ms.map(m => m.train_world);
      cLoss.update();

      cTrK.data.labels = eps;
      for (let k=1; k<=6; k++) {
        cTrK.data.datasets[k-1].data = ms.map(m => m.train_k_fm ? m.train_k_fm[String(k)] : null);
      }
      cTrK.update();

      const vms = ms.filter(m => m.val_q_err_deg != null);
      if (vms.length > 0) {
        const vlast = vms[vms.length - 1];
        document.getElementById('kpi-home').textContent = `HOME: ${vlast.val_home_err_deg}° | GRASP: ${vlast.val_grasp_err_deg}°`;
        const veps = vms.map(m => 'E' + m.epoch);
        cVal.data.labels = veps;
        cVal.data.datasets[0].data = vms.map(m => m.val_q_err_deg);
        cVal.data.datasets[1].data = vms.map(m => m.val_home_err_deg);
        cVal.data.datasets[2].data = vms.map(m => m.val_grasp_err_deg);
        cVal.update();

        cValK.data.labels = veps;
        for (let k=1; k<=6; k++) {
          cValK.data.datasets[k-1].data = vms.map(m => (m.val_k && m.val_k[String(k)]) ? m.val_k[String(k)].q_err_deg : null);
        }
        cValK.update();

        let rowsHtml = '';
        for (let k=1; k<=6; k++) {
          const ks = String(k);
          const trf = last.train_k_fm ? last.train_k_fm[ks] : '--';
          const vk = (vlast.val_k && vlast.val_k[ks]) ? vlast.val_k[ks] : {};
          rowsHtml += `<tr><td><b style="color:${K_COLORS[k-1]}">K = ${k} 瓶</b></td><td>${trf}</td><td>${vk.fm_loss ?? '--'}</td><td><b>${vk.q_err_deg != null ? vk.q_err_deg + '°' : '--'}</b></td><td>${vk.g_err ?? '--'}</td></tr>`;
        }
        document.getElementById('k-table').innerHTML = rowsHtml;
      }
    }
  } catch (e) {}
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/api/state":
            body = json.dumps(read_local_state()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8088)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Local RTX 5090 Zero-Compromise Monitor running at http://localhost:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
