"""Zero-dependency live training loss dashboard for O4 Audio-Agent v3-sft / v3-dpo.

Serves an auto-refreshing HTML chart at http://127.0.0.1:8765/ reading directly from
the live training task log file (every 5 seconds).
"""

from __future__ import annotations

import http.server
import json
import re
import socketserver
import sys
from pathlib import Path

LOG_PATH = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else r"C:\Users\LittleSatellite233\.gemini\antigravity-cli\brain\ccf5d8b7-5d86-4bb2-a95e-0962da9eb326\.system_generated\tasks\task-866.log"
)
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765

STEP_RE = re.compile(
    r"\[(?P<tag>v[34]-(?:sft|dpo|lora64))\s+(?:step\s+)?(?P<step>\d+)/(?P<total>\d+)\].*?"
    r"loss=(?P<loss>[0-9.]+)\s+ema=(?P<ema>[0-9.]+)"
    r"(?:.*?gn=(?P<gn>[0-9.]+))?"
    r"(?:.*?margin=(?P<margin>[+-]?[0-9.]+))?"
    r"(?:.*?pref_acc=(?P<acc>[0-9.]+)%)?"
    r".*?t=(?P<elapsed>[0-9.]+)m\s+eta=(?P<eta>[0-9.]+)m"
)


def parse_log() -> dict:
    points = []
    tag = "v3-sft"
    total = 921
    done = False
    if LOG_PATH.is_file():
        text = LOG_PATH.read_text(encoding="utf-8", errors="ignore")
        if "[bundle] exported" in text:
            done = True
        for m in STEP_RE.finditer(text):
            tag = m.group("tag")
            total = int(m.group("total"))
            points.append(
                dict(
                    step=int(m.group("step")),
                    loss=float(m.group("loss")),
                    ema=float(m.group("ema")),
                    gn=float(m.group("gn")) if m.group("gn") else None,
                    margin=float(m.group("margin")) if m.group("margin") else None,
                    acc=float(m.group("acc")) if m.group("acc") else None,
                    elapsed=float(m.group("elapsed")),
                    eta=float(m.group("eta")),
                )
            )
    return dict(tag=tag, total=total, done=done, log_path=str(LOG_PATH), points=points)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>O4 Audio-Agent v3 实时训练曲线</title>
<style>
  :root {
    --bg: #0b1020; --card: #131a2e; --border: #222d4d;
    --text: #e6ecff; --muted: #8b98be; --cyan: #38bdf8;
    --purple: #a78bfa; --amber: #fbbf24; --green: #34d399;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 24px; }
  .wrap { max-width: 1120px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
  h1 { font-size: 20px; font-weight: 600; letter-spacing: 0.3px; }
  .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: rgba(52,211,153,0.14); color: var(--green); border: 1px solid rgba(52,211,153,0.35); }
  .grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .label { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .val { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-bg { width: 100%; height: 8px; background: #1c2642; border-radius: 999px; overflow: hidden; margin-bottom: 18px; }
  .bar-fg { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--purple)); width: 0%; transition: width 0.5s ease; }
  .chart-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }
  .chart-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 13px; color: var(--muted); }
  .legend { display: flex; gap: 16px; font-size: 12px; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }
  svg { width: 100%; height: auto; display: block; }
  footer { font-size: 12px; color: var(--muted); text-align: right; margin-top: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1 id="title">O4 Audio-Agent v3-sft 实时训练曲线（2,000 均衡样本 · 2 Epochs）</h1>
    <span class="badge" id="status">LIVE · 每 5 秒刷新</span>
  </header>

  <div class="grid">
    <div class="card"><div class="label">当前步数</div><div class="val" id="k-step">-</div><div class="sub" id="k-pct">-</div></div>
    <div class="card"><div class="label">Loss EMA (平滑)</div><div class="val" style="color:var(--cyan)" id="k-ema">-</div><div class="sub" id="k-min">最低: -</div></div>
    <div class="card"><div class="label">当前 Step Loss</div><div class="val" style="color:var(--purple)" id="k-loss">-</div><div class="sub">Batch CE Loss</div></div>
    <div class="card"><div class="label">梯度范数 (Grad Norm)</div><div class="val" style="color:var(--amber)" id="k-gn">-</div><div class="sub">Clip @ 1.0</div></div>
    <div class="card"><div class="label">已用 / 预计剩余</div><div class="val" style="color:var(--green)" id="k-eta">-</div><div class="sub" id="k-el">已跑: -</div></div>
  </div>

  <div class="bar-bg"><div class="bar-fg" id="pbar"></div></div>

  <div class="chart-card">
    <div class="chart-head">
      <span>Loss &amp; EMA 趋势（虚线：v2 终值 0.42 / Ep1 分界线）</span>
      <div class="legend">
        <span><i class="dot" style="background:var(--cyan)"></i>Loss EMA</span>
        <span><i class="dot" style="background:rgba(167,139,250,0.65)"></i>Step Loss</span>
        <span><i class="dot" style="background:var(--green)"></i>v2 基准 (0.42)</span>
      </div>
    </div>
    <svg id="loss-svg" viewBox="0 0 1000 340"></svg>
  </div>

  <div class="chart-card">
    <div class="chart-head"><span>Gradient Norm 稳定性监控</span><span>理想范围：0.3 ~ 5.0</span></div>
    <svg id="gn-svg" viewBox="0 0 1000 150"></svg>
  </div>

  <footer id="foot">等待数据...</footer>
</div>

<script>
const EMBEDDED = __EMBEDDED_JSON__;

function renderLoss(data) {
  const pts = data.points || [];
  const total = data.total || 921;
  if (!pts.length) return;
  const last = pts[pts.length - 1];
  const minEma = Math.min(...pts.map(p => p.ema));
  const pct = (100 * last.step / total).toFixed(1);

  document.getElementById('k-step').textContent = `${last.step} / ${total}`;
  document.getElementById('k-pct').textContent = `进度 ${pct}% (${last.step <= total/2 ? 'Epoch 1' : 'Epoch 2'})`;
  document.getElementById('k-ema').textContent = last.ema.toFixed(4);
  document.getElementById('k-min').textContent = `最低 EMA: ${minEma.toFixed(4)}`;
  document.getElementById('k-loss').textContent = last.loss.toFixed(4);
  document.getElementById('k-gn').textContent = last.gn != null ? last.gn.toFixed(2) : '-';
  document.getElementById('k-eta').textContent = `${last.eta.toFixed(1)}m`;
  document.getElementById('k-el').textContent = `已跑: ${last.elapsed.toFixed(1)}m`;
  document.getElementById('pbar').style.width = `${Math.min(100, pct)}%`;
  document.getElementById('status').textContent = data.done ? 'COMPLETED · 已完成' : 'LIVE · 每 5 秒刷新';
  document.getElementById('foot').textContent = `最后更新: ${new Date().toLocaleTimeString()} · 采样点: ${pts.length} · 日志: ${data.log_path}`;

  // Draw Loss SVG
  const W = 1000, H = 340, padL = 56, padR = 24, padT = 18, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;
  const maxY = Math.max(1.25, ...pts.map(p => Math.max(p.loss, p.ema))) * 1.05;
  const minY = Math.max(0, Math.min(0.25, ...pts.map(p => Math.min(p.loss, p.ema))) * 0.9);
  const sx = s => padL + (s / total) * pw;
  const sy = v => padT + ph - ((v - minY) / (maxY - minY)) * ph;

  let svg = '';
  // Grid lines
  for (let i = 0; i <= 5; i++) {
    const v = minY + (maxY - minY) * (i / 5);
    const y = sy(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#1f2947" stroke-width="1"/>`;
    svg += `<text x="${padL-8}" y="${y+4}" fill="#8b98be" font-size="11" text-anchor="end">${v.toFixed(2)}</text>`;
  }
  for (let s = 0; s <= total; s += Math.round(total / 6)) {
    const x = sx(s);
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H-padB}" stroke="#19223b" stroke-width="1"/>`;
    svg += `<text x="${x}" y="${H-10}" fill="#8b98be" font-size="11" text-anchor="middle">${s}</text>`;
  }
  // Ep1 vertical divider
  const ep1X = sx(457);
  svg += `<line x1="${ep1X}" y1="${padT}" x2="${ep1X}" y2="${H-padB}" stroke="#64748b" stroke-dasharray="5,5" stroke-width="1.2"/>`;
  svg += `<text x="${ep1X+6}" y="${padT+14}" fill="#94a3b8" font-size="11">Epoch 1 结束 (457)</text>`;

  // v2 baseline horizontal line (0.42)
  if (0.42 >= minY && 0.42 <= maxY) {
    const y2 = sy(0.42);
    svg += `<line x1="${padL}" y1="${y2}" x2="${W-padR}" y2="${y2}" stroke="#34d399" stroke-dasharray="6,4" stroke-width="1.2" opacity="0.75"/>`;
    svg += `<text x="${W-padR-4}" y="${y2-5}" fill="#34d399" font-size="11" text-anchor="end">v2 终值 EMA ≈ 0.42</text>`;
  }

  // Raw loss polyline
  const rawPath = pts.map(p => `${sx(p.step).toFixed(1)},${sy(p.loss).toFixed(1)}`).join(' ');
  svg += `<polyline fill="none" stroke="rgba(167,139,250,0.55)" stroke-width="1.8" points="${rawPath}"/>`;

  // EMA polyline + area
  const emaPath = pts.map(p => `${sx(p.step).toFixed(1)},${sy(p.ema).toFixed(1)}`).join(' ');
  const area = `${sx(pts[0].step).toFixed(1)},${(H-padB).toFixed(1)} ` + emaPath + ` ${sx(last.step).toFixed(1)},${(H-padB).toFixed(1)}`;
  svg += `<polygon fill="rgba(56,189,248,0.10)" points="${area}"/>`;
  svg += `<polyline fill="none" stroke="#38bdf8" stroke-width="3" stroke-linejoin="round" points="${emaPath}"/>`;

  // Latest dot
  svg += `<circle cx="${sx(last.step)}" cy="${sy(last.ema)}" r="5" fill="#38bdf8" stroke="#0b1020" stroke-width="2"/>`;
  document.getElementById('loss-svg').innerHTML = svg;

  // Draw Grad Norm SVG
  const gnPts = pts.filter(p => p.gn != null);
  if (gnPts.length) {
    const GH = 150, gpadB = 26;
    const gph = GH - padT - gpadB;
    const maxG = Math.max(5.0, ...gnPts.map(p => Math.min(p.gn, 20.0))) * 1.1;
    const syg = v => padT + gph - (Math.min(v, maxG) / maxG) * gph;
    let gsvg = '';
    for (let i = 0; i <= 3; i++) {
      const v = maxG * (i / 3);
      const y = syg(v);
      gsvg += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#1f2947" stroke-width="1"/>`;
      gsvg += `<text x="${padL-8}" y="${y+4}" fill="#8b98be" font-size="11" text-anchor="end">${v.toFixed(1)}</text>`;
    }
    const gpath = gnPts.map(p => `${sx(p.step).toFixed(1)},${syg(p.gn).toFixed(1)}`).join(' ');
    gsvg += `<polyline fill="none" stroke="#fbbf24" stroke-width="2" points="${gpath}"/>`;
    document.getElementById('gn-svg').innerHTML = gsvg;
  }
}

async function poll() {
  try {
    const res = await fetch('/api/metrics', { cache: 'no-store' });
    if (res.ok) {
      const data = await res.json();
      renderLoss(data);
      return;
    }
  } catch (e) {}
  renderLoss(EMBEDDED);
}

poll();
setInterval(poll, 5000);
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/api/metrics"):
            payload = json.dumps(parse_log(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            html = HTML_TEMPLATE.replace("__EMBEDDED_JSON__", json.dumps(parse_log(), ensure_ascii=False)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)


def main():
    # Also write a static HTML snapshot to results folder
    snap = Path(r"D:\01-R&D\platonic-grafting\results\q4_o4_agent\v3_live_loss.html")
    snap.write_text(
        HTML_TEMPLATE.replace("__EMBEDDED_JSON__", json.dumps(parse_log(), ensure_ascii=False)),
        encoding="utf-8",
    )
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"[live-loss] serving http://127.0.0.1:{PORT}/ watching {LOG_PATH}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
