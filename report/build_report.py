"""Build report/AquaScan_Deliverable2_Report.pdf (4 pages).

Usage:  python report/build_report.py            (run with a Python that has Playwright + Chromium)
Fill in LINKS below, drop PNGs named like SHOTS into report/screenshots/, re-run.
Missing screenshots/links show as visible placeholders so they cannot be overlooked.
"""
import base64
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHOT_DIR = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report" / "screenshots"
OUT = ROOT / "report" / "AquaScan_Deliverable2_Report.pdf"

LINKS = {  # <-- edit these
    "GitHub repository": "",
    "DagsHub repository / MLflow server": "",
    "Live UI (Streamlit)": "",
    "Live API (/docs, /health)": "",
    "Grafana dashboard": "",
}
SHOTS = [
    ("01_ci_passing.png", "GitHub Actions: lint, tests, build, deploy all green"),
    ("02_containers.png", "docker compose ps: api, ui, prometheus, grafana healthy"),
    ("03_grafana.png", "Grafana: latency, errors, PSI drift during demo traffic"),
    ("04_prometheus_alerts.png", "Prometheus alerts / structured JSON logs"),
    ("05_live_ui.png", "Live Streamlit UI with a real prediction"),
    ("06_live_api.png", "Live API: /docs and /health response"),
]

ev = json.loads((ROOT / "metrics" / "eval_summary.json").read_text())
seg = ev["segmentation"]["main_unet_resnet34"]
cls_key = next(k for k in ev["classification"] if k.startswith("main"))
cls = ev["classification"][cls_key]


def img_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def link_row(name, url):
    val = f'<a href="{url}">{url}</a>' if url else '<span class="ph">add link before submitting</span>'
    return f"<tr><td>{name}</td><td>{val}</td></tr>"


def shot(fname, cap):
    p = SHOT_DIR / fname
    body = (f'<img src="{img_uri(p)}">' if p.exists()
            else f'<div class="slot">screenshot missing<br><code>{fname}</code></div>')
    return f'<figure>{body}<figcaption>{cap}</figcaption></figure>'


html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 15mm; }}
@page wide {{ size: A4 landscape; margin: 10mm 12mm; }}
body {{ font: 10pt/1.42 Helvetica, Arial, sans-serif; color: #0f172a; }}
h1 {{ font-size: 22pt; margin: 0 0 2pt; }} h2 {{ font-size: 13pt; margin: 14pt 0 4pt; color: #1d4ed8; }}
.sub {{ color: #64748b; margin-bottom: 10pt; }}
table {{ border-collapse: collapse; width: 100%; margin: 4pt 0; }}
td, th {{ border: 1px solid #cbd5e1; padding: 4pt 6pt; text-align: left; vertical-align: top; font-size: 9.5pt; }}
th {{ background: #f1f5f9; }}
.ph {{ background: #fef9c3; color: #854d0e; padding: 0 4pt; border-radius: 3pt; }}
.page {{ break-after: page; }} .wide {{ page: wide; break-after: page; }} .wide img {{ width: 100%; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8pt; }}
figure {{ margin: 0; border: 1px solid #e2e8f0; padding: 4pt; border-radius: 4pt; }}
figure img {{ width: 100%; max-height: 62mm; object-fit: contain; display: block; }}
figcaption {{ font-size: 8.5pt; color: #475569; margin-top: 3pt; }}
.slot {{ height: 52mm; display: flex; flex-direction: column; align-items: center; justify-content: center;
  border: 2px dashed #f59e0b; background: #fffbeb; color: #92400e; text-align: center; }}
ul {{ margin: 3pt 0 3pt 14pt; padding: 0; }} li {{ margin: 1.5pt 0; }}
code {{ background: #f1f5f9; padding: 0 2pt; font-size: 9pt; }}
.note {{ font-size: 8.8pt; color: #475569; }}
</style></head><body>

<section class="page">
<h1>AquaScan / FloodSight</h1>
<div class="sub">Deliverable 2: productionizing the Phase 1 flood-detection pipeline (API, containers, CI/CD, monitoring, cloud)</div>
<h2>Links</h2>
<table>{''.join(link_row(k, v) for k, v in LINKS.items())}</table>
<h2>Summary</h2>
<p>Phase 1 produced two models from satellite imagery, tracked with DVC and MLflow on DagsHub: a U-Net (ResNet-34) that
segments surface water, and a ResNet-18 that estimates the probability that a single image shows a flood. Comparing the water
masks of a before and after image gives the newly flooded area. Phase 2 turns this into a service that can be deployed,
observed and retrained, without touching the Phase 1 code (those files are DVC stage dependencies, so editing them would
invalidate the pipeline).</p>
<table>
<tr><th>Model (Phase 1 test set)</th><th>Result</th><th>Baseline</th><th>CPU latency</th></tr>
<tr><td>U-Net ResNet-34, water segmentation ({ev['segmentation']['test_samples']} images)</td><td>mIoU {seg['miou']:.3f}, Dice {seg['dice']:.3f}</td><td>CNN mIoU 0.759</td><td>{seg['cpu_latency_ms']:.0f} ms</td></tr>
<tr><td>ResNet-18, flood classification ({ev['classification']['test_samples']} images)</td><td>F1 {cls['f1']:.3f}, AUC {cls['roc_auc']:.3f}</td><td>Logistic regression F1 0.819</td><td>{cls.get('cpu_latency_ms', 62.57):.0f} ms</td></tr>
</table>
<h2>What was delivered</h2>
<table>
<tr><th style="width:24%">Requirement</th><th>Implementation</th></tr>
<tr><td>Inference API</td><td>FastAPI: <code>POST /predict</code> (one image gives flood probability and water mask; two images give the flood-change mask),
<code>GET /health</code> (503 until both models are loaded), plus <code>/metrics</code>, <code>/drift</code> and token-protected <code>/retrain</code>, <code>/reload</code>. Uploads are size- and type-checked.</td></tr>
<tr><td>Frontend</td><td>Streamlit app with single-image, before/after and monitoring tabs; talks to the API over HTTP only.</td></tr>
<tr><td>Containers</td><td>Multi-stage, non-root, CPU-only PyTorch image for the API; separate UI image; <code>docker compose up --build</code> starts API, UI, Prometheus and Grafana with health checks.</td></tr>
<tr><td>CI/CD</td><td>GitHub Actions on every push: ruff, pytest, compose and Prometheus config validation, image build with smoke test; on <code>main</code> push to GHCR and deploy over SSH to EC2.</td></tr>
<tr><td>Cloud</td><td>AWS EC2 (t3.medium) running the compose stack; step-by-step in <code>docs/DEPLOYMENT.md</code>.</td></tr>
<tr><td>Monitoring and retraining</td><td>Prometheus metrics, alert rules, a provisioned Grafana dashboard, structured JSON logs, PSI drift detection, and a hook that starts a retraining workflow.</td></tr>
</table>
</section>

<section class="wide">
<h1 style="font-size:16pt">Architecture</h1>
<img src="{img_uri(ROOT / 'docs' / 'architecture.png')}">
</section>

<section class="page">
<h1 style="font-size:16pt">Evidence</h1>
<p class="note">Screenshots taken from the live deployment.</p>
<div class="grid">{''.join(shot(f, c) for f, c in SHOTS)}</div>
</section>

<section>
<h1 style="font-size:16pt">Design and operations</h1>
<h2>Model delivery</h2>
<p>Images contain no weights. At start-up the API loads <code>models/*.pt</code> if present, otherwise the newest <b>Staging</b>
version of each model from the DagsHub MLflow registry (state dict loaded with <code>weights_only=True</code>, cached per version).
A reload swaps models only after the new ones load, so a bad version cannot take the service down. The retrain workflow
calls <code>/reload</code> when it finishes.</p>
<h2>Monitoring</h2>
<ul>
<li><b>Service health:</b> request count by endpoint and status, latency histograms, per-model inference time, readiness gauge; alerts on 5xx rate, p95 latency and API down.</li>
<li><b>Data drift:</b> Population Stability Index over a rolling window of 200 requests on brightness, contrast and colour statistics, compared with statistics of the training data (<code>metrics/reference_stats.json</code>, produced by a new DVC stage).</li>
<li><b>Prediction drift:</b> the same test on the model's own outputs (flood probability, water coverage), reference built from the validation split only.</li>
<li>PSI &lt; 0.1 stable, 0.1 to 0.25 moderate, above 0.25 drift; drift is flagged when at least two features exceed it.</li>
<li><b>Logs:</b> one JSON line per request with request id, latency and status, plus drift and retrain events.</li>
</ul>
<h2>Retraining loop</h2>
<p>When drift persists for three consecutive checks the API marks retraining as recommended. A person (or, if
<code>AUTO_RETRAIN=1</code>, the API with a 24 h cooldown) triggers a GitHub <code>workflow_dispatch</code>. The workflow pulls the data with DVC,
retrains, evaluates, applies a <b>quality gate</b> (classifier F1 at least 0.90, U-Net mIoU at least 0.78), refreshes the drift reference,
pushes data and models, and opens a review branch with the new <code>dvc.lock</code> and metrics.</p>
<h2>Testing and security</h2>
<p>42+ pytest tests cover the API, change detection, drift maths, registry loading (against a local MLflow registry),
reference building and the retrain hook. Admin endpoints need a token compared in constant time; workflow inputs are passed
through environment variables, not interpolated into shell; <code>/health</code> never exposes server paths or error text; secrets live in
GitHub secrets and the server's <code>.env</code>.</p>
<h2>Limitations</h2>
<ul>
<li>Drift shows that inputs or outputs changed, not that accuracy fell: production images have no labels.</li>
<li>One API worker by design, since drift windows and metrics are held in process memory.</li>
<li>Prometheus and the admin endpoints are not public; put the API behind HTTPS before exposing <code>/retrain</code> beyond a demo.</li>
<li>Staging is what is served, so only models that pass the quality gate should be promoted or kept there.</li>
</ul>
</section>
</body></html>"""

tmp = ROOT / "report" / "_report.html"
tmp.write_text(html, encoding="utf-8")
from playwright.sync_api import sync_playwright  # noqa: E402

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(tmp.as_uri())
    pg.pdf(path=str(OUT), prefer_css_page_size=True, print_background=True)
    b.close()
tmp.unlink()
print(OUT)
