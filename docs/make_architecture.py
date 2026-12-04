"""Generate docs/architecture.svg (render to PNG with: python docs/render_diagram.py)."""
import sys
from html import escape

W, H = 1280, 850
C = {"req": "#2563eb", "cicd": "#16a34a", "retrain": "#ea580c", "mon": "#7c3aed"}
out = []


def add(s):
    out.append(s)


def group(x, y, w, h, title, fill, stroke):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{stroke}" stroke-width="1.5" stroke-dasharray="6 4"/>')
    add(f'<text x="{x + 16}" y="{y + 24}" class="grp" fill="{stroke}">{escape(title)}</text>')


def box(x, y, w, h, title, lines=(), accent="#334155"):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="#fff" stroke="{accent}" stroke-width="1.6"/>')
    add(f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{accent}"/>')
    add(f'<text x="{x + 18}" y="{y + 24}" class="t">{escape(title)}</text>')
    for i, ln in enumerate(lines):
        add(f'<text x="{x + 18}" y="{y + 44 + i * 16}" class="s">{escape(ln)}</text>')


def arrow(pts, color, label=None, lx=None, ly=None, dashed=False, anchor="start"):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    dash = ' stroke-dasharray="7 5"' if dashed else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{dash} marker-end="url(#m-{color[1:]})"/>')
    if label:
        for i, ln in enumerate(label.split("\n")):
            t = escape(ln)
            add(f'<text x="{lx}" y="{ly + i * 13}" class="lb" text-anchor="{anchor}" fill="{color}" '
                f'stroke="#fff" stroke-width="4" paint-order="stroke">{t}</text>')


add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica, Arial, DejaVu Sans, sans-serif">')
add("<defs>" + "".join(
    f'<marker id="m-{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in C.values()) + "</defs>")
add("<style>.grp{font:700 13px Helvetica,Arial,sans-serif;letter-spacing:.04em}.t{font:700 14px Helvetica,Arial,sans-serif;fill:#0f172a}"
    ".s{font:12px Helvetica,Arial,sans-serif;fill:#475569}.lb{font:600 11px Helvetica,Arial,sans-serif}"
    ".h{font:700 22px Helvetica,Arial,sans-serif;fill:#0f172a}.hs{font:13px Helvetica,Arial,sans-serif;fill:#64748b}</style>")
add(f'<rect width="{W}" height="{H}" fill="#f8fafc"/>')
add('<text x="30" y="40" class="h">AquaScan / FloodSight: production architecture</text>')
add('<text x="30" y="60" class="hs">Data and models (DagsHub) · CI/CD (GitHub Actions) · serving and monitoring (AWS EC2, Docker Compose)</text>')

# groups
group(30, 80, 280, 570, "SOURCE & CI/CD · GitHub", "#f0fdf4", "#15803d")
group(410, 80, 840, 150, "DATA & MODELS · DagsHub", "#fff7ed", "#c2410c")
group(410, 270, 840, 430, "RUNTIME · AWS EC2 (Ubuntu, t3.medium) · Docker Compose", "#eff6ff", "#1d4ed8")

# left column
box(50, 112, 240, 38, "Developer", [], "#15803d")
box(50, 195, 240, 62, "GitHub repository", ["code · dvc.lock · workflows"], "#15803d")
box(50, 285, 240, 112, "CI/CD  (ci.yml)", ["1 lint (ruff)  2 pytest (42+ tests)", "3 validate compose + Prometheus", "4 build images + smoke test", "5 push to GHCR · 6 deploy"], "#15803d")
box(50, 430, 240, 56, "GHCR image registry", ["aquascan-api · aquascan-ui"], "#15803d")
box(50, 520, 240, 110, "Retrain  (retrain.yml)", ["dvc pull · dvc repro --force", "evaluate · quality gate", "(F1 ≥ 0.90, mIoU ≥ 0.78)", "refresh drift reference · dvc push"], "#ea580c")

# DagsHub
box(430, 120, 380, 92, "DVC remote storage (S3-compatible)", ["versioned dataset, processed splits,", "model .pt files, metrics/reference_stats.json"], "#c2410c")
box(850, 120, 380, 92, "MLflow tracking + Model Registry", ["runs, params, metrics; models registered", "per version; API serves stage = Staging"], "#c2410c")

# runtime
box(440, 330, 190, 82, "Streamlit UI  :8501", ["single image · before/after", "monitoring tab"], "#1d4ed8")
box(700, 330, 260, 150, "FastAPI inference API  :8000", ["POST /predict   GET /health", "GET /metrics   GET /drift", "POST /retrain, /reload (admin)", "ModelStore: U-Net + ResNet-18", "PSI drift monitor (200-req window)"], "#1d4ed8")
box(1000, 330, 230, 110, "Structured JSON logs", ["request_id · latency · status", "drift + retrain events", "docker compose logs api"], "#7c3aed")
box(700, 545, 190, 100, "Prometheus  :9090", ["scrape /metrics (10 s)", "alert rules: 5xx, p95 latency,", "drift, retrain recommended"], "#7c3aed")
box(930, 545, 190, 100, "Grafana  :3000", ["provisioned dashboard", "14 panels: latency, errors,", "PSI per feature, versions"], "#7c3aed")
box(440, 735, 560, 54, "Users (browser / API clients)", ["upload image(s), read dashboards"], "#334155")

# arrows: request flow
arrow([(535, 735), (535, 412)], C["req"], "HTTPS/HTTP", 545, 650)
arrow([(630, 371), (700, 371)], C["req"], "REST", 637, 362)
arrow([(900, 330), (900, 212)], C["req"], "load Staging models\n(hot reload)", 910, 262)
# CI/CD
arrow([(170, 150), (170, 195)], C["cicd"], "git push", 180, 177)
arrow([(170, 257), (170, 285)], C["cicd"])
arrow([(170, 397), (170, 430)], C["cicd"], "push", 180, 418)
arrow([(290, 458), (410, 458)], C["cicd"], "SSH deploy\ncompose up", 346, 475)
# retraining
arrow([(290, 575), (330, 575), (330, 166), (430, 166)], C["retrain"])
arrow([(740, 330), (740, 252), (290, 252)], C["retrain"], "workflow_dispatch (drift persists)", 735, 245, anchor="end")
# monitoring
arrow([(795, 545), (795, 480)], C["mon"], "scrape", 803, 515)
arrow([(930, 595), (890, 595)], C["mon"], "query", 894, 583, anchor="start")
arrow([(960, 400), (1000, 400)], C["mon"])
arrow([(985, 735), (985, 645)], C["req"], "view", 993, 672)

# legend
add('<rect x="1030" y="715" width="220" height="110" rx="10" fill="#fff" stroke="#cbd5e1"/>')
for i, (k, lab) in enumerate([("req", "request / model flow"), ("cicd", "CI/CD and deploy"), ("retrain", "retraining loop"), ("mon", "monitoring")]):
    y = 740 + i * 20
    add(f'<line x1="1046" y1="{y}" x2="1086" y2="{y}" stroke="{C[k]}" stroke-width="3"/><text x="1096" y="{y + 4}" class="s">{lab}</text>')
add("</svg>")
open(sys.argv[1] if len(sys.argv) > 1 else "docs/architecture.svg", "w").write("\n".join(out))
print("ok")
