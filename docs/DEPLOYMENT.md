# Phase 2: deployment and operations guide

Everything below is what you run **once** to go from the Phase 1 repository to a live, monitored service.
Items marked **(you)** need your accounts (GitHub, AWS, DagsHub); nothing else does.

## 0. What was added

| Area | Files |
|---|---|
| Inference API (`/predict`, `/health`, `/metrics`, `/drift`, admin hooks) | `serving/` |
| Streamlit dashboard | `frontend/app.py` |
| Containers | `Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` |
| Monitoring | `monitoring/` (Prometheus, alert rules, Grafana dashboard) |
| CI/CD and retraining | `.github/workflows/ci.yml`, `.github/workflows/retrain.yml`, `scripts/quality_gate.py` |
| Drift reference (new DVC stage) | `pipeline/make_reference.py`, stage `reference` in `dvc.yaml` |
| Tests | `tests/` (42+ tests) |

No Phase 1 file was changed (they are DVC stage dependencies; editing them would invalidate `dvc.lock`).

## 1. Run it locally

```bash
cp .env.example .env            # fill DAGSHUB_REPO_OWNER/NAME, MLFLOW_TRACKING_USERNAME/PASSWORD, ADMIN_TOKEN
docker compose up --build
```

| URL | What |
|---|---|
| http://localhost:8501 | Streamlit UI |
| http://localhost:8000/docs | API (Swagger) |
| http://localhost:3000 | Grafana (login `admin` / `GRAFANA_PASSWORD`, default `admin`) |
| http://localhost:9090 | Prometheus (localhost only) |

**Where the models come from** (`MODEL_SOURCE=auto`): `./models/*.pt` if present (after `dvc pull models`),
otherwise the newest **Staging** version in the DagsHub MLflow Model Registry. With neither, `/health` answers
503 and the container reports unhealthy. To smoke-test the plumbing with random weights (meaningless predictions):
`ALLOW_UNTRAINED=1 docker compose up --build`.

## 2. Create the drift reference (once, after `dvc pull`)

Drift detection compares live traffic with statistics of the training data. Generate them with the models you serve:

```bash
dvc pull
dvc repro reference                         # writes metrics/reference_stats.json
git add dvc.yaml dvc.lock metrics/reference_stats.json && git commit -m "Add drift reference"
```

Until this file exists, `/drift` reports `no_reference` and nothing is flagged. Rebuild the API image after
committing it (CI does this on push). The retrain workflow refreshes it automatically.

## 3. GitHub **(you)**

1. Create a GitHub repository and push this project to it (keep DagsHub as a second remote if you like:
   `git remote add github https://github.com/<you>/AquaScan.git && git push github main`).
2. Open the **Actions** tab. The `CI/CD` workflow runs on every push: lint, tests, Prometheus/compose validation,
   image builds with a smoke test. The first run is the first time the Dockerfiles are built, so read its log
   if a step fails.
3. On `main`, the images are pushed to `ghcr.io/<owner>/aquascan-api` and `aquascan-ui`.

## 4. AWS EC2 **(you)**

1. Launch **Ubuntu 24.04, t3.medium** (2 vCPU / 4 GB; PyTorch plus four containers does not fit in a micro/small),
   20 GB gp3 disk, and attach an Elastic IP. Stop the instance when you are not demoing: it is not free-tier.
2. Security group inbound rules: **22** (your IP only), **8501** (UI), **3000** (Grafana), optionally **8000** (API).
   Leave **9090** closed (Prometheus has no login; it is bound to localhost by default).
3. On the server:
   ```bash
   sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2
   sudo usermod -aG docker $USER && newgrp docker
   mkdir -p ~/aquascan && cd ~/aquascan
   nano .env            # copy .env.example; set DAGSHUB_*, MLFLOW_TRACKING_*, ADMIN_TOKEN, GRAFANA_PASSWORD,
                        # GRAFANA_URL=http://<elastic-ip>:3000, and optionally GRAFANA_ANONYMOUS=true for read-only demo access
   chmod 600 .env
   ```
4. Add these in GitHub (Settings > Secrets and variables > Actions):

   | Kind | Name | Value |
   |---|---|---|
   | secret | `EC2_HOST` | Elastic IP |
   | secret | `EC2_USER` | `ubuntu` |
   | secret | `EC2_SSH_KEY` | private key whose public half is in `~/.ssh/authorized_keys` on the server |
   | variable | `DEPLOY_ENABLED` | `true` |

5. Push to `main`. The `deploy` job copies `docker-compose.yml` and `monitoring/` to the server, pulls the new
   images from GHCR, restarts the stack and waits for `/health`. Your live endpoints are then
   `http://<elastic-ip>:8501` (UI), `http://<elastic-ip>:8000/docs` (API) and `http://<elastic-ip>:3000` (Grafana).

## 5. Retraining hook **(you)**

**Workflow secrets** (for `retrain.yml`): `DAGSHUB_REPO_OWNER`, `DAGSHUB_REPO_NAME`, `MLFLOW_TRACKING_USERNAME`,
`MLFLOW_TRACKING_PASSWORD` (a DagsHub access token; it is also used as the DVC S3 key). Optional: `API_URL` and
`ADMIN_TOKEN` so a finished retrain tells the live API to reload.

**Letting the API start the workflow**: create a fine-grained GitHub token for this repository with
*Actions: Read and write*, then add to the server's `.env`: `GITHUB_REPO=<owner>/AquaScan`,
`GITHUB_DISPATCH_TOKEN=<token>`. Test it:

```bash
curl -X POST "http://<elastic-ip>:8000/retrain?reason=test" -H "X-Admin-Token: <ADMIN_TOKEN>"
```

Set `AUTO_RETRAIN=1` to start retraining automatically after drift persists for 3 consecutive checks (24 h cooldown).
Default is off: a person decides.

What a retrain does: `dvc pull` → retrain with `dvc repro --force` → evaluate → **quality gate**
(`scripts/quality_gate.py`: classifier F1 ≥ 0.90, U-Net mIoU ≥ 0.78) → refresh the drift reference → `dvc push` →
push a `retrain/<run>` branch with the new `dvc.lock` and metrics for review → reload the API. New model versions
land in the MLflow registry's **Staging** stage, which is what the API serves.

## 6. Generate demo traffic and take the report screenshots

```bash
# normal traffic (use your real test images so the numbers are meaningful)
python scripts/simulate_traffic.py --api http://<elastic-ip>:8000 --images data/processed/classification/test --n 150 --errors 5
# simulate a shift in the imagery: brightness/contrast drift, then the retraining recommendation
python scripts/simulate_traffic.py --api http://<elastic-ip>:8000 --images data/processed/classification/test --n 150 --darken 0.3
```

Save PNGs into `report/screenshots/` with these names, then run `python report/build_report.py`:

| File | Screenshot |
|---|---|
| `01_ci_passing.png` | GitHub Actions run, all jobs green |
| `02_containers.png` | `docker compose ps` on the server (4 services, healthy) |
| `03_grafana.png` | Grafana dashboard during/after the demo traffic |
| `04_prometheus_alerts.png` | Prometheus > Alerts (through `ssh -L 9090:localhost:9090`), or the JSON logs: `docker compose logs api` |
| `05_live_ui.png` | Streamlit UI showing a real prediction on the live URL |
| `06_live_api.png` | `/docs` or a `curl .../health` on the live URL |

## 7. Things to know

- **One API worker, on purpose.** The drift window and Prometheus counters live in process memory.
- **Drift = PSI on simple image statistics** (brightness, contrast, colour ratios) plus the model's own outputs
  (flood probability, water coverage). It tells you the input or behaviour changed, not that accuracy dropped:
  there are no labels in production.
- **Retraining uses the DVC-tracked dataset.** To learn from new imagery, add labelled images with
  `dvc add`, commit, and push before triggering the workflow.
- **Staging is what is served.** A model that fails the quality gate is still registered in Staging by the Phase 1
  training code, and a restart would load it. Fix by promoting only good versions to `Production` and setting
  `MODEL_STAGE=Production`.
- **Prometheus and the admin endpoints are not public by default.** Put the API behind HTTPS (e.g. Caddy or an ALB)
  before exposing `/retrain` beyond a demo.
