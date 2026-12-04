"""Send test traffic to the API: fills the Grafana dashboard and can demonstrate drift.

Examples
  # normal traffic from the real test images
  python scripts/simulate_traffic.py --api http://localhost:8000 --images data/processed/classification/test --n 120
  # simulate a camera/sensor change: darken every image -> brightness/contrast drift
  python scripts/simulate_traffic.py --images data/processed/classification/test --n 120 --darken 0.3
  # add a few malformed uploads so the error panels move
  python scripts/simulate_traffic.py --n 60 --errors 5
Without --images (or if the folder is empty) synthetic noise images are used.
"""

import argparse
import io
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def load(path: Path | None, size: int, darken: float) -> bytes:
    if path is None:
        arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
    else:
        img = Image.open(path).convert("RGB")
    if darken != 1.0:
        img = Image.fromarray((np.asarray(img, dtype=np.float32) * darken).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--images", type=Path, help="folder of images (searched recursively)")
    ap.add_argument("--n", type=int, default=100, help="number of requests")
    ap.add_argument("--rate", type=float, default=4.0, help="requests per second (0 = as fast as possible)")
    ap.add_argument("--pair-ratio", type=float, default=0.2, help="fraction of requests that are before/after pairs")
    ap.add_argument("--darken", type=float, default=1.0, help="multiply pixel values (e.g. 0.3) to simulate drift")
    ap.add_argument("--errors", type=int, default=0, help="extra malformed uploads (expect HTTP 400)")
    ap.add_argument("--size", type=int, default=256, help="size of synthetic images")
    args = ap.parse_args()

    pool = (
        [p for p in args.images.rglob("*") if p.suffix.lower() in EXT] if args.images and args.images.is_dir() else []
    )
    print(f"{len(pool)} source images found" if pool else "no source images: using synthetic noise")
    pick = lambda: load(random.choice(pool) if pool else None, args.size, args.darken)  # noqa: E731

    jobs = ["ok"] * args.n + ["bad"] * args.errors
    random.shuffle(jobs)
    statuses, latencies = Counter(), []
    for i, job in enumerate(jobs, 1):
        t0 = time.perf_counter()
        try:
            if job == "bad":
                r = requests.post(f"{args.api}/predict", files={"image": ("bad.png", b"not an image")}, timeout=120)
            elif random.random() < args.pair_ratio:
                files = {"pre": ("pre.png", pick(), "image/png"), "post": ("post.png", pick(), "image/png")}
                r = requests.post(f"{args.api}/predict", files=files, timeout=120)
            else:
                r = requests.post(f"{args.api}/predict", files={"image": ("img.png", pick(), "image/png")}, timeout=120)
            statuses[r.status_code] += 1
            if r.status_code == 200:
                latencies.append((time.perf_counter() - t0) * 1000)
        except requests.RequestException as exc:
            statuses["conn_error"] += 1
            print(f"  request {i}: {exc}")
        if i % 20 == 0 or i == len(jobs):
            print(f"  sent {i}/{len(jobs)}  statuses={dict(statuses)}")
        if args.rate > 0:
            time.sleep(max(0.0, 1.0 / args.rate - (time.perf_counter() - t0)))

    if latencies:
        latencies.sort()
        p95 = latencies[int(0.95 * (len(latencies) - 1))]
        print(f"latency ms: median {statistics.median(latencies):.0f}, p95 {p95:.0f}")
    try:
        d = requests.get(f"{args.api}/drift", timeout=10).json()
        print(f"drift status: {d['status']}  drifted features: {d['drifted_features']}")
    except (requests.RequestException, ValueError, KeyError):
        pass


if __name__ == "__main__":
    main()
