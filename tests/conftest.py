"""Test configuration: runs the API with random weights and no external services."""

import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import pytest

# Must happen before `floodsight.config` is imported anywhere: it reads these at import time.
_TMP = Path(tempfile.mkdtemp(prefix="aquascan-tests-"))
os.environ["FLOODSIGHT_MODELS_DIR"] = str(_TMP / "models")  # empty on purpose: no real weights in tests
os.environ["FLOODSIGHT_METRICS_DIR"] = str(_TMP / "metrics")
os.environ["MODEL_SOURCE"] = "local"
os.environ["ALLOW_UNTRAINED"] = "1"
os.environ["ADMIN_TOKEN"] = "test-token"
os.environ["REFERENCE_PATH"] = str(_TMP / "no_reference.json")
for var in ("GITHUB_REPO", "GITHUB_DISPATCH_TOKEN", "AUTO_RETRAIN", "LOG_DIR"):
    os.environ.pop(var, None)

from fastapi.testclient import TestClient  # noqa: E402

from serving.api import create_app  # noqa: E402


def png_bytes(h: int = 120, w: int = 160, seed: int = 0, scale: float = 1.0) -> bytes:
    rng = np.random.default_rng(seed)
    img = (rng.integers(0, 255, (h, w, 3), dtype=np.uint8) * scale).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def tmp_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="aquascan-case-", dir=_TMP))


@pytest.fixture
def make_client(monkeypatch):
    """Build an app after applying env overrides; the lifespan (model load) runs on enter."""
    stack = ExitStack()

    def _make(**env: str) -> TestClient:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return stack.enter_context(TestClient(create_app()))

    yield _make
    stack.close()


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()
