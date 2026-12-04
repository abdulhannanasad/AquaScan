from types import SimpleNamespace

import numpy as np
import pytest
import torch

from floodsight.models import build_classifier, build_unet
from serving import inference
from serving.inference import ModelNotReady, ModelStore, fetch_from_registry
from serving.settings import load_settings


def _version(version, stage, run_id=None):
    return SimpleNamespace(version=str(version), current_stage=stage, run_id=run_id or f"run{version}")


class FakeClient:
    def __init__(self, versions):
        self.versions, self.downloads = versions, []

    def search_model_versions(self, query):
        return self.versions

    def download_artifacts(self, run_id, artifact, dst):
        self.downloads.append((run_id, artifact))
        (__import__("pathlib").Path(dst) / artifact).write_bytes(b"weights")


def test_registry_picks_the_newest_version_in_the_configured_stage(tmp_dir, monkeypatch):
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_dir))
    client = FakeClient(
        [_version(1, "Staging"), _version(2, "Archived"), _version(3, "Staging"), _version(10, "Staging")]
    )
    path, version, stage = fetch_from_registry(load_settings(), "AquaScan-x", "w.pt", client=client)
    assert (version, stage) == ("10", "Staging")  # numeric, not lexicographic, ordering
    assert path.read_bytes() == b"weights" and client.downloads == [("run10", "w.pt")]


def test_registry_caches_downloads(tmp_dir, monkeypatch):
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_dir))
    client = FakeClient([_version(1, "Staging")])
    fetch_from_registry(load_settings(), "AquaScan-x", "w.pt", client=client)
    fetch_from_registry(load_settings(), "AquaScan-x", "w.pt", client=client)
    assert len(client.downloads) == 1


def test_registry_falls_back_to_newest_any_stage(tmp_dir, monkeypatch):
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_dir))
    client = FakeClient([_version(1, "Archived"), _version(2, "None")])
    _, version, _ = fetch_from_registry(load_settings(), "AquaScan-x", "w.pt", client=client)
    assert version == "2"


def test_registry_without_versions_or_server_raises(tmp_dir, monkeypatch):
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_dir))
    with pytest.raises(RuntimeError, match="no versions"):
        fetch_from_registry(load_settings(), "AquaScan-x", "w.pt", client=FakeClient([]))
    for var in ("MLFLOW_TRACKING_URI", "DAGSHUB_REPO_OWNER", "DAGSHUB_REPO_NAME"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="no MLflow server"):
        fetch_from_registry(load_settings(), "AquaScan-x", "w.pt")


def test_store_loads_local_weights_and_predicts(tmp_dir, monkeypatch):
    seg_path, cls_path = tmp_dir / "unet_resnet34.pt", tmp_dir / "flood_classifier.pt"
    torch.save(build_unet(pretrained=False).state_dict(), seg_path)
    torch.save(build_classifier(pretrained=False).state_dict(), cls_path)
    monkeypatch.setattr(inference, "SEG_MAIN_WEIGHTS", seg_path)
    monkeypatch.setattr(inference, "CLS_MAIN_WEIGHTS", cls_path)
    monkeypatch.setenv("ALLOW_UNTRAINED", "0")

    store = ModelStore(load_settings())
    store.load()
    assert store.ready
    assert {v["status"] for v in store.status().values()} == {"ready"}
    assert {v["source"] for v in store.status().values()} == {"local"}

    rgb = np.random.default_rng(0).integers(0, 255, (90, 140, 3), dtype=np.uint8)
    assert 0.0 <= store.classify(rgb) <= 1.0
    mask = store.segment(rgb)
    assert mask.shape == (store.img_size, store.img_size) and set(np.unique(mask)) <= {0, 1}


def test_missing_models_raise_model_not_ready(monkeypatch):
    monkeypatch.setenv("ALLOW_UNTRAINED", "0")
    store = ModelStore(load_settings())
    store.load()
    assert not store.ready
    with pytest.raises(ModelNotReady):
        store.classify(np.zeros((64, 64, 3), dtype=np.uint8))


def test_failed_reload_keeps_the_previous_model(tmp_dir, monkeypatch):
    seg_path = tmp_dir / "unet_resnet34.pt"
    torch.save(build_unet(pretrained=False).state_dict(), seg_path)
    monkeypatch.setattr(inference, "SEG_MAIN_WEIGHTS", seg_path)
    monkeypatch.setattr(inference, "CLS_MAIN_WEIGHTS", tmp_dir / "missing.pt")
    monkeypatch.setenv("ALLOW_UNTRAINED", "0")
    store = ModelStore(load_settings())
    store.load()
    assert store.status()["segmentation"]["status"] == "ready"
    seg_path.write_bytes(b"corrupted")  # next reload cannot parse the file
    store.load()
    assert store.status()["segmentation"]["status"] == "ready"
    assert "reload_errors" in store.status()["segmentation"]
