import pytest

from serving import retrain
from serving.retrain import RetrainNotConfigured, RetrainPolicy
from serving.settings import load_settings

DRIFT = {"drift_detected": True, "drifted_features": ["brightness", "contrast"]}
CALM = {"drift_detected": False, "drifted_features": []}


def _policy(monkeypatch, calls, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    settings = load_settings()
    return RetrainPolicy(settings, trigger=lambda s, reason: calls.append(reason) or {"repo": "o/r"})


def test_recommendation_needs_consecutive_drift_reports(monkeypatch):
    policy = _policy(monkeypatch, [], DRIFT_CONSECUTIVE="3")
    policy.observe(DRIFT)
    policy.observe(DRIFT)
    assert policy.recommended is False
    policy.observe(CALM)  # a calm report resets the streak
    policy.observe(DRIFT)
    policy.observe(DRIFT)
    assert policy.recommended is False
    policy.observe(DRIFT)
    assert policy.recommended is True


def test_manual_trigger_dispatches_and_records_time(monkeypatch):
    calls = []
    policy = _policy(monkeypatch, calls)
    policy.trigger("because", source="manual")
    assert calls == ["because"]
    assert policy.last_trigger_ts is not None


def test_auto_retrain_is_off_by_default(monkeypatch):
    calls = []
    policy = _policy(monkeypatch, calls, DRIFT_CONSECUTIVE="1", AUTO_RETRAIN="0")
    policy.observe(DRIFT)
    assert policy.recommended is True
    assert calls == []


def test_auto_retrain_fires_once_then_respects_cooldown(monkeypatch):
    calls = []
    policy = _policy(monkeypatch, calls, DRIFT_CONSECUTIVE="1", AUTO_RETRAIN="1", RETRAIN_COOLDOWN_S="3600")
    started = []
    monkeypatch.setattr(
        retrain.threading,
        "Thread",
        lambda target, args, daemon: type("T", (), {"start": lambda self: (started.append(1), target(*args))})(),
    )
    policy.observe(DRIFT)
    policy.observe(DRIFT)
    assert len(calls) == 1 and "brightness" in calls[0]


def test_dispatch_requires_configuration(monkeypatch):
    for var in ("GITHUB_REPO", "GITHUB_DISPATCH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RetrainNotConfigured):
        retrain.dispatch_github_workflow(load_settings(), "x")


def test_dispatch_calls_the_github_api(monkeypatch):
    seen = {}

    class Resp:
        status_code = 204
        text = ""

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, json=json)
        return Resp()

    monkeypatch.setenv("GITHUB_REPO", "me/AquaScan")
    monkeypatch.setenv("GITHUB_DISPATCH_TOKEN", "ghp_secret")
    monkeypatch.setattr(retrain.requests, "post", fake_post)
    retrain.dispatch_github_workflow(load_settings(), "drift")
    assert seen["url"] == "https://api.github.com/repos/me/AquaScan/actions/workflows/retrain.yml/dispatches"
    assert seen["headers"]["Authorization"] == "Bearer ghp_secret"
    assert seen["json"]["ref"] == "main" and seen["json"]["inputs"]["reason"] == "drift"


def test_dispatch_surfaces_github_errors(monkeypatch):
    class Resp:
        status_code = 404
        text = "Not Found"

    monkeypatch.setenv("GITHUB_REPO", "me/AquaScan")
    monkeypatch.setenv("GITHUB_DISPATCH_TOKEN", "t")
    monkeypatch.setattr(retrain.requests, "post", lambda *a, **k: Resp())
    with pytest.raises(RuntimeError, match="404"):
        retrain.dispatch_github_workflow(load_settings(), "x")
