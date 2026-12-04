"""Retraining hook: dispatch the GitHub Actions ``retrain.yml`` workflow.

The workflow re-runs the DVC training stages, logs to DagsHub MLflow and
registers new versions in the Model Registry. This module only *requests*
that run; it never trains inside the API container.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import requests

from serving import metrics as m
from serving.logging_setup import log_event
from serving.settings import Settings

log = logging.getLogger("aquascan.retrain")


class RetrainNotConfigured(RuntimeError):
    """GITHUB_REPO / GITHUB_DISPATCH_TOKEN are not set."""


def dispatch_github_workflow(settings: Settings, reason: str) -> dict:
    if not (settings.github_repo and settings.github_token):
        raise RetrainNotConfigured("set GITHUB_REPO and GITHUB_DISPATCH_TOKEN to enable the retraining hook")
    url = f"https://api.github.com/repos/{settings.github_repo}/actions/workflows/{settings.github_workflow}/dispatches"
    response = requests.post(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {settings.github_token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={"ref": settings.github_ref, "inputs": {"reason": reason[:200], "models": "both"}},
        timeout=15,
    )
    if response.status_code != 204:  # GitHub answers 204 No Content on success
        raise RuntimeError(f"GitHub returned HTTP {response.status_code}: {response.text[:200]}")
    return {"repo": settings.github_repo, "workflow": settings.github_workflow, "ref": settings.github_ref}


class RetrainPolicy:
    """Turns persistent drift into a retraining recommendation, and optionally a trigger."""

    def __init__(self, settings: Settings, trigger: Callable[[Settings, str], dict] = dispatch_github_workflow):
        self.settings = settings
        self._trigger = trigger
        self.consecutive = 0
        self.recommended = False
        self.last_trigger_ts: float | None = None
        self._lock = threading.Lock()

    def observe(self, report: dict) -> None:
        """Feed every fresh drift report; fires only after ``drift_consecutive`` drifted reports in a row."""
        with self._lock:
            self.consecutive = self.consecutive + 1 if report["drift_detected"] else 0
            self.recommended = self.consecutive >= self.settings.drift_consecutive
            m.RETRAIN_RECOMMENDED.set(1 if self.recommended else 0)
            fire = self.recommended and self.settings.auto_retrain and self._cooldown_over()
        if self.recommended:
            log_event(
                log,
                "retrain_recommended",
                logging.WARNING,
                drifted_features=report["drifted_features"],
                consecutive=self.consecutive,
                auto=self.settings.auto_retrain,
            )
        if fire:
            threading.Thread(target=self._auto_fire, args=(report["drifted_features"],), daemon=True).start()

    def _cooldown_over(self) -> bool:
        return self.last_trigger_ts is None or time.time() - self.last_trigger_ts >= self.settings.retrain_cooldown_s

    def _auto_fire(self, features: list[str]) -> None:
        try:
            self.trigger(f"auto: drift in {', '.join(features)}", source="auto")
        except Exception as exc:  # noqa: BLE001 - background thread must not crash the service
            log_event(log, "retrain_trigger_failed", logging.ERROR, error=str(exc))

    def trigger(self, reason: str, source: str = "manual") -> dict:
        """Dispatch the retraining workflow now. Raises RetrainNotConfigured or RuntimeError."""
        result = self._trigger(self.settings, reason)
        with self._lock:
            self.last_trigger_ts = time.time()
        m.RETRAIN_TRIGGERS.labels(source).inc()
        log_event(log, "retrain_triggered", logging.WARNING, source=source, reason=reason, **result)
        return result

    def state(self) -> dict:
        return {
            "consecutive_drift_reports": self.consecutive,
            "needed_for_recommendation": self.settings.drift_consecutive,
            "recommended": self.recommended,
            "auto_retrain": self.settings.auto_retrain,
            "hook_configured": bool(self.settings.github_repo and self.settings.github_token),
            "last_trigger_epoch": self.last_trigger_ts,
        }
