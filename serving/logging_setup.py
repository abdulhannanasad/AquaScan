"""Structured (JSON-lines) logging to stdout and, optionally, a rotating file."""

from __future__ import annotations

import json
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """One JSON object per line; structured fields travel in ``record.fields``."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(log_dir: str = "", level: str = "INFO") -> None:
    """Configure the root logger once. Safe to call repeatedly."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    formatter = JsonFormatter()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_dir:
        try:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            handlers.append(RotatingFileHandler(Path(log_dir) / "aquascan.jsonl", maxBytes=5_000_000, backupCount=3))
        except OSError as exc:  # logging must never stop the service from starting
            print(f"[logging] file logging disabled: {exc}", file=sys.stderr)

    root = logging.getLogger()
    root.handlers = []
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(level)
    _CONFIGURED = True


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    """Emit one structured event: ``{"msg": event, **fields}``."""
    logger.log(level, event, extra={"fields": fields})
