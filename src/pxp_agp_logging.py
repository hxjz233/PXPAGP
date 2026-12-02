from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
import time
import uuid
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


ROOT_DIR = Path(__file__).resolve().parent.parent
LOG_ROOT = ROOT_DIR / "log" / "runs"

_ACTIVE_RUN: "RunLogger | None" = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _git_version() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT_DIR,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}


def _environment() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for package in ("quspin", "numpy", "scipy", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "interpreter": sys.executable,
        "python": sys.version.split()[0],
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV") or Path(sys.prefix).name,
        "packages": versions,
    }


class RunLogger:
    def __init__(self, args: Namespace, log_root: Path | None = None) -> None:
        now = datetime.now(timezone.utc)
        self.run_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.run_dir = (log_root or LOG_ROOT) / self.run_id
        self.summary_path = self.run_dir / "summary.json"
        self.events_path = self.run_dir / "events.jsonl"
        self._started = time.perf_counter()
        self._summary: dict[str, Any] = {
            "schema_version": 1,
            "run_id": self.run_id,
            "status": "running",
            "started_at": _utc_now(),
            "finished_at": None,
            "elapsed_seconds": None,
            "command": [sys.executable, *(str(item) for item in sys.argv)],
            "parameters": _json_safe(vars(args)),
            "model": None,
            "observable": None,
            "operator": None,
            "system_sizes": [],
            "basis_dimensions": {},
            "sector": None,
            "boundary": getattr(args, "boundary", None),
            "backend": getattr(args, "backend", None),
            "code_version": _git_version(),
            "environment": _environment(),
            "cache_paths": [],
            "output_paths": [],
            "warnings": [],
            "error": None,
        }
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self._write_summary()
        self.event("run_started", mode=getattr(args, "mode", None))

    def _write_summary(self) -> None:
        temporary_path = self.summary_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(self._summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary_path.replace(self.summary_path)

    def update_parameters(self, args: Namespace) -> None:
        self._summary["parameters"] = _json_safe(vars(args))
        self._write_summary()

    def set_context(
        self,
        *,
        model: str,
        observable: str,
        operator: str,
        system_sizes: list[int],
        sector: int | None,
        boundary: str,
        backend: str,
    ) -> None:
        self._summary.update(
            {
                "model": model,
                "observable": observable,
                "operator": operator,
                "system_sizes": [int(value) for value in system_sizes],
                "sector": sector,
                "boundary": boundary,
                "backend": backend,
            }
        )
        self._write_summary()
        self.event("run_configured")

    def event(self, event_name: str, *, level: str = "info", message: str | None = None, **data: Any) -> None:
        event = {
            "timestamp": _utc_now(),
            "elapsed_seconds": round(time.perf_counter() - self._started, 6),
            "event": event_name,
            "level": level,
        }
        if message is not None:
            event["message"] = message
        event.update(_json_safe(data))
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")

        system_size = data.get("system_size")
        basis_dim = data.get("basis_dim")
        if system_size is not None and basis_dim is not None:
            size_key = str(int(system_size))
            dimension = int(basis_dim)
            if self._summary["basis_dimensions"].get(size_key) != dimension:
                self._summary["basis_dimensions"][size_key] = dimension
                self._write_summary()

    def artifact(self, kind: str, path: Path, action: str) -> None:
        resolved = str(Path(path).resolve())
        summary_key = "cache_paths" if kind == "cache" else "output_paths"
        if resolved not in self._summary[summary_key]:
            self._summary[summary_key].append(resolved)
            self._write_summary()
        self.event(f"{kind}_{action}", path=resolved)

    def warning(self, message: str) -> None:
        if message not in self._summary["warnings"]:
            self._summary["warnings"].append(message)
            self._write_summary()
        self.event("warning", level="warning", message=message)

    def finish(self, error: BaseException | None = None) -> None:
        elapsed = time.perf_counter() - self._started
        if error is None:
            if self._summary["cache_paths"] and not self._summary["basis_dimensions"]:
                self.warning("Basis dimensions are unavailable because the loaded cache format does not store D.")
            self.event("run_completed", duration_seconds=round(elapsed, 6))
            self._summary["status"] = "completed"
        else:
            self.event(
                "run_failed",
                level="error",
                message=str(error),
                error_type=type(error).__name__,
            )
            self._summary["status"] = "failed"
            self._summary["error"] = {"type": type(error).__name__, "message": str(error)}
        self._summary["finished_at"] = _utc_now()
        self._summary["elapsed_seconds"] = round(elapsed, 6)
        self._write_summary()


def set_active_run(run: RunLogger | None) -> None:
    global _ACTIVE_RUN
    _ACTIVE_RUN = run


def record_event(event_name: str, *, level: str = "info", message: str | None = None, **data: Any) -> None:
    if _ACTIVE_RUN is not None:
        _ACTIVE_RUN.event(event_name, level=level, message=message, **data)


def record_artifact(kind: str, path: Path, action: str) -> None:
    if _ACTIVE_RUN is not None:
        _ACTIVE_RUN.artifact(kind, path, action)


def record_warning(message: str) -> None:
    if _ACTIVE_RUN is not None:
        _ACTIVE_RUN.warning(message)
