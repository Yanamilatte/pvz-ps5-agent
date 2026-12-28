"""Persistent trophy progress (atomic JSON file).

The default location is ``$PVZ_PROGRESS_PATH`` or ``~/.pvz_agent/progress.json``.
Writes go to a temporary file in the same directory and are swapped in with
``os.replace`` so a crash can never leave a half-written progress file.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .trophies import (
    TIER_ORDER,
    TROPHIES,
    next_available,
    resolve_trophy_id,
)

PROGRESS_VERSION = 1


class ProgressError(ValueError):
    """Raised when a progress file cannot be parsed or contains bad data."""


def default_progress_path() -> Path:
    """Return the progress path, honouring ``PVZ_PROGRESS_PATH``."""
    override = os.environ.get("PVZ_PROGRESS_PATH")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".pvz_agent" / "progress.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Progress:
    """In-memory progress model keyed by canonical trophy id."""

    completed: dict[str, dict] = field(default_factory=dict)
    version: int = PROGRESS_VERSION

    @property
    def completed_ids(self) -> list[str]:
        return list(self.completed)

    def is_completed(self, trophy: str) -> bool:
        return resolve_trophy_id(trophy) in self.completed

    def mark(self, trophy: str, notes: str = "", at: str | None = None) -> str:
        trophy_id = resolve_trophy_id(trophy)
        existing = self.completed.get(trophy_id)
        self.completed[trophy_id] = {
            "completed_at": existing.get("completed_at") if existing else (at or _utc_now()),
            "notes": notes if notes is not None else (existing.get("notes", "") if existing else ""),
        }
        return trophy_id

    def unmark(self, trophy: str) -> bool:
        trophy_id = resolve_trophy_id(trophy)
        return self.completed.pop(trophy_id, None) is not None

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "updated_at": _utc_now(),
            "completed": {
                tid: dict(self.completed[tid])
                for tid in self.completed
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "Progress":
        if not isinstance(data, Mapping):
            raise ProgressError("progress root must be a JSON object")
        version = data.get("version", PROGRESS_VERSION)
        if version != PROGRESS_VERSION:
            raise ProgressError(f"unsupported progress version: {version!r}")
        raw_completed = data.get("completed", {})
        if isinstance(raw_completed, list):
            raw_completed = {str(item): {"completed_at": "", "notes": ""} for item in raw_completed}
        if not isinstance(raw_completed, Mapping):
            raise ProgressError("'completed' must be a JSON object")
        completed: dict[str, dict] = {}
        for key, value in raw_completed.items():
            try:
                trophy_id = resolve_trophy_id(key)
            except KeyError as exc:
                raise ProgressError(f"unknown trophy in progress file: {key!r}") from exc
            if isinstance(value, str):
                entry = {"completed_at": value, "notes": ""}
            elif isinstance(value, Mapping):
                entry = {
                    "completed_at": str(value.get("completed_at", "")),
                    "notes": str(value.get("notes", "")),
                }
            elif value is True:
                entry = {"completed_at": "", "notes": ""}
            else:
                raise ProgressError(f"invalid progress entry for {trophy_id!r}")
            completed[trophy_id] = entry
        return cls(completed=completed, version=version)


class ProgressStore:
    """Load/save :class:`Progress` from a JSON file with atomic replacement."""

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path).expanduser() if path is not None else default_progress_path()

    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> Progress:
        if not self.path.exists():
            return Progress()
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            raise ProgressError(f"cannot read progress file {self.path}: {exc}") from exc
        return Progress.from_dict(data)

    def save(self, progress: Progress) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(progress.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_name = handle.name
                handle.write(payload)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
            tmp_name = None
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except FileNotFoundError:
                    pass

    def mark_completed(self, trophy: str, notes: str = "", at: str | None = None) -> Progress:
        progress = self.load()
        progress.mark(trophy, notes=notes, at=at)
        self.save(progress)
        return progress

    def mark_incomplete(self, trophy: str) -> Progress:
        progress = self.load()
        progress.unmark(trophy)
        self.save(progress)
        return progress

    def reset(self) -> Progress:
        progress = Progress()
        self.save(progress)
        return progress

    def status(self) -> dict:
        """Return a JSON-serialisable summary including per-tier and next tasks."""
        progress = self.load()
        completed = set(progress.completed)
        tiers: dict[str, dict] = {}
        for tier in TIER_ORDER:
            tier_ids = [tid for tid, t in TROPHIES.items() if t.tier == tier]
            done = sum(1 for tid in tier_ids if tid in completed)
            tiers[tier] = {"completed": done, "total": len(tier_ids)}
        total = len(TROPHIES)
        done_total = len(completed)
        available = next_available(completed)
        return {
            "path": str(self.path),
            "total": total,
            "completed_count": done_total,
            "remaining": total - done_total,
            "percent": round(done_total * 100.0 / total, 1),
            "platinum_unlocked": "the_complete_zombie" in completed,
            "tiers": tiers,
            "completed": sorted(completed),
            "next": [t.to_dict() for t in available],
        }


def normalize_completed(items: Iterable[str]) -> set[str]:
    return {resolve_trophy_id(item) for item in items}


def load_progress(path: str | os.PathLike[str] | None = None) -> Progress:
    """Convenience wrapper around ``ProgressStore(path).load()``."""
    return ProgressStore(path).load()


def save_progress(
    progress: Progress, path: str | os.PathLike[str] | None = None
) -> None:
    """Convenience wrapper around ``ProgressStore(path).save(progress)``."""
    ProgressStore(path).save(progress)


def mark_completed(
    trophy: str,
    notes: str = "",
    path: str | os.PathLike[str] | None = None,
) -> Progress:
    """Convenience wrapper that marks a trophy and persists immediately."""
    return ProgressStore(path).mark_completed(trophy, notes=notes)


__all__ = [
    "PROGRESS_VERSION",
    "Progress",
    "ProgressError",
    "ProgressStore",
    "default_progress_path",
    "load_progress",
    "mark_completed",
    "normalize_completed",
    "save_progress",
]
