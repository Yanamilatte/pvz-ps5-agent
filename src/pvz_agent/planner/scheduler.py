"""High-level platinum scheduler combining the DAG, progress and macros."""

from __future__ import annotations

from .cards import CARD_PRESETS, generate_card_strategy
from .progress import ProgressStore
from .trophies import (
    TROPHIES,
    TROPHY_ORDER,
    Trophy,
    next_available,
    resolve_trophy_id,
)


class Scheduler:
    """Progress-aware planner over the 38-trophy DAG."""

    def __init__(self, store: ProgressStore | None = None):
        self.store = store if store is not None else ProgressStore()

    # ------------------------------------------------------------------
    def status(self) -> dict:
        return self.store.status()

    def trophy_state(self, trophy: str, completed: set[str]) -> str:
        trophy_id = resolve_trophy_id(trophy)
        if trophy_id in completed:
            return "completed"
        node = TROPHIES[trophy_id]
        return "available" if all(dep in completed for dep in node.depends_on) else "locked"

    def list_trophies(
        self,
        *,
        tier: str | None = None,
        status: str | None = None,
    ) -> list[dict]:
        if tier is not None:
            tier = tier.upper()
            if tier not in ("T0", "T1", "T2", "T3", "T4", "T5"):
                raise ValueError(f"unknown tier: {tier!r}")
        if status is not None and status not in ("completed", "available", "locked"):
            raise ValueError(f"unknown status: {status!r}")
        progress = self.store.load()
        completed = set(progress.completed)
        items: list[dict] = []
        for trophy_id in TROPHY_ORDER:
            node = TROPHIES[trophy_id]
            state = self.trophy_state(trophy_id, completed)
            if tier is not None and node.tier != tier:
                continue
            if status is not None and state != status:
                continue
            item = node.to_dict()
            item["status"] = state
            item["completed_at"] = progress.completed.get(trophy_id, {}).get("completed_at")
            items.append(item)
        return items

    def next_tasks(self, limit: int | None = None) -> list[dict]:
        progress = self.store.load()
        if limit is not None and limit <= 0:
            return []
        tasks: list[dict] = []
        for node in next_available(progress.completed):
            item = node.to_dict()
            item["status"] = "available"
            item["card_constraints"] = (
                CARD_PRESETS[node.card_preset].notes if node.card_preset else ""
            )
            tasks.append(item)
            if limit is not None and len(tasks) >= limit:
                break
        return tasks

    def mark_complete(self, trophy: str, notes: str = "") -> dict:
        progress = self.store.mark_completed(trophy, notes=notes)
        trophy_id = resolve_trophy_id(trophy)
        status = self.store.status()
        return {
            "trophy": TROPHIES[trophy_id].to_dict(),
            "completed_at": progress.completed[trophy_id]["completed_at"],
            "status": status,
        }

    def mark_incomplete(self, trophy: str) -> dict:
        progress = self.store.mark_incomplete(trophy)
        trophy_id = resolve_trophy_id(trophy)
        return {
            "trophy": TROPHIES[trophy_id].to_dict(),
            "completed": trophy_id in progress.completed,
            "status": self.store.status(),
        }

    def reset(self) -> dict:
        self.store.reset()
        return self.store.status()

    def recommend(self, trophy: str) -> dict:
        """Return the plan (profiles + card strategy) for one trophy."""
        trophy_id = resolve_trophy_id(trophy)
        node: Trophy = TROPHIES[trophy_id]
        progress = self.store.load()
        state = self.trophy_state(trophy_id, set(progress.completed))
        result = node.to_dict()
        result["status"] = state
        result["blocked_by"] = [
            dep for dep in node.depends_on if dep not in progress.completed
        ]
        if node.card_preset is not None:
            result["card_strategy"] = generate_card_strategy(
                preset=node.card_preset
            ).to_dict()
        else:
            result["card_strategy"] = None
        return result

    def plan(self) -> list[dict]:
        """Full ordered plan with current completion state for each trophy."""
        progress = self.store.load()
        completed = set(progress.completed)
        return [
            {
                **TROPHIES[tid].to_dict(),
                "status": self.trophy_state(tid, completed),
            }
            for tid in TROPHY_ORDER
        ]


__all__ = ["Scheduler"]
