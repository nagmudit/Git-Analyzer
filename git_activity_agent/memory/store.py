"""
Persistent memory store for repository context.

Stores and retrieves RepoContext objects as JSON files on disk.
Provides atomic writes and version tracking so context can be
updated as projects evolve.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from git_activity_agent.config import MemoryConfig
from git_activity_agent.logger import get_logger
from git_activity_agent.models import RepoContext

logger = get_logger("memory.store")


class MemoryStore:
    """File-based persistent memory for repository context."""

    def __init__(self, config: MemoryConfig):
        self._config = config
        self._repo_dir = config.repo_context_dir
        self._history_dir = config.run_history_dir
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        self._repo_dir.mkdir(parents=True, exist_ok=True)
        self._history_dir.mkdir(parents=True, exist_ok=True)

    def _repo_path(self, repo_full_name: str) -> Path:
        safe_name = repo_full_name.replace("/", "__")
        return self._repo_dir / f"{safe_name}.json"

    # ----- Repository context -----

    def has_context(self, repo_full_name: str) -> bool:
        return self._repo_path(repo_full_name).exists()

    def load_context(self, repo_full_name: str) -> RepoContext | None:
        path = self._repo_path(repo_full_name)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ctx = RepoContext.model_validate(data)
            logger.debug("Loaded context for %s (v%d)", repo_full_name, ctx.version)
            return ctx
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("Failed to load context for %s: %s", repo_full_name, e)
            return None

    def save_context(self, context: RepoContext) -> None:
        path = self._repo_path(context.repo_full_name)
        # Atomic write: write to temp then rename
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(
            context.model_dump_json(indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(path)
        logger.info(
            "Saved context for %s (v%d)", context.repo_full_name, context.version
        )

    def list_contexts(self) -> list[RepoContext]:
        contexts = []
        for path in self._repo_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                contexts.append(RepoContext.model_validate(data))
            except Exception:
                continue
        return contexts

    # ----- Run history -----

    def save_run_history(self, date: str, report_data: dict) -> None:
        path = self._history_dir / f"run_{date}.json"
        path.write_text(
            json.dumps(report_data, indent=2, default=str),
            encoding="utf-8",
        )
        logger.debug("Saved run history for %s", date)

    def get_last_run_date(self) -> str | None:
        runs = sorted(self._history_dir.glob("run_*.json"), reverse=True)
        if runs:
            return runs[0].stem.replace("run_", "")
        return None
