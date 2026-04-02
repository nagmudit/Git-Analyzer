"""
Repository context builder with persistent memory.

On first encounter, uses README, language data, and directory structure
to build an understanding of what a project does. Stores this in
persistent memory and reuses it on future runs.
"""

from __future__ import annotations

from datetime import datetime

from git_activity_agent.analysis.llm_client import LLMClient
from git_activity_agent.github.client import GitHubClient
from git_activity_agent.logger import get_logger
from git_activity_agent.memory.store import MemoryStore
from git_activity_agent.models import RepoContext, RepoInfo

logger = get_logger("analysis.repo_context")

_SYSTEM_PROMPT = """\
You are a senior software engineer analyzing a repository to understand what it does.

Given the repository metadata, README content, languages, and file structure,
produce a JSON object with:
- "project_summary": A 2-3 sentence description of what this project does and its purpose.
- "tech_stack": A list of key technologies, frameworks, and languages used.
- "main_features": A list of 3-6 main features or components of the project.

Be specific and accurate. If information is limited, make reasonable inferences
from the file structure and language data. Return ONLY valid JSON."""


class RepoContextBuilder:
    """Builds and maintains persistent repository context."""

    def __init__(
        self,
        llm: LLMClient,
        github: GitHubClient,
        memory: MemoryStore,
        staleness_days: int = 30,
    ):
        self._llm = llm
        self._github = github
        self._memory = memory
        self._staleness_days = staleness_days

    async def get_context(self, repo: RepoInfo, force_refresh: bool = False) -> RepoContext:
        """Get or build context for a repository."""
        # Check persistent memory first
        if not force_refresh:
            existing = self._memory.load_context(repo.full_name)
            if existing and not existing.is_stale(self._staleness_days):
                logger.info(
                    "Using cached context for %s (v%d)", repo.full_name, existing.version
                )
                return existing

        # Build fresh context
        logger.info("Building new context for %s ...", repo.full_name)
        context = await self._build_context(repo)

        # Persist it
        self._memory.save_context(context)
        return context

    async def _build_context(self, repo: RepoInfo) -> RepoContext:
        """Build context by gathering repo data and analyzing with LLM."""
        # Gather signals in parallel-safe way
        readme = await self._github.get_readme(repo.full_name)
        languages = await self._github.get_repo_languages(repo.full_name)
        tree = await self._github.get_repo_tree(repo.full_name, repo.default_branch)

        user_prompt = self._format_prompt(repo, readme, languages, tree)

        try:
            result = await self._llm.complete_json(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            return RepoContext(
                repo_full_name=repo.full_name,
                project_summary=result.get("project_summary", repo.description or ""),
                tech_stack=result.get("tech_stack", list(languages.keys())[:5]),
                main_features=result.get("main_features", []),
                last_updated=datetime.utcnow(),
                version=1,
            )

        except Exception as e:
            logger.error("Failed to build context for %s: %s", repo.full_name, e)
            # Graceful fallback using raw metadata
            return RepoContext(
                repo_full_name=repo.full_name,
                project_summary=repo.description or f"Repository: {repo.name}",
                tech_stack=list(languages.keys())[:5] if languages else [],
                main_features=[],
                last_updated=datetime.utcnow(),
            )

    def _format_prompt(
        self,
        repo: RepoInfo,
        readme: str | None,
        languages: dict[str, int],
        tree: list[str],
    ) -> str:
        parts = [
            f"Repository: {repo.full_name}",
            f"Description: {repo.description or 'None provided'}",
            f"Primary language: {repo.language or 'Unknown'}",
            f"Topics: {', '.join(repo.topics) if repo.topics else 'None'}",
            "",
        ]

        if languages:
            total = sum(languages.values())
            lang_pcts = {
                k: f"{(v / total * 100):.0f}%" for k, v in languages.items()
            }
            parts.append(f"Languages: {lang_pcts}")

        if tree:
            parts.append(f"\nTop-level files/dirs:\n  " + "\n  ".join(tree[:30]))

        if readme:
            # Trim README to a reasonable size for the prompt
            trimmed = readme[:5000]
            parts.append(f"\nREADME:\n{trimmed}")
        else:
            parts.append("\n[No README available]")

        return "\n".join(parts)
