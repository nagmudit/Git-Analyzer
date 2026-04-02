"""
Work aggregator — combines related commits into meaningful work items.

Uses LLM to intelligently merge multiple commits that belong to the
same logical unit of work, producing concise summaries that reflect
engineering impact.
"""

from __future__ import annotations

from git_activity_agent.analysis.llm_client import LLMClient
from git_activity_agent.logger import get_logger
from git_activity_agent.models import (
    ChangeCategory,
    CommitAnalysis,
    CommitInfo,
    ProjectSummary,
    RepoContext,
    WorkItem,
)

logger = get_logger("analysis.aggregator")

_SYSTEM_PROMPT = """\
You are an engineering manager's assistant summarizing developer work.

Given a list of commit analyses from a single repository, combine related
commits into meaningful work items. Group commits that belong to the same
feature, bug fix, or logical change.

Return a JSON object with:
- "work_items": A list of work items, each with:
  - "title": A short, professional title (5-10 words)
  - "description": A 1-2 sentence description of the work done, written for a non-technical manager
  - "category": One of: feature, bug_fix, refactor, optimization, documentation, testing, configuration, dependency, style, chore
  - "commit_shas": List of commit SHAs that belong to this work item
  - "impact_areas": List of affected areas

Guidelines:
- Combine closely related commits into single work items
- Use professional, clear language
- Describe WHAT was achieved, not HOW
- Highlight business/user impact where possible
- Exclude trivial changes unless they are the only changes
- Return ONLY valid JSON"""


class WorkAggregator:
    """Combines analyzed commits into cohesive work items."""

    def __init__(self, llm: LLMClient):
        self._llm = llm

    async def aggregate(
        self,
        commits: list[CommitInfo],
        analyses: list[CommitAnalysis],
        repo_context: RepoContext,
    ) -> ProjectSummary:
        """Aggregate commits into a project summary with work items."""
        repo_name = commits[0].repo_name if commits else "unknown"
        repo_full_name = commits[0].repo_full_name if commits else "unknown"

        # Filter out trivial commits
        meaningful_analyses = [a for a in analyses if not a.is_trivial]
        trivial_count = len(analyses) - len(meaningful_analyses)

        if trivial_count > 0:
            logger.info(
                "Filtered %d trivial commits from %s", trivial_count, repo_name
            )

        # If only trivial commits, produce a minimal summary
        if not meaningful_analyses:
            return ProjectSummary(
                repo_name=repo_name,
                repo_full_name=repo_full_name,
                project_description=repo_context.project_summary,
                work_items=[
                    WorkItem(
                        title="Minor maintenance updates",
                        description=f"Made {len(analyses)} minor maintenance changes.",
                        category=ChangeCategory.CHORE,
                        repo_name=repo_name,
                        repo_full_name=repo_full_name,
                        commit_shas=[a.commit_sha for a in analyses],
                    )
                ],
                total_commits=len(commits),
            )

        # For a single meaningful commit, skip LLM aggregation
        if len(meaningful_analyses) == 1:
            a = meaningful_analyses[0]
            return ProjectSummary(
                repo_name=repo_name,
                repo_full_name=repo_full_name,
                project_description=repo_context.project_summary,
                work_items=[
                    WorkItem(
                        title=a.summary[:80],
                        description=a.summary,
                        category=a.category,
                        repo_name=repo_name,
                        repo_full_name=repo_full_name,
                        commit_shas=[a.commit_sha],
                        impact_areas=a.impact_areas,
                    )
                ],
                total_commits=len(commits),
            )

        # Multiple meaningful commits — use LLM to aggregate
        work_items = await self._llm_aggregate(
            meaningful_analyses, repo_name, repo_full_name, repo_context
        )

        return ProjectSummary(
            repo_name=repo_name,
            repo_full_name=repo_full_name,
            project_description=repo_context.project_summary,
            work_items=work_items,
            total_commits=len(commits),
        )

    async def _llm_aggregate(
        self,
        analyses: list[CommitAnalysis],
        repo_name: str,
        repo_full_name: str,
        repo_context: RepoContext,
    ) -> list[WorkItem]:
        """Use LLM to intelligently group and summarize commits."""
        user_prompt = self._build_prompt(analyses, repo_context)

        try:
            result = await self._llm.complete_json(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            items = []
            for wi in result.get("work_items", []):
                category_str = wi.get("category", "chore")
                try:
                    category = ChangeCategory(category_str)
                except ValueError:
                    category = ChangeCategory.CHORE

                items.append(
                    WorkItem(
                        title=wi.get("title", "Untitled work"),
                        description=wi.get("description", ""),
                        category=category,
                        repo_name=repo_name,
                        repo_full_name=repo_full_name,
                        commit_shas=wi.get("commit_shas", []),
                        impact_areas=wi.get("impact_areas", []),
                    )
                )
            return items if items else self._fallback_aggregate(analyses, repo_name, repo_full_name)

        except Exception as e:
            logger.error("LLM aggregation failed: %s", e)
            return self._fallback_aggregate(analyses, repo_name, repo_full_name)

    def _build_prompt(
        self, analyses: list[CommitAnalysis], repo_context: RepoContext
    ) -> str:
        parts = [
            f"Project: {repo_context.repo_full_name}",
            f"Project description: {repo_context.project_summary}",
            f"Tech stack: {', '.join(repo_context.tech_stack)}",
            "",
            f"Total commits to aggregate: {len(analyses)}",
            "",
            "Individual commit analyses:",
        ]

        for a in analyses:
            parts.append(
                f"\n- SHA: {a.commit_sha[:7]}"
                f"\n  Summary: {a.summary}"
                f"\n  Category: {a.category.value}"
                f"\n  Impact areas: {', '.join(a.impact_areas)}"
            )

        return "\n".join(parts)

    def _fallback_aggregate(
        self,
        analyses: list[CommitAnalysis],
        repo_name: str,
        repo_full_name: str,
    ) -> list[WorkItem]:
        """Fallback: return each commit as its own work item."""
        return [
            WorkItem(
                title=a.summary[:80],
                description=a.summary,
                category=a.category,
                repo_name=repo_name,
                repo_full_name=repo_full_name,
                commit_shas=[a.commit_sha],
                impact_areas=a.impact_areas,
            )
            for a in analyses
        ]
