"""
Main agent orchestrator.

Coordinates the full pipeline:
  1. Discover repositories in the organization
  2. Fetch commits within the time window
  3. Enrich commits with file/diff data
  4. Build or retrieve repository context
  5. Analyze each commit with the diff analyzer
  6. Aggregate related commits into work items
  7. Generate the daily report and email

Handles partial failures gracefully — a single repo error
won't take down the entire run.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from git_activity_agent.analysis.aggregator import WorkAggregator
from git_activity_agent.analysis.diff_analyzer import DiffAnalyzer
from git_activity_agent.analysis.llm_client import LLMClient
from git_activity_agent.analysis.repo_context import RepoContextBuilder
from git_activity_agent.config import AppConfig
from git_activity_agent.email.generator import EmailGenerator
from git_activity_agent.github.client import GitHubClient
from git_activity_agent.logger import get_logger
from git_activity_agent.memory.store import MemoryStore
from git_activity_agent.models import (
    CommitAnalysis,
    CommitInfo,
    DailyReport,
    ProjectSummary,
    RepoInfo,
)

logger = get_logger("agent")


class ActivityAgent:
    """Top-level orchestrator for the Git activity analysis pipeline."""

    def __init__(self, config: AppConfig):
        self._config = config
        self._memory = MemoryStore(config.memory)
        self._llm = LLMClient(config.llm)
        self._diff_analyzer = DiffAnalyzer(self._llm)
        self._aggregator = WorkAggregator(self._llm)
        self._email_generator = EmailGenerator(self._llm)

    async def run(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> tuple[DailyReport, str, str]:
        """
        Execute the full analysis pipeline.

        Returns: (DailyReport, email_subject, email_body)
        """
        now = datetime.now(timezone.utc)
        if since is None:
            since = now - timedelta(hours=self._config.agent.lookback_hours)
        if until is None:
            until = now

        date_str = since.strftime("%Y-%m-%d")
        logger.info(
            "Starting activity analysis for %s (window: %s to %s)",
            self._config.github.author,
            since.isoformat(),
            until.isoformat(),
        )

        async with GitHubClient(self._config.github) as github:
            ctx_builder = RepoContextBuilder(
                self._llm, github, self._memory
            )

            # Step 1: Discover repos
            repos = await github.get_org_repos()
            logger.info("Scanning %d repositories for commits...", len(repos))

            # Step 2: Fetch commits per repo (concurrent with controlled parallelism)
            repo_commits = await self._fetch_all_commits(github, repos, since, until)

            # Filter to repos with commits
            active_repos = {
                repo_full_name: commits
                for repo_full_name, commits in repo_commits.items()
                if commits
            }

            if not active_repos:
                logger.info("No commits found in the time window.")
                report = DailyReport(
                    date=date_str,
                    developer_name=self._config.agent.developer_name,
                )
                return report, "Daily Update — No Activity", "No commits found for this period."

            logger.info(
                "Found commits in %d repositories: %s",
                len(active_repos),
                ", ".join(active_repos.keys()),
            )

            # Step 3-6: Process each repository
            repo_info_map = {r.full_name: r for r in repos}
            project_summaries: list[ProjectSummary] = []

            for repo_full_name, commits in active_repos.items():
                try:
                    summary = await self._process_repository(
                        github=github,
                        ctx_builder=ctx_builder,
                        repo=repo_info_map[repo_full_name],
                        commits=commits,
                    )
                    project_summaries.append(summary)
                except Exception as e:
                    logger.error(
                        "Failed to process repository %s: %s",
                        repo_full_name,
                        e,
                        exc_info=True,
                    )

        # Step 7: Build report
        total_commits = sum(ps.total_commits for ps in project_summaries)
        report = DailyReport(
            date=date_str,
            developer_name=self._config.agent.developer_name,
            project_summaries=project_summaries,
            total_commits=total_commits,
            total_repos=len(project_summaries),
        )

        # Step 8: Generate email
        subject = self._email_generator.generate_subject(report)
        body = await self._email_generator.generate_polished(
            report, self._config.agent.manager_name
        )

        # Step 9: Persist run history
        self._memory.save_run_history(date_str, report.model_dump())

        logger.info(
            "Analysis complete: %d commits across %d projects",
            total_commits,
            len(project_summaries),
        )

        return report, subject, body

    async def _fetch_all_commits(
        self,
        github: GitHubClient,
        repos: list[RepoInfo],
        since: datetime,
        until: datetime,
    ) -> dict[str, list[CommitInfo]]:
        """Fetch commits for all repos with controlled concurrency."""
        semaphore = asyncio.Semaphore(5)
        results: dict[str, list[CommitInfo]] = {}

        async def fetch_one(repo: RepoInfo) -> None:
            async with semaphore:
                try:
                    commits = await github.get_commits(
                        repo.full_name, since, until
                    )
                    results[repo.full_name] = commits
                except Exception as e:
                    logger.warning(
                        "Failed to fetch commits for %s: %s", repo.full_name, e
                    )
                    results[repo.full_name] = []

        await asyncio.gather(*[fetch_one(r) for r in repos])
        return results

    async def _process_repository(
        self,
        github: GitHubClient,
        ctx_builder: RepoContextBuilder,
        repo: RepoInfo,
        commits: list[CommitInfo],
    ) -> ProjectSummary:
        """Full processing pipeline for a single repository."""
        logger.info(
            "Processing %s (%d commits)...", repo.full_name, len(commits)
        )

        # Build/retrieve repository context
        repo_context = await ctx_builder.get_context(repo)

        # Fetch detailed commit data (files + patches)
        detailed_commits = await self._fetch_commit_details(
            github, repo.full_name, commits
        )

        # Analyze each commit
        analyses = await self._analyze_commits(detailed_commits)

        # Aggregate into work items
        summary = await self._aggregator.aggregate(
            detailed_commits, analyses, repo_context
        )

        return summary

    async def _fetch_commit_details(
        self,
        github: GitHubClient,
        repo_full_name: str,
        commits: list[CommitInfo],
    ) -> list[CommitInfo]:
        """Fetch full details for each commit with concurrency control."""
        semaphore = asyncio.Semaphore(3)
        detailed: list[CommitInfo] = []

        async def fetch_detail(commit: CommitInfo) -> CommitInfo:
            async with semaphore:
                try:
                    return await github.get_commit_detail(
                        repo_full_name, commit.sha
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to fetch detail for %s: %s",
                        commit.short_sha,
                        e,
                    )
                    return commit  # use the basic commit info as fallback

        results = await asyncio.gather(*[fetch_detail(c) for c in commits])
        return list(results)

    async def _analyze_commits(
        self, commits: list[CommitInfo]
    ) -> list[CommitAnalysis]:
        """Analyze all commits, processing sequentially to respect rate limits."""
        analyses: list[CommitAnalysis] = []
        for commit in commits:
            analysis = await self._diff_analyzer.analyze_commit(commit)
            analyses.append(analysis)
        return analyses
