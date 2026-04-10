"""
Day-wise commit analysis CLI.

Lets you select repositories and a time window, then generates a day-wise
analysis report of what changed based on commit diffs.

Examples:
  python -m git_activity_agent.daywise
  python -m git_activity_agent.daywise --hours 168 --repo Git-Analyzer
  python -m git_activity_agent.daywise --start-date 2026-03-01 --end-date 2026-03-31 --repo nagmudit/Git-Analyzer
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from git_activity_agent.analysis.diff_analyzer import DiffAnalyzer
from git_activity_agent.analysis.llm_client import LLMClient
from git_activity_agent.config import load_config
from git_activity_agent.github.client import GitHubClient
from git_activity_agent.logger import get_logger, setup_logging
from git_activity_agent.models import ChangeCategory, CommitAnalysis, CommitInfo, RepoInfo


logger = get_logger("daywise")


@dataclass(frozen=True)
class AnalyzedCommit:
    """Commit paired with its generated analysis."""

    commit: CommitInfo
    analysis: CommitAnalysis


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="git-activity-daywise",
        description=(
            "Generate day-wise commit analysis for selected repositories "
            "and a selected time window."
        ),
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Lookback window in hours.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date in YYYY-MM-DD (UTC).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date in YYYY-MM-DD (UTC, inclusive).",
    )
    parser.add_argument(
        "--repo",
        action="append",
        default=[],
        help=(
            "Repository to include. Can be used multiple times. "
            "Accepts full name (owner/repo) or repo name."
        ),
    )
    parser.add_argument(
        "--include-trivial",
        action="store_true",
        help="Include trivial commits (format/lint/typo/merge).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM diff analysis and use commit messages as summaries.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not prompt for input; use defaults when values are not provided.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path. Defaults to output/daywise_<from>_to_<to>.txt",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    return parser.parse_args()


def _parse_day(day_str: str, flag_name: str) -> datetime:
    try:
        return datetime.strptime(day_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {flag_name}: '{day_str}'. Expected YYYY-MM-DD."
        ) from exc


def _prompt_time_window(default_hours: int) -> tuple[datetime, datetime]:
    now = datetime.now(timezone.utc)

    print("\nSelect time window:")
    print("  1) Last N hours")
    print("  2) Date range (UTC)")
    choice = input("Choice [1/2, default 1]: ").strip()

    if choice in {"", "1"}:
        raw_hours = input(f"Lookback hours [default {default_hours}]: ").strip()
        hours = default_hours if not raw_hours else int(raw_hours)
        if hours <= 0:
            raise ValueError("Hours must be greater than 0.")
        return now - timedelta(hours=hours), now

    if choice == "2":
        start_str = input("Start date (YYYY-MM-DD): ").strip()
        end_str = input("End date (YYYY-MM-DD, inclusive): ").strip()
        start = _parse_day(start_str, "--start-date")
        end_inclusive = _parse_day(end_str, "--end-date")
        end_exclusive = end_inclusive + timedelta(days=1)
        if end_exclusive <= start:
            raise ValueError("End date must be the same as or after start date.")
        return start, end_exclusive

    raise ValueError("Invalid choice. Expected 1 or 2.")


def _resolve_time_window(
    args: argparse.Namespace,
    default_hours: int,
    interactive: bool,
) -> tuple[datetime, datetime]:
    now = datetime.now(timezone.utc)

    if args.start_date or args.end_date:
        if not (args.start_date and args.end_date):
            raise ValueError("Both --start-date and --end-date are required together.")
        since = _parse_day(args.start_date, "--start-date")
        until = _parse_day(args.end_date, "--end-date") + timedelta(days=1)
        if until <= since:
            raise ValueError("--end-date must be the same as or after --start-date.")
        return since, until

    if args.hours is not None:
        if args.hours <= 0:
            raise ValueError("--hours must be greater than 0.")
        return now - timedelta(hours=args.hours), now

    if interactive:
        return _prompt_time_window(default_hours)

    return now - timedelta(hours=default_hours), now


def _normalize_repo_inputs(raw_inputs: list[str]) -> list[str]:
    selected: list[str] = []
    for raw in raw_inputs:
        for token in raw.split(","):
            name = token.strip()
            if name:
                selected.append(name)
    return selected


def _parse_index_selection(selection: str, max_index: int) -> list[int]:
    selection = selection.strip().lower()
    if selection in {"", "all"}:
        return list(range(1, max_index + 1))

    selected: list[int] = []
    seen: set[int] = set()

    for part in selection.split(","):
        token = part.strip()
        if not token:
            continue

        if "-" in token:
            start_str, end_str = token.split("-", maxsplit=1)
            start = int(start_str)
            end = int(end_str)
            if start > end:
                start, end = end, start
            if start < 1 or end > max_index:
                raise ValueError("Repository index out of range.")
            for idx in range(start, end + 1):
                if idx not in seen:
                    selected.append(idx)
                    seen.add(idx)
        else:
            idx = int(token)
            if idx < 1 or idx > max_index:
                raise ValueError("Repository index out of range.")
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)

    return selected


def _prompt_repo_selection(repos: list[RepoInfo]) -> list[RepoInfo]:
    print("\nAvailable repositories:")
    for i, repo in enumerate(repos, start=1):
        print(f"  {i:>3}) {repo.full_name}")

    raw = input(
        "Select repos (e.g. 1,2,5-8) or 'all' [all]: "
    )
    indexes = _parse_index_selection(raw, len(repos))
    return [repos[i - 1] for i in indexes]


def _resolve_repositories(
    repo_args: list[str],
    all_repos: list[RepoInfo],
    org: str,
    interactive: bool,
) -> list[RepoInfo]:
    if not repo_args:
        if not all_repos:
            raise ValueError(
                "No repositories available to select. "
                "Provide --repo owner/repo explicitly."
            )
        if interactive:
            return _prompt_repo_selection(all_repos)
        return all_repos

    normalized = _normalize_repo_inputs(repo_args)

    by_full_name = {repo.full_name.lower(): repo for repo in all_repos}
    by_name = {repo.name.lower(): repo for repo in all_repos}

    selected: list[RepoInfo] = []
    missing: list[str] = []
    seen: set[str] = set()

    for repo_input in normalized:
        candidate = repo_input.strip()
        resolved: RepoInfo | None = None
        if "/" in candidate:
            resolved = by_full_name.get(candidate.lower())
            if not resolved:
                owner, name = candidate.split("/", maxsplit=1)
                resolved = RepoInfo(
                    name=name,
                    full_name=f"{owner}/{name}",
                )
        else:
            resolved = by_name.get(candidate.lower())
            if not resolved:
                resolved = by_full_name.get(f"{org}/{candidate}".lower())

        if not resolved:
            missing.append(repo_input)
            continue

        if resolved.full_name not in seen:
            selected.append(resolved)
            seen.add(resolved.full_name)

    if missing:
        raise ValueError(f"Unknown repository selection: {', '.join(missing)}")

    if not selected:
        raise ValueError("No repositories selected.")

    return selected


def _resolve_output_path(
    output_arg: str | None,
    output_dir: Path,
    since: datetime,
    until: datetime,
) -> Path:
    if output_arg:
        return Path(output_arg)

    end_inclusive = until - timedelta(seconds=1)
    filename = (
        f"daywise_{since.strftime('%Y-%m-%d')}_to_"
        f"{end_inclusive.strftime('%Y-%m-%d')}.txt"
    )
    return output_dir / filename


def _fallback_analysis(commit: CommitInfo) -> CommitAnalysis:
    title = commit.message.split("\n", maxsplit=1)[0].strip() or "Commit update"
    return CommitAnalysis(
        commit_sha=commit.sha,
        summary=title,
        category=ChangeCategory.CHORE,
        is_trivial=False,
        technical_details="",
    )


async def _fetch_commits_for_repos(
    github: GitHubClient,
    repos: list[RepoInfo],
    since: datetime,
    until: datetime,
) -> dict[str, list[CommitInfo]]:
    semaphore = asyncio.Semaphore(5)
    results: dict[str, list[CommitInfo]] = {}

    async def fetch_one(repo: RepoInfo) -> None:
        async with semaphore:
            try:
                commits = await github.get_commits(repo.full_name, since, until)
                results[repo.full_name] = commits
            except Exception as exc:
                logger.warning("Failed to fetch commits for %s: %s", repo.full_name, exc)
                results[repo.full_name] = []

    await asyncio.gather(*[fetch_one(repo) for repo in repos])
    return results


async def _fetch_detailed_commits(
    github: GitHubClient,
    repo_commits: dict[str, list[CommitInfo]],
) -> list[CommitInfo]:
    semaphore = asyncio.Semaphore(3)
    detailed: list[CommitInfo] = []

    async def fetch_detail(repo_full_name: str, commit: CommitInfo) -> None:
        async with semaphore:
            try:
                full = await github.get_commit_detail(repo_full_name, commit.sha)
                detailed.append(full)
            except Exception as exc:
                logger.warning(
                    "Falling back to basic commit data for %s/%s: %s",
                    repo_full_name,
                    commit.short_sha,
                    exc,
                )
                detailed.append(commit)

    tasks = [
        fetch_detail(repo_full_name, commit)
        for repo_full_name, commits in repo_commits.items()
        for commit in commits
    ]

    if tasks:
        await asyncio.gather(*tasks)

    detailed.sort(key=lambda c: c.authored_date)
    return detailed


async def _analyze_commits(
    commits: list[CommitInfo],
    use_llm: bool,
    llm_client: LLMClient,
) -> list[AnalyzedCommit]:
    if not commits:
        return []

    if not use_llm:
        return [AnalyzedCommit(commit=c, analysis=_fallback_analysis(c)) for c in commits]

    analyzer = DiffAnalyzer(llm_client)
    analyzed: list[AnalyzedCommit] = []
    for commit in commits:
        analysis = await analyzer.analyze_commit(commit)
        analyzed.append(AnalyzedCommit(commit=commit, analysis=analysis))
    return analyzed


def _format_day_header(day_key: str) -> str:
    day_dt = datetime.strptime(day_key, "%Y-%m-%d")
    return f"{day_key} ({day_dt.strftime('%A')})"


def _build_daywise_report(
    *,
    since: datetime,
    until: datetime,
    repos: list[RepoInfo],
    analyzed_commits: list[AnalyzedCommit],
    include_trivial: bool,
    author: str,
    developer_name: str,
) -> str:
    filtered = (
        analyzed_commits
        if include_trivial
        else [item for item in analyzed_commits if not item.analysis.is_trivial]
    )

    grouped: dict[str, dict[str, list[AnalyzedCommit]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for item in filtered:
        day_key = item.commit.authored_date.astimezone(timezone.utc).strftime("%Y-%m-%d")
        grouped[day_key][item.commit.repo_full_name].append(item)

    total_commits = len(filtered)
    raw_total = len(analyzed_commits)
    days_with_activity = len(grouped)

    lines = [
        "Day-wise Commit Analysis",
        "=" * 80,
        f"Developer: {developer_name}",
        f"GitHub author: {author}",
        f"Window (UTC): {since.isoformat()} to {until.isoformat()}",
        f"Repositories selected: {len(repos)}",
        f"Total commits: {total_commits}",
        f"Days with activity: {days_with_activity}",
    ]

    if not include_trivial:
        lines.append(f"Trivial commits excluded: {max(raw_total - total_commits, 0)}")

    lines.extend([
        f"Generated at (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
    ])

    if not filtered:
        lines.append("No matching commits found for the selected filters.")
        return "\n".join(lines)

    for day_key in sorted(grouped.keys()):
        per_repo = grouped[day_key]
        day_commit_count = sum(len(items) for items in per_repo.values())
        cat_counter: Counter[str] = Counter(
            item.analysis.category.value
            for repo_items in per_repo.values()
            for item in repo_items
        )

        lines.append("-" * 80)
        lines.append(f"Date: {_format_day_header(day_key)}")
        lines.append(
            f"Commits: {day_commit_count} | Repositories: {len(per_repo)} | "
            f"Categories: {', '.join(f'{k}={v}' for k, v in sorted(cat_counter.items()))}"
        )
        lines.append("")

        for repo_full_name in sorted(per_repo.keys()):
            repo_items = sorted(
                per_repo[repo_full_name],
                key=lambda item: item.commit.authored_date,
            )
            lines.append(f"Repository: {repo_full_name} ({len(repo_items)} commit(s))")

            for item in repo_items:
                commit = item.commit
                analysis = item.analysis
                commit_time = commit.authored_date.astimezone(timezone.utc).strftime("%H:%M")
                lines.append(
                    f"  - {commit_time} {commit.short_sha} [{analysis.category.value}] {analysis.summary}"
                )

                commit_subject = commit.message.split("\n", maxsplit=1)[0].strip()
                if commit_subject and commit_subject != analysis.summary:
                    lines.append(f"    Commit message: {commit_subject}")

                lines.append(
                    f"    Diff stats: +{commit.total_additions} -{commit.total_deletions} "
                    f"across {len(commit.files)} file(s)"
                )

                if analysis.impact_areas:
                    lines.append(
                        f"    Impact areas: {', '.join(analysis.impact_areas)}"
                    )

                if analysis.technical_details:
                    lines.append(f"    Technical note: {analysis.technical_details}")

            lines.append("")

    return "\n".join(lines).strip() + "\n"


async def _async_main() -> None:
    args = _parse_args()

    try:
        config = load_config()
    except EnvironmentError as exc:
        print(f"\nConfiguration error: {exc}")
        print("Please set required environment variables or configure .env.\n")
        sys.exit(1)

    setup_logging(level=args.log_level or config.agent.log_level)

    interactive = (not args.non_interactive) and sys.stdin.isatty()

    try:
        since, until = _resolve_time_window(args, config.agent.lookback_hours, interactive)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    async with GitHubClient(config.github) as github:
        repos: list[RepoInfo] = []
        logger.info("Fetching repositories from org: %s", config.github.org)
        try:
            repos = await github.get_org_repos()
        except Exception as exc:
            if args.repo:
                logger.warning(
                    "Could not fetch org repositories (%s). "
                    "Continuing with explicit --repo values.",
                    exc,
                )
            else:
                print(
                    "Error: failed to fetch repositories from organization. "
                    "Provide --repo owner/repo or check GITHUB_ORG/token access."
                )
                sys.exit(1)

        try:
            selected_repos = _resolve_repositories(
                args.repo,
                repos,
                config.github.org,
                interactive,
            )
        except ValueError as exc:
            print(f"Error: {exc}")
            sys.exit(1)

        logger.info(
            "Collecting commits for %d repos from %s to %s",
            len(selected_repos),
            since.isoformat(),
            until.isoformat(),
        )
        repo_commits = await _fetch_commits_for_repos(github, selected_repos, since, until)
        detailed_commits = await _fetch_detailed_commits(github, repo_commits)

    logger.info("Fetched %d commits. Starting analysis...", len(detailed_commits))
    llm_client = LLMClient(config.llm)
    analyzed_commits = await _analyze_commits(
        detailed_commits,
        use_llm=not args.no_llm,
        llm_client=llm_client,
    )

    report = _build_daywise_report(
        since=since,
        until=until,
        repos=selected_repos,
        analyzed_commits=analyzed_commits,
        include_trivial=args.include_trivial,
        author=config.github.author,
        developer_name=config.agent.developer_name,
    )

    output_path = _resolve_output_path(args.output, config.agent.output_dir, since, until)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print("\n" + "=" * 80)
    print("DAY-WISE COMMIT ANALYSIS")
    print("=" * 80)
    print(report)
    print(f"Saved to: {output_path.resolve()}")
    print("=" * 80 + "\n")


def main() -> None:
    """Synchronous CLI entry point."""
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
