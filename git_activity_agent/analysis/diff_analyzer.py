"""
Diff analyzer — uses LLM to understand what a commit actually did.

Translates raw diffs and commit metadata into human-readable
engineering summaries with categorization.
"""

from __future__ import annotations

from git_activity_agent.analysis.llm_client import LLMClient
from git_activity_agent.logger import get_logger
from git_activity_agent.models import ChangeCategory, CommitAnalysis, CommitInfo

logger = get_logger("analysis.diff_analyzer")

_SYSTEM_PROMPT = """\
You are an expert software engineer analyzing Git commits.
Your goal is to understand the ACTUAL WORK done — not just restate the commit message.

Analyze the commit and return a JSON object with these fields:
- "summary": A concise, human-readable description of what was implemented/changed (1-2 sentences).
- "category": One of: feature, bug_fix, refactor, optimization, documentation, testing, configuration, dependency, style, chore
- "impact_areas": List of 1-3 areas affected (e.g., "authentication", "API endpoints", "database layer").
- "is_trivial": true if the commit is trivial (formatting, typo fix, linting, version bump only), false otherwise.
- "technical_details": A brief technical note about the approach (1 sentence, optional).

Focus on engineering impact. Be specific about what was built or fixed.
Return ONLY valid JSON, no markdown or explanation."""


def _build_user_prompt(commit: CommitInfo) -> str:
    parts = [
        f"Repository: {commit.repo_full_name}",
        f"Commit: {commit.short_sha}",
        f"Message: {commit.message}",
        f"Stats: +{commit.total_additions} -{commit.total_deletions}",
        "",
        "Changed files:",
    ]

    for f in commit.files:
        parts.append(f"  {f.status} {f.filename} (+{f.additions} -{f.deletions})")

    # Include patches, respecting size budget
    total_patch_size = 0
    max_total_patch = 12000  # total budget across all files

    patches_section = ["\nDiff patches:"]
    for f in commit.files:
        if not f.patch:
            continue
        if total_patch_size + len(f.patch) > max_total_patch:
            patches_section.append(f"\n--- {f.filename} ---\n[patch omitted — too large]")
            continue
        patches_section.append(f"\n--- {f.filename} ---\n{f.patch}")
        total_patch_size += len(f.patch)

    if total_patch_size > 0:
        parts.extend(patches_section)
    else:
        parts.append("\n[No diff patches available]")

    return "\n".join(parts)


class DiffAnalyzer:
    """Analyzes commit diffs using LLM to produce structured summaries."""

    def __init__(self, llm: LLMClient):
        self._llm = llm

    async def analyze_commit(self, commit: CommitInfo) -> CommitAnalysis:
        """Analyze a single commit and return structured analysis."""
        # Skip merge commits — they duplicate work
        if commit.is_merge:
            return CommitAnalysis(
                commit_sha=commit.sha,
                summary="Merge commit",
                category=ChangeCategory.CHORE,
                is_trivial=True,
            )

        # Quick heuristic for trivial commits
        if self._is_likely_trivial(commit):
            return CommitAnalysis(
                commit_sha=commit.sha,
                summary=commit.message.split("\n")[0][:100],
                category=ChangeCategory.CHORE,
                is_trivial=True,
            )

        user_prompt = _build_user_prompt(commit)

        try:
            result = await self._llm.complete_json(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            category_str = result.get("category", "chore")
            try:
                category = ChangeCategory(category_str)
            except ValueError:
                category = ChangeCategory.CHORE

            return CommitAnalysis(
                commit_sha=commit.sha,
                summary=result.get("summary", commit.message.split("\n")[0]),
                category=category,
                impact_areas=result.get("impact_areas", []),
                is_trivial=result.get("is_trivial", False),
                technical_details=result.get("technical_details", ""),
            )

        except Exception as e:
            logger.error("Failed to analyze commit %s: %s", commit.short_sha, e)
            return CommitAnalysis(
                commit_sha=commit.sha,
                summary=commit.message.split("\n")[0][:150],
                category=ChangeCategory.CHORE,
            )

    def _is_likely_trivial(self, commit: CommitInfo) -> bool:
        """Heuristic to detect trivial commits without using LLM."""
        msg = commit.message.lower()
        trivial_patterns = [
            "merge branch",
            "merge pull request",
            "bump version",
            "auto-generated",
            "update .gitignore",
            "initial commit",
        ]
        if any(p in msg for p in trivial_patterns):
            return True

        # Single-file changes with very few lines are often trivial
        if (
            len(commit.files) <= 1
            and commit.total_additions + commit.total_deletions <= 3
            and any(kw in msg for kw in ["typo", "lint", "format", "whitespace"])
        ):
            return True

        return False
