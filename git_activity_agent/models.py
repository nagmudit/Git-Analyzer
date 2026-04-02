"""
Domain models for the Git Activity Agent.

Uses Pydantic for validation, serialization, and clear data contracts
between system components.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# GitHub domain models
# ---------------------------------------------------------------------------

class FileChange(BaseModel):
    """A single file changed in a commit."""

    filename: str
    status: str = ""                # added, modified, removed, renamed
    additions: int = 0
    deletions: int = 0
    patch: str = ""                 # the diff patch (may be truncated)
    previous_filename: Optional[str] = None


class CommitInfo(BaseModel):
    """Enriched commit data from GitHub."""

    sha: str
    short_sha: str = ""
    message: str
    author: str
    authored_date: datetime
    repo_name: str
    repo_full_name: str
    url: str = ""
    files: list[FileChange] = Field(default_factory=list)
    total_additions: int = 0
    total_deletions: int = 0
    is_merge: bool = False

    def model_post_init(self, __context: object) -> None:
        if not self.short_sha:
            self.short_sha = self.sha[:7]


class RepoInfo(BaseModel):
    """Basic repository metadata from GitHub."""

    name: str
    full_name: str
    description: Optional[str] = None
    language: Optional[str] = None
    topics: list[str] = Field(default_factory=list)
    default_branch: str = "main"
    url: str = ""
    is_private: bool = False


# ---------------------------------------------------------------------------
# Analysis models
# ---------------------------------------------------------------------------

class ChangeCategory(str, Enum):
    """Category of code change."""

    FEATURE = "feature"
    BUG_FIX = "bug_fix"
    REFACTOR = "refactor"
    OPTIMIZATION = "optimization"
    DOCUMENTATION = "documentation"
    TESTING = "testing"
    CONFIGURATION = "configuration"
    DEPENDENCY = "dependency"
    STYLE = "style"
    CHORE = "chore"


class CommitAnalysis(BaseModel):
    """LLM-generated analysis of a single commit."""

    commit_sha: str
    summary: str                                 # human-friendly summary
    category: ChangeCategory = ChangeCategory.CHORE
    impact_areas: list[str] = Field(default_factory=list)
    is_trivial: bool = False                     # formatting, typo fixes
    technical_details: str = ""                  # concise technical note


class RepoContext(BaseModel):
    """Persistent understanding of a repository."""

    repo_full_name: str
    project_summary: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    main_features: list[str] = Field(default_factory=list)
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    version: int = 1                             # bump when context is refreshed

    def is_stale(self, days: int = 30) -> bool:
        delta = datetime.utcnow() - self.last_updated
        return delta.days > days


# ---------------------------------------------------------------------------
# Aggregation / output models
# ---------------------------------------------------------------------------

class WorkItem(BaseModel):
    """A cohesive unit of work derived from one or more commits."""

    title: str
    description: str
    category: ChangeCategory = ChangeCategory.FEATURE
    repo_name: str
    repo_full_name: str
    commit_shas: list[str] = Field(default_factory=list)
    impact_areas: list[str] = Field(default_factory=list)


class ProjectSummary(BaseModel):
    """Aggregated work for a single project/repo."""

    repo_name: str
    repo_full_name: str
    project_description: str = ""
    work_items: list[WorkItem] = Field(default_factory=list)
    total_commits: int = 0


class DailyReport(BaseModel):
    """Complete daily work report ready for email generation."""

    date: str
    developer_name: str
    project_summaries: list[ProjectSummary] = Field(default_factory=list)
    cross_project_notes: str = ""
    total_commits: int = 0
    total_repos: int = 0
