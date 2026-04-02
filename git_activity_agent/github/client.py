"""
GitHub REST API client with rate-limit handling and retry logic.

Handles:
  - Organization repository discovery
  - Commit listing with author/date filtering
  - Commit detail fetching (files + patches)
  - README fetching for repository context
  - Rate-limit backoff and retry
"""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from git_activity_agent.config import GitHubConfig
from git_activity_agent.logger import get_logger
from git_activity_agent.models import CommitInfo, FileChange, RepoInfo

logger = get_logger("github.client")


class GitHubRateLimitError(Exception):
    """Raised when GitHub rate limit is hit."""

    def __init__(self, reset_at: datetime):
        self.reset_at = reset_at
        super().__init__(f"Rate limit exceeded. Resets at {reset_at.isoformat()}")


class GitHubAPIError(Exception):
    """General GitHub API error."""

    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(f"GitHub API error {status}: {message}")


class GitHubClient:
    """Async GitHub REST API client with built-in resilience."""

    def __init__(self, config: GitHubConfig):
        self._config = config
        self._headers = {
            "Authorization": f"Bearer {config.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> GitHubClient:
        self._client = httpx.AsyncClient(
            base_url=self._config.api_base,
            headers=self._headers,
            timeout=httpx.Timeout(30.0, connect=10.0),
        )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client:
            await self._client.aclose()

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("GitHubClient must be used as an async context manager.")
        return self._client

    # ----- low-level request with rate-limit handling -----

    async def _check_rate_limit(self, response: httpx.Response) -> None:
        remaining = response.headers.get("x-ratelimit-remaining")
        if remaining is not None and int(remaining) <= 5:
            reset_ts = int(response.headers.get("x-ratelimit-reset", "0"))
            reset_at = datetime.fromtimestamp(reset_ts, tz=timezone.utc)
            wait_seconds = max((reset_at - datetime.now(timezone.utc)).total_seconds(), 1)
            if int(remaining) == 0:
                logger.warning(
                    "Rate limit exhausted. Waiting %.0f seconds until %s",
                    wait_seconds,
                    reset_at.isoformat(),
                )
                await asyncio.sleep(wait_seconds + 1)
            else:
                logger.info("Rate limit low: %s remaining", remaining)

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, GitHubRateLimitError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        before_sleep=lambda rs: logger.warning("Retrying GitHub request (attempt %d)...", rs.attempt_number),
    )
    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        response = await self.client.request(method, url, **kwargs)

        if response.status_code == 403:
            remaining = response.headers.get("x-ratelimit-remaining", "1")
            if int(remaining) == 0:
                reset_ts = int(response.headers.get("x-ratelimit-reset", "0"))
                reset_at = datetime.fromtimestamp(reset_ts, tz=timezone.utc)
                raise GitHubRateLimitError(reset_at)

        if response.status_code >= 400:
            raise GitHubAPIError(response.status_code, response.text[:500])

        await self._check_rate_limit(response)
        return response

    async def _get_json(self, url: str, **params: Any) -> Any:
        response = await self._request("GET", url, params=params)
        return response.json()

    async def _get_paginated(self, url: str, **params: Any) -> list[dict]:
        """Fetch all pages of a paginated GitHub endpoint."""
        results: list[dict] = []
        params.setdefault("per_page", self._config.per_page)
        page = 1

        while True:
            params["page"] = page
            response = await self._request("GET", url, params=params)
            data = response.json()
            if not data:
                break
            results.extend(data)
            # Check for next page via Link header
            link = response.headers.get("link", "")
            if 'rel="next"' not in link:
                break
            page += 1

        return results

    # ----- public API -----

    async def get_org_repos(self) -> list[RepoInfo]:
        """Fetch all repositories for the configured organization."""
        logger.info("Fetching repositories for org: %s", self._config.org)
        raw = await self._get_paginated(
            f"/orgs/{self._config.org}/repos",
            type="all",
            sort="pushed",
            direction="desc",
        )
        repos = []
        for r in raw:
            repos.append(
                RepoInfo(
                    name=r["name"],
                    full_name=r["full_name"],
                    description=r.get("description"),
                    language=r.get("language"),
                    topics=r.get("topics", []),
                    default_branch=r.get("default_branch", "main"),
                    url=r.get("html_url", ""),
                    is_private=r.get("private", False),
                )
            )
        logger.info("Found %d repositories", len(repos))
        return repos

    async def get_commits(
        self,
        repo_full_name: str,
        since: datetime,
        until: datetime | None = None,
    ) -> list[CommitInfo]:
        """Fetch commits by the configured author within a time window."""
        params: dict[str, Any] = {
            "author": self._config.author,
            "since": since.isoformat(),
        }
        if until:
            params["until"] = until.isoformat()

        logger.debug("Fetching commits for %s since %s", repo_full_name, since.isoformat())
        try:
            raw = await self._get_paginated(f"/repos/{repo_full_name}/commits", **params)
        except GitHubAPIError as e:
            if e.status == 409:  # empty repo
                logger.debug("Repository %s is empty, skipping.", repo_full_name)
                return []
            raise

        commits = []
        for c in raw:
            commit_data = c.get("commit", {})
            author_data = commit_data.get("author", {})
            parents = c.get("parents", [])

            commits.append(
                CommitInfo(
                    sha=c["sha"],
                    message=commit_data.get("message", ""),
                    author=author_data.get("name", self._config.author),
                    authored_date=datetime.fromisoformat(
                        author_data.get("date", datetime.now(timezone.utc).isoformat())
                    ),
                    repo_name=repo_full_name.split("/")[-1],
                    repo_full_name=repo_full_name,
                    url=c.get("html_url", ""),
                    is_merge=len(parents) > 1,
                )
            )

        logger.info("Found %d commits in %s", len(commits), repo_full_name)
        return commits

    async def get_commit_detail(self, repo_full_name: str, sha: str) -> CommitInfo:
        """Fetch full commit details including file changes and patches."""
        data = await self._get_json(f"/repos/{repo_full_name}/commits/{sha}")

        commit_data = data.get("commit", {})
        author_data = commit_data.get("author", {})
        stats = data.get("stats", {})
        parents = data.get("parents", [])

        files: list[FileChange] = []
        for f in data.get("files", []):
            patch = f.get("patch", "")
            # Truncate extremely large diffs
            if len(patch) > self._config.max_diff_size:
                patch = patch[: self._config.max_diff_size] + "\n... [diff truncated due to size]"

            files.append(
                FileChange(
                    filename=f["filename"],
                    status=f.get("status", ""),
                    additions=f.get("additions", 0),
                    deletions=f.get("deletions", 0),
                    patch=patch,
                    previous_filename=f.get("previous_filename"),
                )
            )

        return CommitInfo(
            sha=data["sha"],
            message=commit_data.get("message", ""),
            author=author_data.get("name", self._config.author),
            authored_date=datetime.fromisoformat(
                author_data.get("date", datetime.now(timezone.utc).isoformat())
            ),
            repo_name=repo_full_name.split("/")[-1],
            repo_full_name=repo_full_name,
            url=data.get("html_url", ""),
            files=files,
            total_additions=stats.get("additions", 0),
            total_deletions=stats.get("deletions", 0),
            is_merge=len(parents) > 1,
        )

    async def get_readme(self, repo_full_name: str) -> str | None:
        """Fetch the README content for a repository. Returns None if not found."""
        try:
            data = await self._get_json(f"/repos/{repo_full_name}/readme")
            content = data.get("content", "")
            encoding = data.get("encoding", "base64")
            if encoding == "base64" and content:
                decoded = base64.b64decode(content).decode("utf-8", errors="replace")
                # Truncate very long READMEs
                if len(decoded) > 8000:
                    decoded = decoded[:8000] + "\n... [README truncated]"
                return decoded
            return content
        except GitHubAPIError as e:
            if e.status == 404:
                logger.debug("No README found for %s", repo_full_name)
                return None
            raise

    async def get_repo_languages(self, repo_full_name: str) -> dict[str, int]:
        """Fetch the language breakdown for a repository."""
        try:
            return await self._get_json(f"/repos/{repo_full_name}/languages")
        except GitHubAPIError:
            return {}

    async def get_repo_tree(self, repo_full_name: str, branch: str = "main") -> list[str]:
        """Fetch top-level file/directory names to understand project structure."""
        try:
            data = await self._get_json(
                f"/repos/{repo_full_name}/git/trees/{branch}",
            )
            return [item["path"] for item in data.get("tree", [])[:50]]
        except GitHubAPIError:
            return []
