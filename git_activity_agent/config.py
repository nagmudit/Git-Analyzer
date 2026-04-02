"""
Environment-based configuration management.

All configuration is loaded from environment variables with sensible defaults.
A .env file is supported via python-dotenv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _get_env(key: str, default: str | None = None, required: bool = False) -> str:
    value = os.getenv(key, default)
    if required and not value:
        raise EnvironmentError(f"Required environment variable '{key}' is not set.")
    return value or ""


@dataclass(frozen=True)
class GitHubConfig:
    """GitHub API configuration."""

    token: str = field(repr=False, default_factory=lambda: _get_env("GITHUB_TOKEN", required=True))
    org: str = field(default_factory=lambda: _get_env("GITHUB_ORG", "Techcurators-fsdteam"))
    author: str = field(default_factory=lambda: _get_env("GITHUB_AUTHOR", required=True))
    api_base: str = field(default_factory=lambda: _get_env("GITHUB_API_BASE", "https://api.github.com"))
    per_page: int = 100
    max_diff_size: int = field(
        default_factory=lambda: int(_get_env("MAX_DIFF_SIZE", "15000"))
    )


@dataclass(frozen=True)
class LLMConfig:
    """LLM provider configuration."""

    api_key: str = field(repr=False, default_factory=lambda: _get_env("OPENAI_API_KEY", required=True))
    model: str = field(default_factory=lambda: _get_env("LLM_MODEL", "gpt-4o-mini"))
    max_tokens: int = field(default_factory=lambda: int(_get_env("LLM_MAX_TOKENS", "2048")))
    temperature: float = field(default_factory=lambda: float(_get_env("LLM_TEMPERATURE", "0.3")))


@dataclass(frozen=True)
class MemoryConfig:
    """Persistent memory configuration."""

    base_dir: Path = field(
        default_factory=lambda: Path(_get_env("MEMORY_DIR", ".agent_memory"))
    )

    @property
    def repo_context_dir(self) -> Path:
        return self.base_dir / "repo_contexts"

    @property
    def run_history_dir(self) -> Path:
        return self.base_dir / "run_history"


@dataclass(frozen=True)
class AgentConfig:
    """Top-level agent configuration."""

    lookback_hours: int = field(
        default_factory=lambda: int(_get_env("LOOKBACK_HOURS", "24"))
    )
    log_level: str = field(default_factory=lambda: _get_env("LOG_LEVEL", "INFO"))
    output_dir: Path = field(
        default_factory=lambda: Path(_get_env("OUTPUT_DIR", "output"))
    )
    manager_name: str = field(
        default_factory=lambda: _get_env("MANAGER_NAME", "Manager")
    )
    developer_name: str = field(
        default_factory=lambda: _get_env("DEVELOPER_NAME", required=True)
    )


@dataclass(frozen=True)
class AppConfig:
    """Root configuration container."""

    github: GitHubConfig = field(default_factory=GitHubConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


def load_config() -> AppConfig:
    """Load and validate the full application configuration."""
    return AppConfig()
