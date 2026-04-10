# Context-Aware Git Activity Agent

A production-grade AI agent that analyzes your GitHub work activity and generates professional daily update emails for your manager.

## What It Does

- **Discovers** all repositories in your GitHub organization
- **Identifies** your commits within a configurable time window
- **Analyzes** diffs intelligently to understand what was actually built, fixed, or improved
- **Maintains persistent memory** of what each repository does (learns once, remembers forever)
- **Aggregates** related commits into cohesive work summaries
- **Generates** clean, professional manager update emails — ready to send

## Architecture

```
git_activity_agent/
├── config.py                 # Environment-based configuration
├── logger.py                 # Structured logging
├── models.py                 # Pydantic domain models
├── agent.py                  # Main orchestrator
├── github/
│   └── client.py             # GitHub REST API client with retry & rate-limit handling
├── analysis/
│   ├── llm_client.py         # LLM wrapper with retry and JSON parsing
│   ├── diff_analyzer.py      # Commit diff analysis (LLM-powered)
│   ├── repo_context.py       # Repository context builder with persistent memory
│   └── aggregator.py         # Work item aggregation
├── email/
│   └── generator.py          # Professional email generation
└── memory/
    └── store.py              # File-based persistent memory
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

| Variable | Required | Description |
|---|---|---|
| `GITHUB_TOKEN` | Yes | GitHub personal access token (repo scope) |
| `GITHUB_ORG` | Yes | GitHub organization name |
| `GITHUB_AUTHOR` | Yes | Your GitHub username |
| `OPENAI_API_KEY` | Yes | OpenAI API key |
| `DEVELOPER_NAME` | Yes | Your full name (for email signature) |
| `MANAGER_NAME` | No | Your manager's name (default: "Manager") |
| `LLM_MODEL` | No | Model to use (default: `gpt-4o-mini`) |
| `LOOKBACK_HOURS` | No | Hours to look back (default: 24) |

### 3. Run

```bash
# Daily update (last 24 hours)
python -m git_activity_agent

# Custom time window
python -m git_activity_agent --hours 48

# Specific date
python -m git_activity_agent --date 2025-01-15

# Day-wise analysis (interactive selection of repo + time window)
python -m git_activity_agent.daywise

# Day-wise analysis for selected repo and lookback window
python -m git_activity_agent.daywise --hours 168 --repo Git-Analyzer

# Day-wise analysis for explicit date range (inclusive)
python -m git_activity_agent.daywise --start-date 2026-03-01 --end-date 2026-03-31 --repo nagmudit/Git-Analyzer

# Plain text (no LLM polishing)
python -m git_activity_agent --plain

# Debug logging
python -m git_activity_agent --log-level DEBUG
```

The email is printed to the console and saved to `output/<date>.txt`.

The day-wise report is printed to the console and saved to
`output/daywise_<from>_to_<to>.txt` by default.

## How It Works

### Pipeline

1. **Repository Discovery** — Fetches all repos from the configured GitHub org
2. **Commit Scanning** — Finds your commits within the time window across all repos
3. **Diff Enrichment** — Fetches file changes and patches for each commit
4. **Repository Context** — Builds (or retrieves from memory) an understanding of what each project does
5. **Diff Analysis** — LLM analyzes each commit to understand the actual engineering work
6. **Work Aggregation** — Related commits are merged into meaningful work items
7. **Email Generation** — Produces a polished, manager-ready email

### Persistent Memory

The first time the agent encounters a repository, it:
- Reads the README
- Analyzes the language breakdown
- Examines the file structure
- Uses LLM to build a project understanding

This context is stored in `.agent_memory/repo_contexts/` and reused on future runs. Context is refreshed automatically when it becomes stale (configurable, default: 30 days).

### Intelligent Diff Analysis

Instead of restating commit messages, the agent reads actual diffs and infers:
- Features implemented
- Bugs fixed
- Architectural improvements
- Refactors and optimizations

Trivial commits (formatting, linting, typos) are detected and filtered.

### Work Aggregation

Multiple commits for the same feature are combined. For example:

**Raw commits:**
- "added auth middleware"
- "added route protection"
- "added logout endpoint"

**Agent output:**
> "Implemented role-based authentication including middleware, route protection, and logout functionality."

## Edge Case Handling

| Scenario | Behavior |
|---|---|
| Extremely large diffs | Truncated to configurable limit |
| Repos without READMEs | Context built from file structure & languages |
| Trivial commits | Detected and excluded from summaries |
| Merge/squash commits | Identified and handled appropriately |
| Many commits per repo | Processed with controlled concurrency |
| GitHub rate limits | Automatic backoff and retry |
| Partial API failures | Graceful degradation — other repos still processed |
| Empty repositories | Skipped silently |

## Cost Optimization

- Repository context is cached — no re-analysis on subsequent runs
- Trivial commits are detected with heuristics (no LLM call)
- Merge commits are skipped
- Large diffs are truncated before sending to LLM
- Uses `gpt-4o-mini` by default for cost efficiency

## Extensibility

The modular architecture supports future extensions:
- **Weekly reports** — aggregate multiple daily runs
- **JIRA integration** — map work items to tickets
- **Changelog generation** — produce release notes from commits
- **Productivity analytics** — track patterns over time
- **Slack/Teams notifications** — post updates to channels

## License

Internal developer tool.
