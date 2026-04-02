"""
CLI entry point for the Git Activity Agent.

Supports:
  python -m git_activity_agent             # daily update
  python -m git_activity_agent --hours 48  # lookback window
  python -m git_activity_agent --date 2025-01-15  # specific date
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from git_activity_agent.agent import ActivityAgent
from git_activity_agent.config import load_config
from git_activity_agent.logger import setup_logging, get_logger


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="git-activity-agent",
        description="Context-Aware Git Activity Agent — generates professional daily work update emails.",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Lookback window in hours (default: from config, typically 24).",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Specific date to analyze (YYYY-MM-DD). Overrides --hours.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path for the email. Defaults to output/<date>.txt.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Use plain text format instead of LLM-polished email.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    return parser.parse_args()


def _resolve_time_window(
    args: argparse.Namespace, default_hours: int
) -> tuple[datetime, datetime]:
    """Determine the since/until timestamps from CLI args."""
    now = datetime.now(timezone.utc)

    if args.date:
        try:
            target = datetime.strptime(args.date, "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
            return target, target + timedelta(hours=24)
        except ValueError:
            print(f"Error: Invalid date format '{args.date}'. Use YYYY-MM-DD.")
            sys.exit(1)

    hours = args.hours or default_hours
    return now - timedelta(hours=hours), now


async def _async_main() -> None:
    args = _parse_args()

    # Load config
    try:
        config = load_config()
    except EnvironmentError as e:
        print(f"\nConfiguration error: {e}")
        print("Please set the required environment variables or create a .env file.")
        print("See .env.example for the required variables.\n")
        sys.exit(1)

    # Setup logging
    log_level = args.log_level or config.agent.log_level
    setup_logging(level=log_level)
    logger = get_logger("cli")

    # Resolve time window
    since, until = _resolve_time_window(args, config.agent.lookback_hours)
    date_str = since.strftime("%Y-%m-%d")

    logger.info("=" * 60)
    logger.info("Git Activity Agent — Starting")
    logger.info("=" * 60)
    logger.info("Developer : %s", config.agent.developer_name)
    logger.info("Org       : %s", config.github.org)
    logger.info("Author    : %s", config.github.author)
    logger.info("Window    : %s to %s", since.isoformat(), until.isoformat())
    logger.info("=" * 60)

    # Run the agent
    agent = ActivityAgent(config)

    if args.plain:
        from git_activity_agent.email.generator import EmailGenerator

        report, subject, _ = await agent.run(since=since, until=until)
        plain_gen = EmailGenerator()
        body = plain_gen.generate_plain(report, config.agent.manager_name)
        subject = plain_gen.generate_subject(report)
    else:
        report, subject, body = await agent.run(since=since, until=until)

    # Output
    output_path = Path(args.output) if args.output else config.agent.output_dir / f"{date_str}.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    email_content = f"Subject: {subject}\n\n{body}"
    output_path.write_text(email_content, encoding="utf-8")

    # Print to console
    print("\n" + "=" * 60)
    print("  GENERATED EMAIL")
    print("=" * 60)
    print(f"\nSubject: {subject}\n")
    print(body)
    print("\n" + "=" * 60)
    print(f"Saved to: {output_path.resolve()}")
    print("=" * 60 + "\n")


def main() -> None:
    """Synchronous entry point."""
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
