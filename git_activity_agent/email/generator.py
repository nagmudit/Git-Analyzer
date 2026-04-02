"""
Professional email generator for daily work updates.

Produces clean, manager-friendly email content from a DailyReport.
Supports both plain text and optional LLM-polished output.
"""

from __future__ import annotations

from git_activity_agent.analysis.llm_client import LLMClient
from git_activity_agent.logger import get_logger
from git_activity_agent.models import DailyReport, ChangeCategory

logger = get_logger("email.generator")

_CATEGORY_LABELS = {
    ChangeCategory.FEATURE: "New Feature",
    ChangeCategory.BUG_FIX: "Bug Fix",
    ChangeCategory.REFACTOR: "Refactor",
    ChangeCategory.OPTIMIZATION: "Optimization",
    ChangeCategory.DOCUMENTATION: "Documentation",
    ChangeCategory.TESTING: "Testing",
    ChangeCategory.CONFIGURATION: "Configuration",
    ChangeCategory.DEPENDENCY: "Dependency Update",
    ChangeCategory.STYLE: "Code Style",
    ChangeCategory.CHORE: "Maintenance",
}

_POLISH_SYSTEM_PROMPT = """\
You are a professional email writer for engineering work updates.

Given a structured daily work report, produce a polished email body.

Requirements:
- Professional but not overly formal tone
- Concise — managers scan quickly
- Group updates by project
- Highlight meaningful accomplishments
- Use bullet points for readability
- Do NOT include "Subject:" in the body
- Do NOT include email headers or signatures
- Start directly with a brief greeting and jump into updates
- End with a simple sign-off line

Write the email as plain text (no HTML, no markdown formatting)."""


class EmailGenerator:
    """Generates professional daily update emails."""

    def __init__(self, llm: LLMClient | None = None):
        self._llm = llm

    def generate_subject(self, report: DailyReport) -> str:
        """Generate the email subject line."""
        repo_names = [ps.repo_name for ps in report.project_summaries]
        if len(repo_names) <= 3:
            projects = ", ".join(repo_names)
        else:
            projects = f"{', '.join(repo_names[:2])}, and {len(repo_names) - 2} more"

        return f"Daily Update — {report.date} — {projects}"

    def generate_plain(self, report: DailyReport, manager_name: str = "Manager") -> str:
        """Generate a structured plain-text email (no LLM needed)."""
        lines = [
            f"Hi {manager_name},",
            "",
            f"Here's my work update for {report.date}.",
            "",
        ]

        for ps in report.project_summaries:
            project_label = ps.repo_name
            if ps.project_description:
                project_label += f" — {ps.project_description[:80]}"

            lines.append(f"## {project_label}")
            lines.append("")

            for wi in ps.work_items:
                category_label = _CATEGORY_LABELS.get(wi.category, "Update")
                lines.append(f"  • [{category_label}] {wi.description}")

            lines.append("")

        if report.cross_project_notes:
            lines.append(f"Additional notes: {report.cross_project_notes}")
            lines.append("")

        # Summary stats
        lines.append(
            f"Total: {report.total_commits} commit(s) across {report.total_repos} project(s)."
        )
        lines.append("")
        lines.append("Best regards,")
        lines.append(report.developer_name)

        return "\n".join(lines)

    async def generate_polished(
        self,
        report: DailyReport,
        manager_name: str = "Manager",
    ) -> str:
        """Generate an LLM-polished professional email."""
        if not self._llm:
            logger.info("No LLM configured for email polishing, using plain format")
            return self.generate_plain(report, manager_name)

        # Build structured data for the LLM
        plain_draft = self.generate_plain(report, manager_name)
        user_prompt = (
            f"Developer name: {report.developer_name}\n"
            f"Manager name: {manager_name}\n"
            f"Date: {report.date}\n\n"
            f"Structured report to polish:\n\n{plain_draft}"
        )

        try:
            polished = await self._llm.complete(
                system_prompt=_POLISH_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.4,
            )
            return polished.strip()
        except Exception as e:
            logger.warning("Email polishing failed, using plain format: %s", e)
            return self.generate_plain(report, manager_name)
