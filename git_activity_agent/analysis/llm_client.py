"""
LLM client wrapper with retry logic and structured output parsing.

Provides a thin abstraction over the OpenAI API used by all analysis
components. Centralizes prompt execution, error handling, and token
management.
"""

from __future__ import annotations

import json
from typing import Any

from openai import AsyncOpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from git_activity_agent.config import LLMConfig
from git_activity_agent.logger import get_logger

logger = get_logger("analysis.llm_client")


class LLMClient:
    """Async LLM client with retry and structured JSON output."""

    def __init__(self, config: LLMConfig):
        self._config = config
        self._client = AsyncOpenAI(api_key=config.api_key)

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        before_sleep=lambda rs: logger.warning(
            "LLM request failed, retrying (attempt %d)...", rs.attempt_number
        ),
    )
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat completion request and return the response text."""
        response = await self._client.chat.completions.create(
            model=self._config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature or self._config.temperature,
            max_tokens=max_tokens or self._config.max_tokens,
        )
        content = response.choices[0].message.content or ""
        logger.debug(
            "LLM response: %d chars, model=%s",
            len(content),
            self._config.model,
        )
        return content

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Send a completion request expecting a JSON response."""
        raw = await self.complete(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first and last lines (fences)
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM JSON output, returning raw text")
            return {"raw_response": raw}
