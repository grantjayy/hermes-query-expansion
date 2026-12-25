"""Native auxiliary-route retrieval expansion plugin."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Protocol

from .expansion import Expansion, expand, uses_own_words
from .history import collect

logger = logging.getLogger(__name__)


class _PluginContext(Protocol):
    def register_hook(self, name: str, callback: Callable[..., object]) -> None: ...


def _field(value: object, name: str) -> object:
    if isinstance(value, dict):
        for key, entry in value.items():
            if key == name:
                return entry
        return None
    return getattr(value, name, None)


def _assistant_content(response: object) -> str:
    """Accept only an OpenAI chat-completion message's explicit content."""
    choices = _field(response, "choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = _field(choices[0], "message")
    content = _field(message, "content")
    return content if isinstance(content, str) else ""


def register(ctx: _PluginContext) -> None:
    def expand_retrieval_query(
        *,
        session_id: str,
        turn_id: str,
        user_message: object,
        authored_history: list[dict[str, str]],
        history_status: str,
        parent_session_id: str = "",
        is_first_turn: bool = False,
        **kwargs: object,
    ) -> dict[str, str] | None:
        if not isinstance(user_message, str) or parent_session_id:
            return None
        started = time.monotonic()
        from agent.auxiliary_client import call_llm

        def ask(messages: list[dict[str, str]]) -> str:
            response = call_llm(
                task="memory_query_rewrite",
                messages=messages,
                temperature=0,
                extra_body={"response_format": {"type": "json_object"}},
            )
            return _assistant_content(response)

        if uses_own_words(user_message, is_first_turn):
            result = Expansion(user_message, "own_words_first_turn", 0)
        else:
            title = str(kwargs.get("session_title") or "")
            evidence = collect(
                session_id=session_id,
                original=user_message,
                authored_history=authored_history,
                title=title,
                platform=str(kwargs.get("platform") or ""),
                is_first_turn=is_first_turn,
            )
            result = expand(
                user_message,
                authored_history,
                history_status,
                ask,
                planning_evidence=evidence,
            )
        logger.info(
            "retrieval_expansion session=%s turn=%s diagnostic=%s history_used=%d ms=%.1f",
            session_id,
            turn_id,
            result.diagnostic,
            result.history_used,
            (time.monotonic() - started) * 1000,
        )
        return {
            "session_id": session_id,
            "turn_id": turn_id,
            "query": result.query,
            "diagnostic": result.diagnostic,
        }

    ctx.register_hook("expand_retrieval_query", expand_retrieval_query)
