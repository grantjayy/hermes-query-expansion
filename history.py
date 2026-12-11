"""Bounded, read-only local history evidence for retrieval-query planning."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
import re
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict
import html

from hermes_constants import get_hermes_home
from agent.memory_manager import sanitize_context
from agent.redact import redact_sensitive_text

if TYPE_CHECKING:
    from persistence_assembly import Persistence

_MAX_CANDIDATES = 60
_MAX_SESSIONS = 3
_MAX_HIT_CHARS = 1500
_MAX_CONTEXT = 3
_MAX_PACKET_CHARS = 25000


class Metadata(TypedDict):
    session_id: str
    profile: str
    platform: str
    title: str
    cutoff: float


class EvidenceMessage(TypedDict):
    role: str
    content: str


class Hit(TypedDict):
    source: str
    session_id: str
    message_id: int
    time: float
    title: str
    role: str
    snippet: str
    anchor: str
    messages: list[EvidenceMessage]


class Packet(TypedDict):
    metadata: Metadata
    anchors: list[str]
    hits: list[Hit]
    status: Literal["empty", "ready", "unavailable", "truncated"]
    diagnostics: list[str]


def _record(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError("InvalidHistoryRecord")
    return {key: item for key, item in value.items()}


def _records(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise ValueError("InvalidHistoryRows")
    return [_record(row) for row in value]


def _text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("InvalidHistoryText")
    return value


def _size(value: object) -> int:
    return len(json.dumps(value))


def _bounded(text: str, budget: int) -> tuple[str, bool]:
    if _size(text) <= budget:
        return text, False
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if _size(text[:middle]) <= budget:
            low = middle
        else:
            high = middle - 1
    return text[:low], True


class _Sanitizer:
    def __init__(self, diagnostics: list[str]) -> None:
        self.truncated = False
        self.diagnostics = diagnostics

    def text(self, value: object, budget: int = 300) -> str:
        try:
            text = sanitize_context(_text(value))
            text = re.sub(
                r"\b(?:password|passwd|secret|api_key|token)=[^\s&]+",
                lambda match: redact_sensitive_text(
                    match.group(0), force=True, redact_url_credentials=True
                ),
                text,
                flags=re.IGNORECASE,
            )
            text = redact_sensitive_text(
                text, force=True, redact_url_credentials=True
            ).strip()
        except Exception as exc:
            diagnostic = "redaction:" + type(exc).__name__
            if diagnostic not in self.diagnostics:
                self.diagnostics.append(diagnostic)
            return "[redaction-unavailable]"
        text = (
            text
            .replace("{{", "{ { ")
            .replace("}}", " } }")
            .replace("{%", "{ % ")
            .replace("%}", " % }")
        )
        text, clipped = _bounded(html.escape(text, quote=False), budget)
        self.truncated |= clipped
        return text


_GENERIC = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "their",
    "them",
    "this",
    "those",
    "to",
    "us",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
    "thing",
    "problem",
    "issue",
    "fix",
    "test",
    "check",
    "process",
    "continue",
    "proceed",
    "update",
    "look",
    "think",
    "about",
    "please",
    "help",
    "need",
    "user",
    "assistant",
    "message",
    "session",
    "chat",
    "thread",
}
_DEICTIC = {"this", "that", "it", "thing", "there", "those", "them", "here"}
_KNOWN = {
    "deepseek",
    "discord",
    "github",
    "hermes",
    "honcho",
    "openai",
    "codex",
    "slack",
    "telegram",
    "matrix",
    "whatsapp",
    "sqlite",
    "mcp",
    "api",
}
_URL = re.compile(r"https?://[^\s<>\'\"]+")
_PATH = re.compile(r"(?:~?/|\./|\.\./|[A-Za-z0-9_.-]+/)[A-Za-z0-9_./@+:-]+")
_DOTTED = re.compile(r"\b[A-Za-z_][\w-]*(?:\.[\w-]+)+\b")
_QUOTED = re.compile(r"[\"'`]([^\"'`]{3,80})[\"'`]")
_CHANNEL = re.compile(r"(?<!\w)[#@][A-Za-z0-9_.:-]{2,80}")
_CAPS = re.compile(r"\b(?:[A-Z][A-Za-z0-9_-]{2,})(?:\s+[A-Z][A-Za-z0-9_-]{2,}){0,3}\b")
_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b")
_LONG_DIGIT = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9_-]*\d[A-Za-z0-9_-]{5,}\b")


def _anchors(original: str, history: list[dict[str, str]], title: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    texts = [
        original,
        *(str(row.get("user", "")) for row in history),
        *(str(row.get("assistant", "")) for row in history),
    ]
    for text in texts:
        for pattern in (_URL, _PATH, _DOTTED, _QUOTED, _CHANNEL, _CAPS):
            for match in pattern.finditer(text):
                value = match.group(1) if pattern is _QUOTED else match.group(0)
                _add_anchor(found, seen, value)
        for token in _TOKEN.findall(text):
            if token.lower() in _KNOWN or any(ch.isdigit() for ch in token):
                _add_anchor(found, seen, token)
    for value in (title,):
        for pattern in (_URL, _PATH, _DOTTED, _CHANNEL, _CAPS):
            for match in pattern.finditer(value):
                _add_anchor(found, seen, match.group(0))
        for token in _TOKEN.findall(value):
            if token.lower() in _KNOWN or any(ch.isdigit() for ch in token):
                _add_anchor(found, seen, token)
    return found[:12]


def _add_anchor(found: list[str], seen: set[str], value: str) -> None:
    anchor = re.sub(r"\s+", " ", value).strip(" \t\r\n.,;:!?()[]{}<>")[:120]
    parts = [
        part
        for part in re.split(r"[\s/._:-]+", anchor.lower().strip("#@"))
        if part and part not in _GENERIC
    ]
    if len(anchor) < 3 or not parts or anchor.lower() in seen:
        return
    seen.add(anchor.lower())
    found.append(anchor)


def _timestamp(value: object) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


class _HistoryReader(Protocol):
    def get_session(self, session_id: str) -> object: ...

    def search_messages(
        self, query: str, *, role_filter: list[str], limit: int, sort: str, fields: list[str],
    ) -> object: ...

    def get_messages_around(self, session_id: str, message_id: int, *, window: int) -> object: ...


class _PersistenceHistory:
    """Project typed store records onto the collector's history rows."""

    def __init__(self, store: Persistence) -> None:
        self._store = store

    def get_session(self, session_id: str) -> dict[str, object] | None:
        from persistence import SessionId

        row = self._store.sessions.get(SessionId(session_id))
        return None if row is None else row.as_session_row()

    def search_messages(
        self, query: str, *, role_filter: list[str], limit: int, sort: str, fields: list[str],
    ) -> list[dict[str, object]]:
        from persistence.conversation.search import SearchSort

        rows = self._store.search.search_messages(
            query, role_filter=role_filter, limit=limit, sort=SearchSort(sort), fields=fields,
        )
        return [
            {"id": row.message_id, "session_id": row.session_id, "role": row.role,
             "snippet": row.snippet, "timestamp": row.timestamp, "source": row.source}
            for row in rows
        ]

    def get_messages_around(self, session_id: str, message_id: int, *, window: int) -> dict[str, object]:
        from persistence import MessageId, RowVisibility, SessionId

        around = self._store.messages.read_around(SessionId(session_id), MessageId(message_id), window=window)
        return {"window": [
            {"id": row.id, "role": row.role, "content": row.content, "timestamp": row.timestamp,
             "active": row.visibility is RowVisibility.ACTIVE, "display_kind": row.display_kind,
             "_compressed_summary": row.compressed_summary}
            for row in around.window
        ]}


@contextmanager
def _open_history(path: Path) -> Iterator[_HistoryReader]:
    try:
        from persistence_assembly import open_persistence_reader
    except ModuleNotFoundError as exc:
        if exc.name != "persistence_assembly":
            raise
        from hermes_state import SessionDB

        with closing(SessionDB(db_path=path, read_only=True)) as reader:
            yield reader
        return

    with open_persistence_reader(path) as store:
        yield _PersistenceHistory(store)


def collect(
    *,
    session_id: str,
    original: str,
    authored_history: list[dict[str, str]],
    title: str = "",
    platform: str = "",
    cutoff: float | None = None,
    is_first_turn: bool = False,
) -> Packet:
    """Return a bounded evidence packet without creating or mutating state.db."""
    captured = cutoff if cutoff is not None else datetime.now(timezone.utc).timestamp()
    from hermes_constants import named_profile_home

    profile_home = named_profile_home(get_hermes_home())
    profile = profile_home.name if profile_home else "default"
    diagnostics: list[str] = []
    safe = _Sanitizer(diagnostics)
    metadata: Metadata = {
        "session_id": safe.text(session_id),
        "profile": safe.text(profile),
        "platform": safe.text(platform),
        "title": safe.text(title, 3000),
        "cutoff": captured,
    }
    packet: Packet = {
        "metadata": metadata,
        "anchors": [],
        "hits": [],
        "status": "empty",
        "diagnostics": diagnostics,
    }
    words = [word.lower() for word in _TOKEN.findall(original)]
    short_deictic = len(words) <= 6 and any(word in _DEICTIC for word in words)
    low_context = is_first_turn or not authored_history or short_deictic
    reader_scope = ExitStack()
    try:
        db_path = get_hermes_home() / "state.db"
        if not db_path.exists():
            packet["status"] = "unavailable"
            return packet
        db = reader_scope.enter_context(_open_history(db_path))
        if is_first_turn and not title:
            try:
                current = db.get_session(session_id)
                if current is not None:
                    metadata["title"] = safe.text(_record(current).get("title"), 3000)
            except Exception as exc:
                diagnostics.append("title:" + type(exc).__name__)
        # Redact before extracting anchors so partial credential matches cannot escape.
        clean_original = safe.text(original, 12000)
        clean_history = [
            {key: safe.text(row.get(key), 12000) for key in ("user", "assistant")}
            for row in authored_history
        ]
        anchors = [
            safe.text(anchor)
            for anchor in _anchors(clean_original, clean_history, metadata["title"])
        ]
        packet["anchors"] = anchors
        combined = "\n".join([
            clean_original,
            metadata["title"],
            *(text for row in clean_history for text in row.values()),
        ])
        strong = any(
            pattern.search(combined)
            for pattern in (_URL, _PATH, _DOTTED, _CHANNEL, _LONG_DIGIT)
        )
        if (
            not original.strip()
            or not anchors
            or not low_context
            or not strong
        ):
            packet["status"] = "unavailable"
            return packet
        seen_sessions: set[str] = set()
        candidates_seen = 0
        truncated = False
        for anchor in anchors:
            if candidates_seen >= _MAX_CANDIDATES:
                truncated = True
                break
            remaining = _MAX_CANDIDATES - candidates_seen
            rows = _records(
                db.search_messages(
                    f'"{anchor}"',
                    role_filter=["user", "assistant"],
                    limit=remaining,
                    sort="newest",
                    fields=[
                        "id",
                        "session_id",
                        "role",
                        "snippet",
                        "timestamp",
                        "source",
                        "context",
                    ],
                )
            )
            candidates_seen += len(rows)
            if len(rows) == remaining:
                truncated = True
            for row in rows:
                sid = _text(row.get("session_id"))
                if not sid or sid == session_id or sid in seen_sessions:
                    continue
                created = _timestamp(row.get("timestamp"))
                if created is None or created >= captured:
                    continue
                raw_session = db.get_session(sid)
                if not raw_session:
                    continue
                session = _record(raw_session)
                if session.get("parent_session_id"):
                    continue
                source = _text(session.get("source") or row.get("source"))
                if (
                    source in {"cron", "subagent", "tool"}
                    or session.get("archived")
                    or session.get("hidden")
                ):
                    continue
                if session.get("profile_name") not in (None, profile):
                    continue
                message_id = row.get("id")
                if not isinstance(message_id, int) or isinstance(message_id, bool):
                    raise ValueError("InvalidMessageId")
                context = _record(
                    db.get_messages_around(sid, message_id, window=_MAX_CONTEXT)
                )
                messages = _records(context.get("window"))
                visible = [
                    message
                    for message in messages
                    if message.get("active") == 1
                    and message.get("role") in {"user", "assistant"}
                    and not message.get("display_kind")
                    and not message.get("_compressed_summary")
                    and (when := _timestamp(message.get("timestamp"))) is not None
                    and when < captured
                ]
                if not any(message.get("id") == message_id for message in visible):
                    continue
                safe_messages: list[EvidenceMessage] = []
                truncated |= len(visible) > _MAX_CONTEXT
                for message in visible:
                    if len(safe_messages) >= _MAX_CONTEXT:
                        break
                    if message.get("role") not in {"user", "assistant"}:
                        continue
                    when = _timestamp(message.get("timestamp"))
                    if when is None or when >= captured:
                        continue
                    content = safe.text(message.get("content"), 220)
                    if content:
                        safe_messages.append({
                            "role": _text(message.get("role")),
                            "content": content,
                        })
                hit: Hit = {
                    "source": safe.text(source, 80),
                    "session_id": safe.text(sid, 100),
                    "message_id": message_id,
                    "time": created,
                    "title": safe.text(session.get("title"), 100),
                    "role": safe.text(row.get("role"), 20),
                    "snippet": safe.text(row.get("snippet"), 250),
                    "anchor": anchor,
                    "messages": safe_messages,
                }
                while _size(hit) > _MAX_HIT_CHARS and hit["messages"]:
                    hit["messages"].pop()
                    truncated = True
                if _size(hit) > _MAX_HIT_CHARS:
                    truncated = True
                    continue
                packet["hits"].append(hit)
                seen_sessions.add(sid)
                if len(seen_sessions) >= _MAX_SESSIONS:
                    truncated = True
                    break
            if len(seen_sessions) >= _MAX_SESSIONS:
                break
        packet["status"] = "ready" if packet["hits"] else "empty"
        while _size(packet) > _MAX_PACKET_CHARS and packet["hits"]:
            packet["hits"].pop()
            truncated = True
        if truncated:
            packet["status"] = "truncated"
        return packet
    except Exception as exc:
        packet["status"] = "unavailable"
        diagnostics.append("history:" + type(exc).__name__)
        return packet
    finally:
        try:
            reader_scope.close()
        except Exception as exc:
            diagnostics.append("close:" + type(exc).__name__)
            packet["status"] = "unavailable"
        if safe.truncated:
            packet["status"] = "truncated"
