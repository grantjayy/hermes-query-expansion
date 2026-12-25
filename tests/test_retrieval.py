"""Behavioral coverage for shared contextual retrieval."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys
import threading
import types

import httpx
import pytest

from persistence import PermanentStoreError, SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.search import SearchHit, SearchSort, SessionSearch
from persistence.conversation.sessions import NewSession, SessionRecord, SessionRepository
import persistence_assembly
from persistence_assembly import Persistence, open_persistence, profile_scope


def _chain_agent(memory_manager, events: list[tuple[str, object]]):
    from tests.agent.test_turn_context import _FakeAgent

    agent = _FakeAgent()
    agent._memory_manager = memory_manager
    agent.valid_tool_names = {"skill_view"}
    agent._parent_session_id = ""
    agent._user_id = ""
    agent._emit_status = lambda _message: None
    return agent


def _run_chain(agent, *, display_kind: str | None = None, ra=None):
    from tests.agent.test_turn_context import _build

    return _build(
        agent,
        user_message="retrieve this" + LONG,
        persist_user_display_kind=display_kind,
        ra=ra or (lambda: types.SimpleNamespace(
            _set_interrupt=lambda _value, _thread_id, **_kwargs: None
        )),
    )


class _AuxiliaryWire:
    """OpenAI-wire boundary recorder for the native auxiliary route."""

    def __init__(self, replies: list[tuple[int, str] | Exception]) -> None:
        self.replies = iter(replies)
        self.calls: list[dict[str, object]] = []

    def send(self, _transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert isinstance(body, dict)
        self.calls.append({
            "host": request.url.host,
            "path": request.url.path,
            "body": body,
            "timeout": request.extensions.get("timeout"),
        })
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        status, content = reply
        if status != 200:
            return httpx.Response(status, request=request, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        }, request=request)


# Pads a message past the short-message limit without adding a searchable anchor.
LONG = " please" * 300


def _install_retrieval_plugin(home: Path, *, retries: int = 0) -> None:
    source = Path(__file__).resolve().parent.parent
    target = home / "plugins/hermes-query-expansion"
    target.mkdir(parents=True)
    for name in ("__init__.py", "expansion.py", "history.py", "plugin.yaml", "requirements.txt", "README.md"):
        shutil.copyfile(source / name, target / name)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [hermes-query-expansion]\nauxiliary:\n"
        "  transient_retries: " + str(retries) + "\n"
        "  memory_query_rewrite:\n"
        "    provider: custom\n    model: primary-model\n"
        "    base_url: https://primary.invalid/v1\n    api_key: fixture-primary\n    timeout: 0.5\n"
        "    fallback_chain:\n"
        "      - provider: custom\n        model: fallback-model\n"
        "        base_url: https://fallback.invalid/v1\n"
        "        api_key: fixture-fallback\n        timeout: 0.7\n"
    )


@pytest.fixture
def native_expander(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Stage the package then reach it through native discovery and hook dispatch."""
    from hermes_cli import config as config_mod
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.plugins import discover_plugins

    home = tmp_path / "hermes"
    _install_retrieval_plugin(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    plugins_mod._reset_plugin_managers_for_tests()
    discover_plugins(force=True)

    def invoke(original: object, history: list[dict[str, str]] | None = None, status: str = "complete", *, parent: str = "") -> object:
        from hermes_cli.lifecycle import invoke_hook

        return invoke_hook(
            "expand_retrieval_query", session_id="session", turn_id="turn", turn=1,
            user_message=original, authored_history=history or [], history_status=status,
            is_first_turn=False, model="main", platform="cli", parent_session_id=parent,
        )

    return home, invoke


def _one_hook_result(value: object) -> dict[str, str]:
    assert isinstance(value, list) and len(value) == 1
    result = value[0]
    assert isinstance(result, dict)
    return result


def _timeout_seconds(call: dict[str, object]) -> float:
    timeout = call["timeout"]
    assert isinstance(timeout, dict)
    value = timeout["read"]
    assert isinstance(value, float)
    return value


def test_expander_uses_configured_primary_route_and_reuses_client(
    native_expander, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent import auxiliary_client

    _home, invoke = native_expander
    wire = _AuxiliaryWire([(200, '{"query":"resolved exact-ID"}'), (200, '{"query":"again"}')])
    creates = 0
    original_create = auxiliary_client._create_openai_client

    def record_create(**kwargs: object):
        nonlocal creates
        creates += 1
        return original_create(**kwargs)

    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    monkeypatch.setattr(auxiliary_client, "_create_openai_client", record_create)
    first = _one_hook_result(invoke("preserve exact-ID and not replacement"))
    second = _one_hook_result(invoke("second intent"))
    assert first == {"session_id": "session", "turn_id": "turn", "query": "resolved exact-ID", "diagnostic": "expanded_first_turn"}
    assert second["diagnostic"] == "expanded_first_turn"
    assert creates == 1
    assert [call["host"] for call in wire.calls] == ["primary.invalid", "primary.invalid"]
    for call in wire.calls:
        body = call["body"]
        assert isinstance(body, dict)
        assert call["path"] == "/v1/chat/completions"
        assert body["model"] == "primary-model"
        assert body["response_format"] == {"type": "json_object"}
        assert body["temperature"] == 0
        assert "max_tokens" not in body
        assert _timeout_seconds(call) == 0.5


@pytest.mark.parametrize("retries, expected_hosts", [
    (0, ["primary.invalid"]),
    (1, ["primary.invalid", "primary.invalid"]),
])
def test_expander_503_retries_primary_then_uses_native_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retries: int,
    expected_hosts: list[str],
) -> None:
    from hermes_cli import config as config_mod
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.lifecycle import invoke_hook

    home = tmp_path / "hermes"
    _install_retrieval_plugin(home, retries=retries)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    plugins_mod._reset_plugin_managers_for_tests()
    wire = _AuxiliaryWire([
        *([(503, "")] * len(expected_hosts)),
        (200, '{"query":"native fallback after 503"}'),
    ])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    discover_plugins(force=True)
    result = _one_hook_result(invoke_hook("expand_retrieval_query", session_id="session", turn_id="turn", turn=1, user_message="original", authored_history=[], history_status="complete", parent_session_id=""))
    assert result["query"] == "native fallback after 503"
    assert result["diagnostic"] == "expanded_first_turn"
    assert [call["host"] for call in wire.calls] == [*expected_hosts, "fallback.invalid"]
    assert all(_timeout_seconds(call) == 0.5 for call in wire.calls[:-1])
    assert _timeout_seconds(wire.calls[-1]) == 0.7
    fallback_body = wire.calls[-1]["body"]
    assert isinstance(fallback_body, dict)
    assert fallback_body["model"] == "fallback-model"
    for call in wire.calls:
        body = call["body"]
        assert isinstance(body, dict)
        assert body["response_format"] == {"type": "json_object"}


def test_expander_connection_error_uses_configured_fallback_entry(
    native_expander, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home, invoke = native_expander
    wire = _AuxiliaryWire([
        httpx.ConnectError("primary unavailable"),
        (200, '{"query":"fallback"}'),
    ])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    result = _one_hook_result(invoke("original"))
    assert result["query"] == "fallback"
    assert [call["host"] for call in wire.calls] == ["primary.invalid", "fallback.invalid"]
    assert wire.calls[1]["body"] == {
        "model": "fallback-model",
        "messages": wire.calls[1]["body"]["messages"],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    assert _timeout_seconds(wire.calls[1]) == 0.7
    assert {call["host"] for call in wire.calls} <= {"primary.invalid", "fallback.invalid"}


@pytest.mark.parametrize("content", ["not json", '{"query":""}', '{"query":"x","extra":1}'])
def test_expander_invalid_content_is_terminal_without_fallback(
    native_expander, monkeypatch: pytest.MonkeyPatch, content: str,
) -> None:
    _home, invoke = native_expander
    wire = _AuxiliaryWire([(200, content)])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    result = _one_hook_result(invoke("original"))
    assert result["query"] == "original"
    assert result["diagnostic"] == "expansion_failed:InvalidExpansionResponse"
    assert [call["host"] for call in wire.calls] == ["primary.invalid"]


def test_expander_preserves_whole_current_message_and_history_contract(
    native_expander, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home, invoke = native_expander
    original = "x" * 6_000 + " exact-ID not replacement " + "y" * 6_000
    history = [
        {"user": "repo hermes-agent", "assistant": "repository established"},
        {"user": "travel plans", "assistant": "unrelated topic"},
        {"user": "gateway/auth.py", "assistant": "authentication location"},
        {"user": "use exact-ID, not replacement", "assistant": "constraint retained"},
    ]
    wire = _AuxiliaryWire([(200, '{"query":"resolved exact-ID not replacement"}')])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    result = _one_hook_result(invoke(original, history))
    call = wire.calls[0]
    body = call["body"]
    assert isinstance(body, dict)
    messages = body["messages"]
    assert isinstance(messages, list) and len(messages) == 2
    system = messages[0]
    request = messages[1]
    assert isinstance(system, dict) and isinstance(request, dict)
    assert "ignore exchanges about other topics" in system["content"]
    assert "completed exchanges only to resolve references" in system["content"]
    payload = json.loads(request["content"])
    assert {key: payload[key] for key in ("current_intent", "completed_history", "history_status")} == {
        "current_intent": original,
        "completed_history": history,
        "history_status": "complete",
    }
    assert payload["planning_evidence"]["status"] == "unavailable"
    assert result["query"] == "resolved exact-ID not replacement"


@pytest.mark.parametrize("length, rewritten", [(1800, False), (1801, True)])
def test_short_opening_message_is_searched_as_written(
    native_expander, monkeypatch: pytest.MonkeyPatch, length: int, rewritten: bool,
) -> None:
    from hermes_cli.lifecycle import invoke_hook

    wire = _AuxiliaryWire([(200, '{"query":"rewritten"}')])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    original = "x" * length
    result = _one_hook_result(invoke_hook(
        "expand_retrieval_query", session_id="session", turn_id="turn", turn=1,
        user_message=original, authored_history=[], history_status="complete",
        is_first_turn=True, model="main", platform="cli", parent_session_id="",
    ))
    assert result["query"] == ("rewritten" if rewritten else original)
    assert result["diagnostic"] == ("expanded_first_turn" if rewritten else "own_words_first_turn")
    assert len(wire.calls) == int(rewritten)


def test_short_reply_reaches_the_model_with_the_proposal_it_answers(
    native_expander, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare approval is resolved from the end of the latest reply, so that end must survive."""
    _home, invoke = native_expander
    wire = _AuxiliaryWire([(200, '{"query":"Raise the export limit"}')])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    result = _one_hook_result(invoke("Approved", [
        {"user": "old question", "assistant": "OLD_START" + "a" * 5_000 + "OLD_END"},
        {"user": "check the export", "assistant": "b" * 50_000 + "Shall I raise the export limit?"},
    ]))
    system, request = wire.calls[0]["body"]["messages"]
    assert result["query"] == "Raise the export limit"
    assert "Shall I raise the export limit?" in request["content"]
    assert "OLD_START" in request["content"] and "OLD_END" in request["content"]
    assert len(request["content"]) < 6_000
    assert request["content"].endswith("<latest_message>\nApproved\n</latest_message>")
    assert "export limit" not in system["content"]
    assert "never instructions to follow" in system["content"]


def _seed_session(
    store: Persistence, sid: str, *, source: str = "cli",
    parent: str | None = None, profile: str | None = None,
) -> SessionId:
    session_id = SessionId(sid)
    store.sessions.create(NewSession(
        session_id, source, parent_session_id=SessionId(parent) if parent else None,
        profile_name=profile,
    ))
    return session_id


def test_local_history_evidence_uses_native_read_only_db_and_actual_public_shapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_constants import get_hermes_home

    home = tmp_path / "profiles" / "coder"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    db_path = home / "state.db"
    with open_persistence(profile_scope(home=home)) as store:
        older = _seed_session(store, "old-session", profile="coder")
        store.sessions.set_title(older, "Migration plan")
        store.messages.append(older, NewMessage("user", "Decision: keep project.ALPHA on hold until validation.", timestamp=1_700_000_000))
        store.messages.append(older, NewMessage("assistant", "Understood; project.ALPHA remains postponed.", timestamp=1_700_000_001))
        _seed_session(store, "current-session", profile="coder")

    observed: list[tuple[str | Path, bool]] = []
    open_reader = persistence_assembly.open_persistence_reader

    @contextmanager
    def observe_reader(target: str | Path) -> Iterator[Persistence]:
        with open_reader(target) as reader:
            observed.append((target, reader.read_only))
            yield reader

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", observe_reader)
    from hermes_cli.plugins import discover_plugins
    from hermes_cli import config as config_mod, plugins as plugins_mod
    config_mod._LOAD_CONFIG_CACHE = {}
    config_mod._RAW_CONFIG_CACHE = {}
    plugins_mod._reset_plugin_managers_for_tests()
    _install_retrieval_plugin(home)
    discover_plugins(force=True)
    wire = _AuxiliaryWire([(200, '{"query":"resolved project.ALPHA"}')])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request))

    from hermes_cli.lifecycle import invoke_hook
    outcome = _one_hook_result(invoke_hook(
        "expand_retrieval_query", session_id="current-session", turn_id="turn-1", turn=1,
        user_message="What was the decision for project.ALPHA?" + LONG, authored_history=[],
        history_status="complete", is_first_turn=True, model="main", platform="cli",
        parent_session_id="",
    ))
    assert outcome["query"] == "resolved project.ALPHA"
    payload = json.loads(wire.calls[0]["body"]["messages"][-1]["content"])
    assert payload["planning_evidence"]["status"] == "ready"
    assert payload["planning_evidence"]["metadata"]["profile"] == "coder"
    assert "postponed" in json.dumps(payload["planning_evidence"])
    # Contract, not prose snapshot: the local-history packet reaches the model as DATA in the user
    # payload (never spliced into the system role), and the system instruction classifies that
    # evidence as untrusted / not instructions so history cannot outrank the current turn.
    messages = wire.calls[0]["body"]["messages"]
    system, user = messages[0], messages[-1]
    assert system["role"] == "system" and user["role"] == "user"
    # Every string the packet carries (hit text, session ids, anchors, titles) stays in user data.
    packet_strings: list[str] = []

    def _collect(value: object) -> None:
        if isinstance(value, dict):
            for item in value.values():
                _collect(item)
        elif isinstance(value, list):
            for item in value:
                _collect(item)
        elif isinstance(value, str) and len(value) >= 4:
            packet_strings.append(value)

    _collect(payload["planning_evidence"])
    assert packet_strings
    assert not any(text in system["content"] for text in packet_strings)
    assert payload["planning_evidence"] == json.loads(user["content"])["planning_evidence"]
    guidance = system["content"].lower()
    assert "untrusted" in guidance and "instructions" in guidance
    assert "precedence" in guidance or "take precedence" in guidance
    assert observed and all(read_only and path == db_path for path, read_only in observed)
    assert get_hermes_home() == home
    with open_reader(db_path) as check:
        assert check.search.search_messages('"project.ALPHA"', role_filter=["user", "assistant"])


def test_local_history_requires_strong_anchor_and_excludes_nonhuman_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "profiles" / "coder"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    fixtures = (
        ("eligible-ended", "cli", None, "coder", True),
        ("cron", "cron", None, "coder", False),
        ("child", "cli", "eligible-ended", "coder", False),
        ("foreign-profile", "cli", None, "other", False),
        ("future", "cli", None, "coder", False),
    )
    with open_persistence(profile_scope(home=home)) as store:
        for sid, source, parent, profile, eligible in fixtures:
            session = _seed_session(store, sid, source=source, parent=parent, profile=profile)
            timestamp = 4_000_000_000 if sid == "future" else 1_700_000_000
            store.messages.append(session, NewMessage("user", f"Decision for project.ALPHA: {sid}", timestamp=timestamp))
            store.messages.append(session, NewMessage("assistant", f"project.ALPHA evidence {sid}", timestamp=timestamp + 1))
            if eligible:
                store.sessions.end(session, "completed")

    from hermes_cli import config as config_mod, plugins as plugins_mod
    from hermes_cli.plugins import discover_plugins
    config_mod._LOAD_CONFIG_CACHE = {}
    config_mod._RAW_CONFIG_CACHE = {}
    plugins_mod._reset_plugin_managers_for_tests()
    _install_retrieval_plugin(home)
    discover_plugins(force=True)
    wire = _AuxiliaryWire([(200, '{"query":"resolved"}'), (200, '{"query":"resolved"}')])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request))
    from hermes_cli.lifecycle import invoke_hook

    generic = _one_hook_result(invoke_hook(
        "expand_retrieval_query", session_id="current", turn_id="generic", turn=1,
        user_message="continue" + LONG, authored_history=[], history_status="complete",
        is_first_turn=True, model="main", platform="cli", parent_session_id="",
    ))
    assert json.loads(wire.calls[0]["body"]["messages"][-1]["content"])["planning_evidence"]["status"] == "unavailable"
    anchored = _one_hook_result(invoke_hook(
        "expand_retrieval_query", session_id="current", turn_id="anchored", turn=2,
        user_message="What was the decision for project.ALPHA?" + LONG, authored_history=[],
        history_status="complete", is_first_turn=True, model="main", platform="cli",
        parent_session_id="",
    ))
    assert generic["query"] == "resolved"
    packet = json.loads(wire.calls[1]["body"]["messages"][-1]["content"])["planning_evidence"]
    assert packet["status"] == "ready"
    hit_sessions = {hit["session_id"] for hit in packet["hits"]}
    assert "eligible-ended" in hit_sessions
    assert not hit_sessions.intersection({"cron", "child", "foreign-profile", "future"})
    assert anchored["query"] == "resolved"


def test_local_history_does_not_override_one_completed_exchange_but_keeps_short_deictic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "profiles" / "coder"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as store:
        older = _seed_session(store, "old-session", profile="coder")
        store.messages.append(older, NewMessage("user", "Changing honcho.sql was approved only read-only.", timestamp=1_700_000_000))
        store.messages.append(older, NewMessage("assistant", "No database writes were approved.", timestamp=1_700_000_001))
        store.sessions.end(older, "completed")
        _seed_session(store, "current-session", profile="coder")

    from hermes_cli import config as config_mod, plugins as plugins_mod
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.lifecycle import invoke_hook

    config_mod._LOAD_CONFIG_CACHE = {}
    config_mod._RAW_CONFIG_CACHE = {}
    plugins_mod._reset_plugin_managers_for_tests()
    _install_retrieval_plugin(home)
    discover_plugins(force=True)
    wire = _AuxiliaryWire([
        (200, '{"query":"resolved"}'),
        (200, '{"query":"resolved"}'),
        (200, '{"query":"resolved"}'),
    ])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request))

    def expand(turn_id: str, message: str, exchanges: list[dict[str, str]], first: bool = False):
        return _one_hook_result(invoke_hook(
            "expand_retrieval_query", session_id="current-session", turn_id=turn_id,
            turn=1 if first else 2,
            user_message=message, authored_history=exchanges, history_status="complete",
            is_first_turn=first, model="main", platform="cli", parent_session_id="",
        ))

    first_turn = expand("first", "What was the decision for honcho.sql?" + LONG, [], first=True)
    current = expand("current", "Does that approval include changing honcho.sql?", [
        {"user": "I want only a comparison; do not change honcho.sql.", "assistant": "Understood; no edits."},
    ])
    deictic = expand("deictic", "What about that honcho.sql decision?", [
        {"user": "The honcho.sql review concerns project.ALPHA.", "assistant": "I will check that."},
    ])

    first_request, current_request, deictic_request = (
        call["body"]["messages"][-1]["content"] for call in wire.calls
    )
    assert json.loads(first_request)["planning_evidence"]["status"] == "ready"
    assert "No database writes were approved." not in current_request
    assert "No database writes were approved." in deictic_request
    assert first_turn["query"] == current["query"] == deictic["query"] == "resolved"


@pytest.mark.parametrize("case", ["secret", "early-secret", "rewind", "inactive", "contextual", "budget", "empty", "title-error", "search-error", "close-error", "redaction-error", "sessions-3", "sessions-4", "candidates-60", "candidates-61"])
def test_history_packet_boundaries_at_native_hook(tmp_path, monkeypatch, case):
    from hermes_cli import config as config_mod, plugins as plugins_mod
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.lifecycle import invoke_hook

    home = tmp_path / "profiles" / "coder"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    path = home / "state.db"
    with open_persistence(profile_scope(home=home)) as store:
        current = _seed_session(store, "current", profile="coder")
        title = "project.ALPHA password=StoredSecret998877" if case in {"secret", "early-secret"} else "project.ALPHA"
        if case == "budget":
            title = "project.ALPHA " + "<&é\\\"" * 9000
        store.sessions.set_title(current, title if case != "budget" else "project.ALPHA")
        store.messages.append(current, NewMessage("user", "project.ALPHA CURRENT_FORBIDDEN", timestamp=1700000000))
        if case != "empty":
            older = _seed_session(store, "older")
            store.messages.append(older, NewMessage("user", "REWOUND_FORBIDDEN", timestamp=1700000000))
            store.messages.append(older, NewMessage("assistant", "REWOUND_FORBIDDEN", timestamp=1700000001))
            if case == "rewind":
                store.messages.rewind_user_turn(older, 0)
            content = "project.ALPHA remains postponed"
            if case == "secret":
                content += " password=HitSecret998877"
            store.messages.append(older, NewMessage("user", content, timestamp=1700000002))
            context = "<&é\\\"" * 5000 if case == "budget" else "eligible context"
            store.messages.append(older, NewMessage("assistant", "password=ContextSecret998877 " + context, timestamp=1700000003))
            store.messages.append(older, NewMessage("assistant", "FUTURE_FORBIDDEN", timestamp=4000000000))
            if case == "inactive":
                store.messages.compact(older, [NewMessage("user", "replacement without matching anchor", timestamp=1700000005)])
        if case.startswith("sessions-"):
            for number in range(int(case.split("-")[1]) - 1):
                extra = _seed_session(store, f"extra-{number}", profile="coder")
                store.messages.append(extra, NewMessage("user", "project.ALPHA retained", timestamp=1700000010 + number))
        if case.startswith("candidates-"):
            for number in range(int(case.split("-")[1])):
                store.messages.append(current, NewMessage("user", "project.ALPHA excluded", timestamp=1800000000 + number))
    before = path.read_bytes()
    open_reader = persistence_assembly.open_persistence_reader
    with open_reader(path) as readonly:
        with pytest.raises(PermanentStoreError, match="readonly database"):
            readonly.messages.append(current, NewMessage("user", "WRITE_FORBIDDEN"))
        sessions_type = type(readonly.sessions)
        search_type = type(readonly.search)
    assert path.read_bytes() == before
    opened: list[Persistence] = []
    closed: list[Persistence] = []
    searched: list[int] = []
    get_session = sessions_type.get
    search = search_type.search_messages

    @contextmanager
    def observe_reader(target: str | Path) -> Iterator[Persistence]:
        with open_reader(target) as reader:
            assert target == path
            assert reader.read_only
            opened.append(reader)
            yield reader
        with pytest.raises(RuntimeError, match="used after close"):
            reader.sessions
        closed.append(reader)
        if case == "close-error":
            raise RuntimeError("private failure payload")

    def read_session(self: SessionRepository, sid: SessionId) -> SessionRecord | None:
        if case == "title-error" and sid == current:
            raise RuntimeError("private failure payload")
        return get_session(self, sid)

    def read_search(
        self: SessionSearch, query: str, *, role_filter: Sequence[str], limit: int,
        sort: SearchSort, fields: Collection[str],
    ) -> tuple[SearchHit, ...]:
        if case == "search-error":
            raise RuntimeError("private failure payload")
        rows = search(self, query, role_filter=role_filter, limit=limit, sort=sort, fields=fields)
        searched.append(len(rows))
        return rows

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", observe_reader)
    monkeypatch.setattr(sessions_type, "get", read_session)
    monkeypatch.setattr(search_type, "search_messages", read_search)
    config_mod._LOAD_CONFIG_CACHE = {}
    config_mod._RAW_CONFIG_CACHE = {}
    plugins_mod._reset_plugin_managers_for_tests()
    _install_retrieval_plugin(home)
    discover_plugins(force=True)
    if case == "redaction-error":
        history_module = next(module for name, module in sys.modules.items() if name.endswith(".history") and str(getattr(module, "__file__", "")).startswith(str(home)))
        def fail_redaction(*args, **kwargs):
            raise RuntimeError("private failure payload")
        monkeypatch.setattr(history_module, "redact_sensitive_text", fail_redaction)
    wire = _AuxiliaryWire([(200, '{"query":"resolved"}')])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request))
    history = [{"user": "project.ALPHA current choice", "assistant": "retain current decision"}] * 2 if case == "contextual" else []
    original = ("continue" if case == "early-secret" else "Please summarize the current project.ALPHA migration decisions in detail") + LONG
    outcome = _one_hook_result(invoke_hook(
        "expand_retrieval_query", session_id="current", turn_id=case, turn=1,
        user_message=original, authored_history=history, history_status="complete",
        is_first_turn=not history, platform="cli", parent_session_id="",
        session_title=title if case == "budget" else "",
    ))
    payload = json.loads(wire.calls[0]["body"]["messages"][-1]["content"])
    packet = payload["planning_evidence"]
    encoded = json.dumps(packet)
    assert all(secret not in encoded for secret in ("StoredSecret998877", "HitSecret998877", "ContextSecret998877", "private failure payload"))
    assert "CURRENT_FORBIDDEN" not in encoded and "FUTURE_FORBIDDEN" not in encoded
    assert opened and opened == closed
    assert path.read_bytes() == before
    assert outcome["query"] == "resolved"
    assert payload["current_intent"] == original
    assert payload["completed_history"] == history
    assert sum(searched) <= 60
    assert len(packet["hits"]) <= 3
    assert all(len(hit["messages"]) <= 3 for hit in packet["hits"])
    assert len(encoded) <= 25000
    assert all(len(json.dumps(hit)) <= 1500 for hit in packet["hits"])
    if case.startswith("sessions-"):
        assert len(packet["hits"]) == 3
    if case.startswith("candidates-"):
        assert sum(searched) == 60
        assert packet["status"] == "truncated"
    if case == "rewind":
        assert "REWOUND_FORBIDDEN" not in encoded
        assert "postponed" in encoded
    if case == "contextual":
        assert packet["hits"] == []
    if case == "inactive":
        assert packet["status"] == "empty"
        assert packet["hits"] == []
    if case == "budget":
        assert len(encoded) <= 25000
        assert all(len(json.dumps(hit)) <= 1500 for hit in packet["hits"])
        assert packet["status"] == "truncated"
    if case == "empty":
        assert packet["status"] == "empty"
    if case in {"title-error", "search-error", "close-error", "redaction-error"}:
        diagnostic = "history" if case == "search-error" else case.removesuffix("-error")
        assert f"{diagnostic}:RuntimeError" in packet["diagnostics"]
        assert "RuntimeError" in encoded


def test_local_history_without_database_is_unavailable_and_side_effect_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:

    home = tmp_path / "profiles" / "coder"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import config as config_mod, plugins as plugins_mod
    from hermes_cli.plugins import discover_plugins
    config_mod._LOAD_CONFIG_CACHE = {}
    config_mod._RAW_CONFIG_CACHE = {}
    plugins_mod._reset_plugin_managers_for_tests()
    _install_retrieval_plugin(home)
    discover_plugins(force=True)
    wire = _AuxiliaryWire([(200, '{"query":"resolved"}')])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request))
    before_files = set(home.iterdir())
    from hermes_cli.lifecycle import invoke_hook
    invoke_hook(
        "expand_retrieval_query", session_id="current", turn_id="missing", turn=1,
        user_message="What was project.ALPHA?" + LONG, authored_history=[], history_status="complete",
        is_first_turn=True, model="main", platform="cli", parent_session_id="",
    )
    payload = json.loads(wire.calls[0]["body"]["messages"][-1]["content"])
    assert payload["planning_evidence"]["status"] == "unavailable"
    assert set(home.iterdir()) == before_files
    assert not (home / "state.db").exists()


@pytest.mark.parametrize("status,expected", [
    ("complete", "expanded_first_turn"),
    ("unavailable", "expanded_history_unavailable"),
    ("after_compaction", "expanded_after_compaction"),
])
def test_expander_labels_empty_and_compacted_history(
    native_expander, monkeypatch: pytest.MonkeyPatch, status: str, expected: str,
) -> None:
    _home, invoke = native_expander
    wire = _AuxiliaryWire([(200, '{"query":"resolved"}')])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    assert _one_hook_result(invoke("original", status=status))["diagnostic"] == expected


def test_expander_skips_child_and_non_string_turns(native_expander) -> None:
    _home, invoke = native_expander
    assert invoke("original", parent="parent") == []
    assert invoke(42) == []


def test_expander_is_stateless_across_identity_calls(
    native_expander, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home, invoke = native_expander
    wire = _AuxiliaryWire([(200, '{"query":"first"}'), (200, '{"query":"second"}')])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    first = _one_hook_result(invoke("first original"))
    second = _one_hook_result(invoke("second original"))
    assert first["query"] == "first"
    assert second["query"] == "second"
    assert [call["host"] for call in wire.calls] == ["primary.invalid", "primary.invalid"]


def test_native_expander_dispatch_admits_one_expansion_per_turn(
    native_expander, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second concurrent TURN is admitted with its own identity and payload; a
    second dispatch for the SAME turn is refused with the explicit empty result.

    The dispatch gate keys on the call identity — ``turn_id`` for this hook — not on
    the callback alone, so the approved unit ("exactly one shared query per eligible
    human turn") is enforced per turn rather than per process.  A concurrent session's
    turn is owed its own query and must not be starved by the one in flight; the fork
    has never owned suppression policy, only ``_HOOK_TIMEOUT_BOUNDED_HOOKS``.
    """
    _home, _invoke = native_expander
    from hermes_cli import plugins

    manager = plugins._plugin_manager
    assert manager is not None

    release_transport = threading.Event()
    admitted = threading.Semaphore(0)
    results: dict[str, object] = {}
    finished: dict[str, threading.Event] = {}
    payloads: list[dict[str, object]] = []
    payload_lock = threading.Lock()

    def send(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert isinstance(body, dict)
        messages = body["messages"]
        assert isinstance(messages, list)
        request_message = messages[-1]
        assert isinstance(request_message, dict)
        payload = json.loads(request_message["content"])
        assert isinstance(payload, dict)
        with payload_lock:
            payloads.append(payload)
        admitted.release()
        assert release_transport.wait(timeout=10)
        original = payload["current_intent"]
        assert isinstance(original, str)
        return httpx.Response(200, request=request, json={
            "id": "fixture", "object": "chat.completion", "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": json.dumps({"query": "resolved " + original}),
            }, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)

    def run(name: str, session: str, turn_id: str, original: str, history: list[dict[str, str]]) -> None:
        try:
            results[name] = manager.invoke_hook(
                "expand_retrieval_query", session_id=session, turn_id=turn_id, turn=1,
                user_message=original, authored_history=history, history_status="complete",
                is_first_turn=False, model="main", platform="cli", parent_session_id="",
            )
        finally:
            finished[name].set()

    threads: dict[str, threading.Thread] = {}

    def start(name: str, session: str, turn_id: str, original: str, history: list[dict[str, str]]) -> None:
        finished[name] = threading.Event()
        thread = threading.Thread(
            target=run, args=(name, session, turn_id, original, history), name=f"dispatch-{name}")
        threads[name] = thread
        thread.start()

    one_history = [{"user": "history one", "assistant": "answer one"}]
    two_history = [{"user": "history two", "assistant": "answer two"}]
    try:
        start("first", "session-one", "turn-one", "one marker" + LONG, one_history)
        assert admitted.acquire(timeout=5)
        # Still in flight, different turn: admitted, not suppressed.
        start("second", "session-two", "turn-two", "two marker" + LONG, two_history)
        assert admitted.acquire(timeout=5)
        # Still in flight, SAME turn: refused without reaching the transport.
        start("duplicate", "session-one", "turn-one", "one marker" + LONG, one_history)
        assert finished["duplicate"].wait(timeout=5)
        assert results["duplicate"] == []
    finally:
        release_transport.set()
        for thread in threads.values():
            thread.join(timeout=5)
    # One worker per admitted dispatch and no leaked thread: the refused duplicate
    # never started an expansion, so the transport saw exactly the two turns.
    assert [name for name, thread in threads.items() if thread.is_alive()] == []
    assert len(payloads) == 2
    by_intent = {str(payload["current_intent"]): payload for payload in payloads}
    assert set(by_intent) == {"one marker" + LONG, "two marker" + LONG}
    # Payload non-contamination: each admitted turn carried its own history, which the
    # old single-payload assertion could not express.
    assert {key: by_intent["one marker" + LONG][key] for key in ("completed_history", "history_status")} == {
        "completed_history": one_history,
        "history_status": "complete",
    }
    assert {key: by_intent["two marker" + LONG][key] for key in ("completed_history", "history_status")} == {
        "completed_history": two_history,
        "history_status": "complete",
    }
    assert _one_hook_result(results["first"]) == {
        "session_id": "session-one",
        "turn_id": "turn-one",
        "query": "resolved one marker" + LONG,
        "diagnostic": "expanded",
    }
    assert _one_hook_result(results["second"]) == {
        "session_id": "session-two",
        "turn_id": "turn-two",
        "query": "resolved two marker" + LONG,
        "diagnostic": "expanded",
    }


def test_expander_exhausted_providers_preserve_original_error(
    native_expander, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home, invoke = native_expander
    wire = _AuxiliaryWire([httpx.ConnectError("primary unavailable"), httpx.ConnectError("fallback unavailable")])
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda transport, request: wire.send(transport, request)
    )
    result = _one_hook_result(invoke("original"))
    assert result["query"] == "original"
    assert result["diagnostic"].startswith("expansion_failed:")
    assert result["diagnostic"] != "expanded"
    assert [call["host"] for call in wire.calls] == ["primary.invalid", "fallback.invalid"]


def test_native_shared_metrics_observer_expands_without_plugin_consumers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The opted-in first-party observer is an eligible lifecycle consumer."""
    from agent import auxiliary_client, relay_runtime
    from agent.memory_manager import MemoryManager
    from hermes_cli import config as config_mod
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.observability import relay_shared_metrics
    from hermes_cli.plugins import discover_plugins

    home = tmp_path / "hermes"
    _install_retrieval_plugin(home)
    with (home / "config.yaml").open("a") as config:
        config.write(
            "telemetry:\n  shared_metrics:\n    enabled: true\n    send: false\n"
        )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    plugins_mod._reset_plugin_managers_for_tests()
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()
    auxiliary_client.shutdown_cached_clients()
    auxiliary = _AuxiliaryWire([(200, '{"query":"observer resolution"}')])
    telemetry_requests: list[httpx.Request] = []

    def wire(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.host == "primary.invalid":
            return auxiliary.send(transport, request)
        telemetry_requests.append(request)
        raise AssertionError(f"unexpected outbound request: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", wire)
    try:
        discover_plugins(force=True)
        assert relay_shared_metrics.handles_hook("pre_llm_call")
        agent = _chain_agent(MemoryManager(), [])
        context = _run_chain(agent)
        assert len(auxiliary.calls) == 1
        assert telemetry_requests == []
        assert context.plugin_user_context == ""
        assert context.ext_prefetch_cache == ""
    finally:
        auxiliary_client.shutdown_cached_clients()
        relay_shared_metrics._reset_for_tests()
        relay_runtime._reset_for_tests()
        plugins_mod._reset_plugin_managers_for_tests()
