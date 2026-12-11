"""Evaluation arms and the caller-code boundary: imported builders, parsers, rankers and native adapters."""

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, TypeAlias, cast

from fixtures import Case, JsonValue, Message, expect_object
from routes import Route, Timing, Usage

Builder: TypeAlias = Callable[[str, list[dict[str, str]], str, JsonValue], object]
Parser: TypeAlias = Callable[[str], object]
Ranker: TypeAlias = Callable[[str, Case], object]


class ConfigError(ValueError):
    """Invalid arm or retrieval configuration."""


class RewriteError(Exception):
    """Caller code failed for one case. Only the error class is kept, never its message."""

    def __init__(self, error_class: str) -> None:
        super().__init__(error_class)
        self.error_class = error_class


@dataclass(frozen=True)
class NativeResult:
    """What a caller-supplied native adapter must return.

    usage and timing are None when the adapter cannot observe them; that is reported as unknown.
    provenance names the production path that produced the text, so direct HTTP is never mislabeled native.
    """

    content: str
    usage: Usage | None
    timing: Timing | None
    provenance: str
    response_model: str | None = None


class NativeAdapter(Protocol):
    def __call__(
        self, messages: tuple[Message, ...], case: Case, route: Route, /
    ) -> NativeResult: ...


@dataclass(frozen=True)
class OriginalArm:
    name: str


@dataclass(frozen=True)
class HttpTransport:
    route: Route


@dataclass(frozen=True)
class FixtureTransport:
    responses: Mapping[str, str]


@dataclass(frozen=True)
class NativeTransport:
    adapter: NativeAdapter | None
    route: Route | None = None


Transport: TypeAlias = HttpTransport | FixtureTransport | NativeTransport


@dataclass(frozen=True)
class RewriteArm:
    name: str
    builder: Builder
    parser: Parser
    transport: Transport
    fallback_original: bool


Arm: TypeAlias = OriginalArm | RewriteArm


def resolve_callable(reference: object, where: str) -> Callable[..., object]:
    if not isinstance(reference, str) or reference.count(":") != 1:
        raise ConfigError(f"{where} must be 'module:function'")
    module_name, name = reference.split(":")
    try:
        value: object = getattr(importlib.import_module(module_name), name)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(
            f"{where} cannot import {reference}: {type(exc).__name__}"
        ) from exc
    if not callable(value):
        raise ConfigError(f"{where} {reference} is not callable")
    return cast(Callable[..., object], value)


def build_messages(builder: Builder, case: Case) -> tuple[Message, ...]:
    history = [turn.as_dict() for turn in case.authored_history]
    try:
        raw = builder(
            case.current_message, history, case.history_status, case.planning_evidence
        )
    except Exception as exc:
        raise RewriteError(type(exc).__name__) from exc
    if not isinstance(raw, list) or not raw:
        raise RewriteError("InvalidBuilderResult")
    messages: list[Message] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            raise RewriteError("InvalidBuilderResult")
        fields = cast(dict[str, object], item)
        role, content = fields.get("role"), fields.get("content")
        if (
            set(fields) != {"role", "content"}
            or not isinstance(role, str)
            or not isinstance(content, str)
        ):
            raise RewriteError("InvalidBuilderResult")
        messages.append(Message(role, content))
    return tuple(messages)


def parse_query(parser: Parser, text: str) -> str:
    try:
        query = parser(text)
    except Exception as exc:
        raise RewriteError(type(exc).__name__) from exc
    if not isinstance(query, str) or not query.strip():
        raise RewriteError("InvalidParserResult")
    return query


def rank(ranker: Ranker, query: str, case: Case, where: str) -> tuple[str, ...]:
    """Ranker failures are caller-code bugs, not per-case outcomes, so they stop the run."""
    ranked = ranker(query, case)
    if not isinstance(ranked, (list, tuple)):
        raise ConfigError(f"{where} ranker must return a list of ids")
    items = cast(list[object] | tuple[object, ...], ranked)
    if any(not isinstance(item, str) or not item for item in items):
        raise ConfigError(f"{where} ranker must return non-empty string ids")
    ids = tuple(cast(list[str] | tuple[str, ...], items))
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{where} ranker returned duplicate ids")
    return ids


def _transport(raw: object, where: str, routes: Mapping[str, Route]) -> Transport:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}.transport must be an object")
    kind = cast(dict[str, object], raw).get("kind")
    if kind == "http":
        fields = expect_object(raw, f"{where}.transport", frozenset({"kind", "route"}))
        name = fields["route"]
        if not isinstance(name, str) or name not in routes:
            raise ConfigError(f"{where}: unknown route {name}")
        return HttpTransport(routes[name])
    if kind == "fixture":
        fields = expect_object(
            raw, f"{where}.transport", frozenset({"kind", "responses"})
        )
        responses = fields["responses"]
        if not isinstance(responses, dict) or any(
            not isinstance(value, str)
            for value in cast(dict[str, object], responses).values()
        ):
            raise ConfigError(
                f"{where}.transport.responses must map case_id to response text"
            )
        return FixtureTransport(dict(cast(dict[str, str], responses)))
    if kind == "native":
        fields = expect_object(
            raw,
            f"{where}.transport",
            frozenset({"kind"}),
            frozenset({"adapter", "route"}),
        )
        reference = fields.get("adapter")
        adapter = (
            None
            if reference is None
            else cast(
                NativeAdapter, resolve_callable(reference, f"{where}.transport.adapter")
            )
        )
        route_name = fields.get("route")
        if route_name is not None and (
            not isinstance(route_name, str) or route_name not in routes
        ):
            raise ConfigError(f"{where}: unknown route {route_name}")
        return NativeTransport(
            adapter, None if route_name is None else routes[route_name]
        )
    raise ConfigError(f"{where}.transport.kind must be http, fixture or native")


def parse_arm(raw: object, routes: Mapping[str, Route]) -> Arm:
    if not isinstance(raw, dict):
        raise ConfigError("arm must be an object")
    kind = cast(dict[str, object], raw).get("kind")
    if kind == "original":
        fields = expect_object(raw, "arm", frozenset({"name", "kind"}))
        name = fields["name"]
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("arm name must be non-empty text")
        return OriginalArm(name)
    if kind != "rewrite":
        raise ConfigError("arm kind must be original or rewrite")
    fields = expect_object(
        raw,
        "arm",
        frozenset({"name", "kind", "builder", "parser", "transport"}),
        frozenset({"fallback_original"}),
    )
    name = fields["name"]
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("arm name must be non-empty text")
    where = f"arm {name}"
    fallback = fields.get("fallback_original", False)
    if not isinstance(fallback, bool):
        raise ConfigError(f"{where}.fallback_original must be a boolean")
    return RewriteArm(
        name=name,
        builder=cast(Builder, resolve_callable(fields["builder"], f"{where}.builder")),
        parser=cast(Parser, resolve_callable(fields["parser"], f"{where}.parser")),
        transport=_transport(fields["transport"], where, routes),
        fallback_original=fallback,
    )
