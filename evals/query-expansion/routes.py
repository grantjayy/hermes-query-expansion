"""Pinned OpenAI-compatible routes: config, wire parsing, usage normalization and spend."""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Protocol, TypeAlias, TypeVar, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from fixtures import JsonValue, Message, as_json, expect_object

Clock: TypeAlias = Callable[[], float]
CostStatus: TypeAlias = Literal[
    "offline_no_charge",
    "measured_provider",
    "estimated_from_usage",
    "unknown_conservative_charge",
    "not_attempted",
]

# Keys that would change which model or upstream answers, or how the harness reads the stream.
# OpenRouter-style "models"/"route" enable provider-side fallback, which the plan forbids.
FORBIDDEN_EXTRA_BODY = frozenset(
    {"model", "models", "route", "messages", "stream", "stream_options"}
)
RESERVED_ROUTE_NAMES = frozenset({"none", "fixture", "native"})
READ_SIZE = 4096


class RouteConfigError(ValueError):
    """Invalid route configuration."""


class RouteError(Exception):
    """A provider call failed. Only the kind is kept: provider bodies may echo credentials."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


class Response(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


class ResponseContext(Protocol):
    def __enter__(self) -> Response: ...
    def __exit__(self, *exc: object) -> object: ...


Opener: TypeAlias = Callable[[Request, float], ResponseContext]


def default_opener(request: Request, timeout: float) -> ResponseContext:
    return cast(ResponseContext, urlopen(request, timeout=timeout))


@dataclass(frozen=True)
class Pricing:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


@dataclass(frozen=True)
class Route:
    name: str
    provider: str
    model: str
    base_url: str
    streaming: bool
    timeout_seconds: float
    key_env: str | None
    extra_body: Mapping[str, JsonValue]
    pricing: Pricing | None
    # Provider-enforced hard limits, never sent. The reservation prices every attempt at these
    # bounds because no local count proves how many prompt tokens a provider will bill.
    input_token_bound: int | None
    # Maximum completion tokens, reasoning included.
    output_token_bound: int | None
    # Caller's citation for both bounds (for example the provider documentation). The harness cannot
    # verify provider limits, so a route without one is refused rather than trusted.
    bounds_provenance: str | None
    reservation_usd: float
    retries: int


ROUTE_FIELDS = frozenset(
    {
        "name",
        "provider",
        "model",
        "base_url",
        "streaming",
        "timeout_seconds",
        "pricing",
        "input_token_bound",
        "output_token_bound",
        "bounds_provenance",
        "reservation_usd",
    }
)


def _nonnegative(value: object, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise RouteConfigError(f"{where} must be a finite non-negative number")
    return float(value)


def _bound(value: object, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RouteConfigError(f"{where} must be a positive integer or null")
    return value


def _route_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RouteConfigError(f"{where} must be non-empty text")
    return value


def parse_route(raw: object) -> Route:
    try:
        item = expect_object(
            raw, "route", ROUTE_FIELDS, frozenset({"key_env", "extra_body", "retries"})
        )
    except ValueError as exc:
        raise RouteConfigError(str(exc)) from exc
    name = _route_text(item["name"], "route name")
    where = f"route {name}"
    if name in RESERVED_ROUTE_NAMES:
        raise RouteConfigError(f"{where}: name is reserved for non-HTTP rows")
    base_url = _route_text(item["base_url"], f"{where}.base_url")
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise RouteConfigError(f"{where}.base_url must be an absolute http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise RouteConfigError(
            f"{where}.base_url must not contain userinfo; use key_env"
        )
    streaming = item["streaming"]
    if not isinstance(streaming, bool):
        raise RouteConfigError(f"{where}.streaming must be a boolean")
    timeout = _nonnegative(item["timeout_seconds"], f"{where}.timeout_seconds")
    if timeout == 0:
        raise RouteConfigError(f"{where}.timeout_seconds must be positive")
    key_env = item.get("key_env")
    if key_env is not None:
        key_env = _route_text(key_env, f"{where}.key_env")
    extra_raw = item.get("extra_body", {})
    if not isinstance(extra_raw, dict):
        raise RouteConfigError(f"{where}.extra_body must be an object")
    extra = cast(dict[str, JsonValue], as_json(extra_raw, f"{where}.extra_body"))
    overridden = sorted(FORBIDDEN_EXTRA_BODY & extra.keys())
    if overridden:
        raise RouteConfigError(
            f"{where}: extra_body may not set {', '.join(overridden)}"
        )
    pricing_raw = item["pricing"]
    pricing = None
    if pricing_raw is not None:
        try:
            fields = expect_object(
                pricing_raw,
                f"{where}.pricing",
                frozenset(
                    {
                        "input_per_million",
                        "cached_input_per_million",
                        "output_per_million",
                    }
                ),
            )
        except ValueError as exc:
            raise RouteConfigError(str(exc)) from exc
        pricing = Pricing(
            _nonnegative(
                fields["input_per_million"], f"{where}.pricing.input_per_million"
            ),
            _nonnegative(
                fields["cached_input_per_million"],
                f"{where}.pricing.cached_input_per_million",
            ),
            _nonnegative(
                fields["output_per_million"], f"{where}.pricing.output_per_million"
            ),
        )
    provenance = item["bounds_provenance"]
    if provenance is not None:
        provenance = _route_text(provenance, f"{where}.bounds_provenance")
    retries = item.get("retries", 0)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise RouteConfigError(f"{where}.retries must be a non-negative integer")
    return Route(
        name=name,
        provider=_route_text(item["provider"], f"{where}.provider"),
        model=_route_text(item["model"], f"{where}.model"),
        base_url=base_url,
        streaming=streaming,
        timeout_seconds=timeout,
        key_env=key_env,
        extra_body=extra,
        pricing=pricing,
        input_token_bound=_bound(
            item["input_token_bound"], f"{where}.input_token_bound"
        ),
        output_token_bound=_bound(
            item["output_token_bound"], f"{where}.output_token_bound"
        ),
        bounds_provenance=provenance,
        reservation_usd=_nonnegative(
            item["reservation_usd"], f"{where}.reservation_usd"
        ),
        retries=retries,
    )


def parse_routes(raw: object) -> dict[str, Route]:
    if not isinstance(raw, list):
        raise RouteConfigError("routes must be a list")
    result: dict[str, Route] = {}
    for item in cast(list[object], raw):
        route = parse_route(item)
        if route.name in result:
            raise RouteConfigError(f"duplicate route {route.name}")
        result[route.name] = route
    return result


@dataclass(frozen=True)
class Usage:
    """Provider totals. prompt_total includes prompt_cached; completion_total includes completion_reasoning."""

    prompt_total: int | None
    prompt_cached: int | None
    completion_total: int | None
    completion_reasoning: int | None
    provider_cost_usd: float | None

    def plus(self, other: "Usage") -> "Usage":
        NumberT = TypeVar("NumberT", int, float)

        def add(left: NumberT | None, right: NumberT | None) -> NumberT | None:
            return None if left is None or right is None else left + right

        return Usage(
            add(self.prompt_total, other.prompt_total),
            add(self.prompt_cached, other.prompt_cached),
            add(self.completion_total, other.completion_total),
            add(self.completion_reasoning, other.completion_reasoning),
            add(self.provider_cost_usd, other.provider_cost_usd),
        )

    def as_json(self) -> dict[str, JsonValue]:
        return {
            "prompt_total": self.prompt_total,
            "prompt_cached": self.prompt_cached,
            "completion_total": self.completion_total,
            "completion_reasoning": self.completion_reasoning,
            "provider_cost_usd": self.provider_cost_usd,
        }


UNKNOWN_USAGE = Usage(None, None, None, None, None)


def _count(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RouteError("invalid_usage")
    return value


def _details(raw: Mapping[str, object], name: str, key: str) -> int | None:
    details = raw.get(name)
    if details is None:
        return None
    if not isinstance(details, dict):
        raise RouteError("invalid_usage")
    return _count(cast(dict[str, object], details).get(key))


def normalize_usage(raw: object) -> Usage | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise RouteError("invalid_usage")
    fields = cast(dict[str, object], raw)
    prompt = _count(fields.get("prompt_tokens"))
    cached = _details(fields, "prompt_tokens_details", "cached_tokens")
    if cached is None:
        cached = _count(fields.get("prompt_cache_hit_tokens"))
    completion = _count(fields.get("completion_tokens"))
    reasoning = _details(fields, "completion_tokens_details", "reasoning_tokens")
    cost_raw = fields.get("cost")
    cost = None
    if cost_raw is not None:
        if (
            isinstance(cost_raw, bool)
            or not isinstance(cost_raw, (int, float))
            or not math.isfinite(cost_raw)
            or cost_raw < 0
        ):
            raise RouteError("invalid_usage")
        cost = float(cost_raw)
    if prompt is not None and cached is not None and cached > prompt:
        raise RouteError("invalid_usage")
    if completion is not None and reasoning is not None and reasoning > completion:
        raise RouteError("invalid_usage")
    return Usage(prompt, cached, completion, reasoning, cost)


def validate_usage(usage: object) -> Usage | None:
    """Validate an already-normalized usage object at every transport boundary."""
    if usage is None:
        return None
    if not isinstance(usage, Usage):
        raise RouteError("invalid_usage")
    for value in (
        usage.prompt_total,
        usage.prompt_cached,
        usage.completion_total,
        usage.completion_reasoning,
    ):
        _count(value)
    cost = usage.provider_cost_usd
    if cost is not None and (
        isinstance(cost, bool)
        or not isinstance(cost, (int, float))
        or not math.isfinite(cost)
        or cost < 0
    ):
        raise RouteError("invalid_usage")
    if (
        usage.prompt_total is not None
        and usage.prompt_cached is not None
        and usage.prompt_cached > usage.prompt_total
    ) or (
        usage.completion_total is not None
        and usage.completion_reasoning is not None
        and usage.completion_reasoning > usage.completion_total
    ):
        raise RouteError("invalid_usage")
    return usage


def _exact(value: float) -> Fraction:
    return Fraction(value)


def usage_cost(
    pricing: Pricing, usage: Usage | None
) -> tuple[CostStatus, Fraction | None]:
    """Exact cost of one call. Unknown totals return no amount; the caller must keep the reservation."""
    if usage is not None and usage.provider_cost_usd is not None:
        return "measured_provider", _exact(usage.provider_cost_usd)
    if usage is None or usage.prompt_total is None or usage.completion_total is None:
        return "unknown_conservative_charge", None
    if usage.prompt_cached is None:
        prompt = usage.prompt_total * max(
            _exact(pricing.input_per_million), _exact(pricing.cached_input_per_million)
        )
    else:
        uncached = usage.prompt_total - usage.prompt_cached
        prompt = uncached * _exact(
            pricing.input_per_million
        ) + usage.prompt_cached * _exact(pricing.cached_input_per_million)
    return "estimated_from_usage", (
        prompt + usage.completion_total * _exact(pricing.output_per_million)
    ) / 1_000_000


def attempt_ceiling_fraction(route: Route) -> Fraction:
    """Worst-case billed cost of one attempt: the provider's hard input and output bounds, uncached."""
    if (
        route.pricing is None
        or route.input_token_bound is None
        or route.output_token_bound is None
    ):
        raise RouteConfigError(f"route {route.name} has no safe cost ceiling")
    worst_input = max(
        _exact(route.pricing.input_per_million),
        _exact(route.pricing.cached_input_per_million),
    )
    return (
        route.input_token_bound * worst_input
        + route.output_token_bound * _exact(route.pricing.output_per_million)
    ) / 1_000_000


def attempt_ceiling_usd(route: Route) -> float:
    return float(attempt_ceiling_fraction(route))


def preflight_reasons(
    route: Route, calls: int, paid_enabled: bool, environ: Mapping[str, str]
) -> tuple[list[str], Fraction]:
    """Every reason this route may not open a connection, plus the reservation it would need."""
    reasons: list[str] = []
    if not paid_enabled:
        reasons.append("paid_network_disabled")
    if route.pricing is None:
        reasons.append("pricing_unknown")
    if route.input_token_bound is None:
        reasons.append("input_bound_unknown")
    if route.output_token_bound is None:
        reasons.append("output_bound_unknown")
    if route.bounds_provenance is None:
        reasons.append("bounds_provenance_unknown")
    if route.key_env is not None and not environ.get(route.key_env):
        reasons.append("credential_missing")
    needed = Fraction(0)
    if route.reservation_usd <= 0:
        reasons.append("reservation_not_positive")
    if (
        route.pricing is not None
        and route.input_token_bound is not None
        and route.output_token_bound is not None
    ):
        needed = attempt_ceiling_fraction(route) * calls * (route.retries + 1)
        if route.reservation_usd > 0 and needed > _exact(route.reservation_usd):
            reasons.append("reservation_insufficient")
    return reasons, needed


@dataclass
class SpendLedger:
    """Exact running charge for one route. Unknown calls keep their full attempt ceiling."""

    route: str
    reserved: Fraction
    charged: Fraction = Fraction(0)
    attempts: int = 0
    unknown_charges: int = 0
    stop_reason: str | None = None

    def charge(self, amount: Fraction, unknown: bool) -> None:
        self.attempts += 1
        self.charged += amount
        if unknown:
            self.unknown_charges += 1
            self.stop_reason = self.stop_reason or "accounting_unknown_stop"
        if self.charged > self.reserved:
            self.stop_reason = self.stop_reason or "usage_exceeds_reservation"

    def as_json(self) -> dict[str, JsonValue]:
        return {
            "reserved_usd": float(self.reserved),
            "charged_usd": float(self.charged),
            "attempts": self.attempts,
            "unknown_charges": self.unknown_charges,
            "stopped": self.stop_reason is not None,
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True)
class Timing:
    """Seconds since the request started, from the injected monotonic clock. Null when not observable."""

    first_event_s: float | None
    first_reasoning_s: float | None
    first_content_s: float | None
    response_s: float | None


@dataclass(frozen=True)
class ProviderEvidence:
    """Identity claims from the response body only; never inferred and never from transport headers."""

    response_model: str | None
    response_provider: str | None
    system_fingerprint: str | None
    finish_reason: str | None

    def as_json(self) -> dict[str, JsonValue]:
        return {
            "response_model": self.response_model,
            "response_provider": self.response_provider,
            "system_fingerprint": self.system_fingerprint,
            "finish_reason": self.finish_reason,
        }


@dataclass(frozen=True)
class Completion:
    content: str
    reasoning: str
    usage: Usage | None
    timing: Timing
    evidence: ProviderEvidence


def _optional_text(value: object, kind: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RouteError(kind)
    return value


class _Evidence:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.values: dict[str, str | None] = {
            "model": None,
            "provider": None,
            "system_fingerprint": None,
            "finish_reason": None,
        }

    def observe(
        self, fields: Mapping[str, object], choice: Mapping[str, object] | None
    ) -> None:
        for key in ("model", "provider", "system_fingerprint"):
            value = _optional_text(fields.get(key), self.kind)
            if value is not None:
                self.values[key] = value
        if choice is not None:
            reason = _optional_text(choice.get("finish_reason"), self.kind)
            if reason is not None:
                self.values["finish_reason"] = reason

    def freeze(self) -> ProviderEvidence:
        return ProviderEvidence(
            self.values["model"],
            self.values["provider"],
            self.values["system_fingerprint"],
            self.values["finish_reason"],
        )


def _object(value: object, kind: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise RouteError(kind)
    return cast(dict[str, object], value)


def _first_choice(fields: Mapping[str, object], kind: str) -> dict[str, object] | None:
    choices = fields.get("choices", [])
    if not isinstance(choices, list):
        raise RouteError(kind)
    items = cast(list[object], choices)
    return _object(items[0], kind) if items else None


def _reasoning(fields: Mapping[str, object], kind: str) -> str:
    for key in ("reasoning_content", "reasoning"):
        value = _optional_text(fields.get(key), kind)
        if value:
            return value
    return ""


def parse_sse(response: Response, clock: Clock, started: float) -> Completion:
    """Parse an OpenAI-compatible event stream that must end with [DONE].

    Lines end at LF with an optional preceding CR; a lone CR terminator is not supported.
    """
    kind = "malformed_stream"
    content: list[str] = []
    reasoning: list[str] = []
    usage_raw: object = None
    first_event: float | None = None
    first_reasoning: float | None = None
    first_content: float | None = None
    evidence = _Evidence(kind)
    buffer = b""
    data: list[bytes] = []

    def dispatch() -> bool:
        nonlocal usage_raw, first_event, first_reasoning, first_content
        payload = b"\n".join(data)
        data.clear()
        if payload == b"[DONE]":
            return True
        try:
            decoded: object = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RouteError(kind) from exc
        fields = _object(decoded, kind)
        if "error" in fields:
            raise RouteError("provider_error")
        now = clock() - started
        first_event = now if first_event is None else first_event
        choice = _first_choice(fields, kind)
        evidence.observe(fields, choice)
        if choice is not None:
            delta = _object(choice.get("delta", {}), kind)
            thought = _reasoning(delta, kind)
            if thought:
                first_reasoning = now if first_reasoning is None else first_reasoning
                reasoning.append(thought)
            text = _optional_text(delta.get("content"), kind)
            if text:
                first_content = now if first_content is None else first_content
                content.append(text)
        if fields.get("usage") is not None:
            usage_raw = fields["usage"]
        return False

    while True:
        chunk = response.read(READ_SIZE)
        if not chunk:
            raise RouteError("stream_incomplete")
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            line = line.removesuffix(b"\r")
            if not line:
                if data and dispatch():
                    timing = Timing(
                        first_event, first_reasoning, first_content, clock() - started
                    )
                    return Completion(
                        "".join(content),
                        "".join(reasoning),
                        normalize_usage(usage_raw),
                        timing,
                        evidence.freeze(),
                    )
                continue
            if line.startswith(b":"):
                continue
            name, _, value = line.partition(b":")
            if name == b"data":
                data.append(value.removeprefix(b" "))


def parse_nonstream(response: Response, clock: Clock, started: float) -> Completion:
    kind = "malformed_response"
    body = response.read()
    try:
        decoded: object = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RouteError(kind) from exc
    fields = _object(decoded, kind)
    if "error" in fields:
        raise RouteError("provider_error")
    choice = _first_choice(fields, kind)
    if choice is None:
        raise RouteError(kind)
    message = _object(choice.get("message"), kind)
    evidence = _Evidence(kind)
    evidence.observe(fields, choice)
    text = _optional_text(message.get("content"), kind) or ""
    timing = Timing(None, None, None, clock() - started)
    return Completion(
        text,
        _reasoning(message, kind),
        normalize_usage(fields.get("usage")),
        timing,
        evidence.freeze(),
    )


def build_request(
    route: Route, messages: Sequence[Message], api_key: str | None
) -> Request:
    payload: dict[str, JsonValue] = dict(route.extra_body)
    payload.update(
        {
            "model": route.model,
            "messages": [message.as_dict() for message in messages],
            "stream": route.streaming,
        }
    )
    if route.streaming:
        payload["stream_options"] = {"include_usage": True}
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if route.streaming else "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return Request(
        route.base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )


def call_route(
    route: Route,
    messages: Sequence[Message],
    api_key: str | None,
    opener: Opener,
    clock: Clock,
) -> Completion:
    request = build_request(route, messages, api_key)
    started = clock()
    try:
        with opener(request, route.timeout_seconds) as response:
            if route.streaming:
                return parse_sse(response, clock, started)
            return parse_nonstream(response, clock, started)
    except HTTPError as exc:
        exc.close()
        raise RouteError(f"http_{exc.code}") from None
    except TimeoutError:
        raise RouteError("timeout") from None
    except URLError as exc:
        raise RouteError(
            "timeout" if isinstance(exc.reason, TimeoutError) else "connection"
        ) from None
    except OSError:
        raise RouteError("connection") from None
