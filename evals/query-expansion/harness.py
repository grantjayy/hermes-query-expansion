"""Portable offline query expansion harness: validate cases, run arms, report grouped metrics."""

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TypeAlias, cast

from fixtures import (
    Case,
    FixtureError,
    JsonValue,
    Message,
    TemporalBoundaries,
    expect_object,
    load_cases,
)
from metrics import ROW_SCHEMA, ReportError, build_report, must_keep, score_ranked
from rewriters import (
    Arm,
    ConfigError,
    FixtureTransport,
    HttpTransport,
    NativeTransport,
    OriginalArm,
    Ranker,
    RewriteArm,
    RewriteError,
    build_messages,
    parse_arm,
    parse_query,
    rank,
    resolve_callable,
)
from routes import (
    UNKNOWN_USAGE,
    Clock,
    CostStatus,
    Opener,
    ProviderEvidence,
    Route,
    RouteConfigError,
    RouteError,
    SpendLedger,
    Timing,
    Usage,
    attempt_ceiling_fraction,
    call_route,
    default_opener,
    parse_routes,
    preflight_reasons,
    usage_cost,
    validate_usage,
)
from rewriters import NativeResult

HARNESS_DIR = Path(__file__).resolve().parent
FAILURE_STATUSES = frozenset({"parse_failure", "transport_failure", "builder_failure"})
REDACTED = "[REDACTED]"


@dataclass(frozen=True)
class Config:
    arms: tuple[Arm, ...]
    routes: Mapping[str, Route]
    documents: Ranker | None
    skills: Ranker | None


@dataclass(frozen=True)
class Outcome:
    status: str
    query: str | None
    error: str | None
    attempts: int
    cost_status: CostStatus
    cost_usd: float | None
    usage: Usage | None = None
    timing: Timing | None = None
    valid_query_s: float | None = None
    evidence: ProviderEvidence | None = None
    messages: tuple[Message, ...] | None = None
    response_content: str | None = None
    response_reasoning: str | None = None


@dataclass(frozen=True)
class Runtime:
    opener: Opener
    clock: Clock
    environ: Mapping[str, str]
    retain_payloads: bool
    secrets: tuple[str, ...]


def outside_source(path: Path) -> Path:
    resolved = path.resolve()
    if resolved == HARNESS_DIR or HARNESS_DIR in resolved.parents:
        raise ConfigError(f"{path} must be outside the harness source {HARNESS_DIR}")
    return resolved


@contextlib.contextmanager
def import_paths(paths: Sequence[str]) -> Iterator[None]:
    """Caller modules load through the ordinary Python path, only for the duration of one command."""
    added = [path for path in paths if path not in sys.path]
    sys.path[:0] = added
    try:
        yield
    finally:
        for path in added:
            sys.path.remove(path)


def read_config(path: Path) -> tuple[Mapping[str, object], list[str]]:
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config {path} is not valid JSON") from exc
    fields = expect_object(
        raw,
        "config",
        frozenset({"arms"}),
        frozenset({"import_paths", "routes", "retrieval"}),
    )
    paths_raw = fields.get("import_paths", [])
    if not isinstance(paths_raw, list) or any(
        not isinstance(item, str) or not item for item in cast(list[object], paths_raw)
    ):
        raise ConfigError("config.import_paths must be a list of directories")
    base = path.resolve().parent
    return fields, [str((base / item).resolve()) for item in cast(list[str], paths_raw)]


def parse_config(fields: Mapping[str, object], cases: Sequence[Case]) -> Config:
    routes = parse_routes(fields.get("routes", []))
    arms_raw = fields["arms"]
    if not isinstance(arms_raw, list) or not arms_raw:
        raise ConfigError("config.arms must be a non-empty list")
    arms = tuple(parse_arm(item, routes) for item in cast(list[object], arms_raw))
    names = [arm.name for arm in arms]
    if len(set(names)) != len(names):
        raise ConfigError("arm names must be unique")
    case_ids = {case.case_id for case in cases}
    for arm in arms:
        if isinstance(arm, RewriteArm) and isinstance(arm.transport, FixtureTransport):
            for case in cases:
                if case.case_id not in arm.transport.responses:
                    raise ConfigError(
                        f"arm {arm.name}: fixture response missing for case {case.case_id}"
                    )
            unknown = sorted(set(arm.transport.responses) - case_ids)
            if unknown:
                raise ConfigError(
                    f"arm {arm.name}: fixture response for unknown case {unknown[0]}"
                )
    retrieval = expect_object(
        fields.get("retrieval", {}),
        "config.retrieval",
        frozenset(),
        frozenset({"documents", "skills"}),
    )
    documents, skills = retrieval.get("documents"), retrieval.get("skills")
    return Config(
        arms=arms,
        routes=routes,
        documents=None
        if documents is None
        else cast(Ranker, resolve_callable(documents, "retrieval.documents")),
        skills=None
        if skills is None
        else cast(Ranker, resolve_callable(skills, "retrieval.skills")),
    )


Plan: TypeAlias = dict[tuple[str, str], tuple[Message, ...] | RewriteError]


def plan_messages(config: Config, cases: Sequence[Case]) -> Plan:
    """Build every prompt before any network so the reservation counts every call that will be made."""
    plan: Plan = {}
    for arm in config.arms:
        if not isinstance(arm, RewriteArm):
            continue
        for case in cases:
            try:
                plan[(arm.name, case.case_id)] = build_messages(arm.builder, case)
            except RewriteError as exc:
                plan[(arm.name, case.case_id)] = exc
    return plan


def preflight(
    config: Config, plan: Plan, paid_enabled: bool, environ: Mapping[str, str]
) -> tuple[list[dict[str, JsonValue]], dict[str, SpendLedger]]:
    refusals: list[dict[str, JsonValue]] = []
    route_calls: dict[str, int] = {}
    route_arms: dict[str, list[str]] = {}
    for arm in config.arms:
        if not isinstance(arm, RewriteArm):
            continue
        if isinstance(arm.transport, NativeTransport):
            from native_hermes import adapter, require_loopback

            if arm.transport.adapter is adapter:
                reason = None
                if paid_enabled:
                    reason = "native_paid_mode_unaccounted"
                elif arm.transport.route is None:
                    reason = "native_route_missing"
                else:
                    try:
                        require_loopback(arm.transport.route.base_url)
                    except ValueError:
                        reason = "native_nonloopback_refused"
                if reason:
                    refusals.append(
                        {"arm": arm.name, "route": "native", "reason": reason}
                    )
                continue
            reason = "native_unavailable" if arm.transport.adapter is None else None
            if arm.transport.route is None:
                reason = reason or "native_execution_unaccounted"
            if reason is not None:
                refusals.append({"arm": arm.name, "route": "native", "reason": reason})
            else:
                assert arm.transport.route is not None
                name = arm.transport.route.name
                route_arms.setdefault(name, []).append(arm.name)
                route_calls[name] = route_calls.get(name, 0) + sum(
                    1
                    for (arm_name, _case_id), planned in plan.items()
                    if arm_name == arm.name and not isinstance(planned, RewriteError)
                )
        elif isinstance(arm.transport, HttpTransport):
            name = arm.transport.route.name
            route_arms.setdefault(name, []).append(arm.name)
            route_calls[name] = route_calls.get(name, 0) + sum(
                1
                for (arm_name, _case_id), planned in plan.items()
                if arm_name == arm.name and not isinstance(planned, RewriteError)
            )
    ledgers: dict[str, SpendLedger] = {}
    for name, calls in route_calls.items():
        reasons, needed = preflight_reasons(
            config.routes[name], calls, paid_enabled, environ
        )
        refusals.extend(
            {"arm": arm_name, "route": name, "reason": reason}
            for reason in reasons
            for arm_name in route_arms[name]
        )
        ledgers[name] = SpendLedger(name, needed)
    return refusals, ledgers


def _usage_total(values: Sequence[Usage | None]) -> Usage | None:
    if all(value is None for value in values):
        return None
    total = values[0] or UNKNOWN_USAGE
    for value in values[1:]:
        total = total.plus(value or UNKNOWN_USAGE)
    return total


def run_http(
    arm: RewriteArm,
    route: Route,
    case: Case,
    messages: tuple[Message, ...],
    ledger: SpendLedger,
    runtime: Runtime,
) -> Outcome:
    if ledger.stop_reason is not None:
        return Outcome(
            "not_attempted",
            None,
            ledger.stop_reason,
            0,
            "not_attempted",
            None,
            messages=messages,
        )
    ceiling = attempt_ceiling_fraction(route)
    api_key = None if route.key_env is None else runtime.environ[route.key_env]
    usages: list[Usage | None] = []
    statuses: list[CostStatus] = []
    charged = Fraction(0)
    completion = None
    status, query, error, valid_query_s = "transport_failure", None, None, None
    first_start = runtime.clock()
    # Retries are explicit, finite and already reserved; an attempt with unknown cost ends them.
    for _attempt in range(route.retries + 1):
        try:
            completion = call_route(
                route, messages, api_key, runtime.opener, runtime.clock
            )
        except RouteError as exc:
            ledger.charge(ceiling, unknown=True)
            charged += ceiling
            statuses.append("unknown_conservative_charge")
            usages.append(None)
            status, error = "transport_failure", f"transport:{exc.kind}"
            break
        if route.pricing is None:
            raise ConfigError(f"route {route.name} reached a call without pricing")
        cost_status, cost = usage_cost(route.pricing, completion.usage)
        ledger.charge(ceiling if cost is None else cost, unknown=cost is None)
        charged += ceiling if cost is None else cost
        statuses.append(cost_status)
        usages.append(completion.usage)
        try:
            query = parse_query(arm.parser, completion.content)
        except RewriteError as exc:
            status, error = "parse_failure", exc.error_class
        else:
            status, error, valid_query_s = "valid", None, runtime.clock() - first_start
            break
        if ledger.stop_reason is not None:
            break
    if "unknown_conservative_charge" in statuses:
        row_cost: CostStatus = "unknown_conservative_charge"
    elif set(statuses) == {"measured_provider"}:
        row_cost = "measured_provider"
    else:
        row_cost = "estimated_from_usage"
    return Outcome(
        status,
        query,
        error,
        len(statuses),
        row_cost,
        float(charged),
        usage=_usage_total(usages),
        timing=None if completion is None else completion.timing,
        valid_query_s=valid_query_s,
        evidence=None if completion is None else completion.evidence,
        messages=messages,
        response_content=None if completion is None else completion.content,
        response_reasoning=None if completion is None else completion.reasoning,
    )


def run_rewrite(
    arm: RewriteArm,
    case: Case,
    planned: tuple[Message, ...] | RewriteError,
    ledgers: Mapping[str, SpendLedger],
    runtime: Runtime,
) -> Outcome:
    if isinstance(planned, RewriteError):
        return Outcome(
            "builder_failure", None, planned.error_class, 0, "not_attempted", None
        )
    transport = arm.transport
    if isinstance(transport, HttpTransport):
        return run_http(
            arm, transport.route, case, planned, ledgers[transport.route.name], runtime
        )
    if isinstance(transport, FixtureTransport):
        content = transport.responses[case.case_id]
        try:
            query = parse_query(arm.parser, content)
        except RewriteError as exc:
            return Outcome(
                "parse_failure",
                None,
                exc.error_class,
                1,
                "offline_no_charge",
                None,
                messages=planned,
                response_content=content,
            )
        return Outcome(
            "valid",
            query,
            None,
            1,
            "offline_no_charge",
            None,
            messages=planned,
            response_content=content,
        )
    if transport.adapter is None or transport.route is None:
        raise ConfigError(
            f"arm {arm.name}: native execution reached without adapter and route"
        )
    from native_hermes import adapter

    if transport.adapter is adapter:
        try:
            result = adapter(planned, case, transport.route)
        except Exception as exc:
            return Outcome(
                "transport_failure",
                None,
                type(exc).__name__,
                1,
                "offline_no_charge",
                0,
                messages=planned,
            )
        try:
            query = parse_query(arm.parser, result.content)
        except RewriteError as exc:
            return Outcome(
                "parse_failure",
                None,
                exc.error_class,
                1,
                "offline_no_charge",
                0,
                messages=planned,
                response_content=result.content,
                evidence=ProviderEvidence(
                    result.response_model, result.provenance, None, None
                ),
            )
        return Outcome(
            "valid",
            query,
            None,
            1,
            "offline_no_charge",
            0,
            evidence=ProviderEvidence(
                result.response_model, result.provenance, None, None
            ),
            messages=planned,
            response_content=result.content,
        )
    return run_native(
        arm, transport, case, planned, ledgers[transport.route.name], runtime
    )


def run_native(
    arm: RewriteArm,
    transport: NativeTransport,
    case: Case,
    messages: tuple[Message, ...],
    ledger: SpendLedger,
    runtime: Runtime,
) -> Outcome:
    assert transport.adapter is not None and transport.route is not None
    if ledger.stop_reason is not None:
        return Outcome(
            "not_attempted",
            None,
            ledger.stop_reason,
            0,
            "not_attempted",
            None,
            messages=messages,
        )
    route = transport.route
    ceiling = attempt_ceiling_fraction(route)
    started = runtime.clock()
    try:
        result = transport.adapter(messages, case, route)
        if not isinstance(result, NativeResult):
            raise ValueError("invalid native result")
        if not isinstance(result.content, str) or not result.content:
            raise ValueError("invalid native result")
        if not isinstance(result.provenance, str) or not result.provenance.strip():
            raise ValueError("invalid native provenance")
        validate_usage(result.usage)
        if result.timing is not None:
            if not isinstance(result.timing, Timing):
                raise ValueError("invalid native timing")
            if any(
                value is not None
                and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                )
                for value in (
                    result.timing.first_event_s,
                    result.timing.first_reasoning_s,
                    result.timing.first_content_s,
                    result.timing.response_s,
                )
            ):
                raise ValueError("invalid native timing")
    except Exception as exc:
        ledger.charge(ceiling, unknown=True)
        return Outcome(
            "transport_failure",
            None,
            type(exc).__name__,
            1,
            "unknown_conservative_charge",
            float(ceiling),
            None,
            None,
            None,
            None,
            messages,
        )
    try:
        cost_status, cost = (
            usage_cost(route.pricing, result.usage)
            if route.pricing
            else ("unknown_conservative_charge", None)
        )
    except Exception as exc:
        ledger.charge(ceiling, unknown=True)
        return Outcome(
            "transport_failure",
            None,
            type(exc).__name__,
            1,
            "unknown_conservative_charge",
            float(ceiling),
            None,
            None,
            None,
            None,
            messages,
            result.content,
        )
    ledger.charge(ceiling if cost is None else cost, unknown=cost is None)
    try:
        query = parse_query(arm.parser, result.content)
    except RewriteError as exc:
        return Outcome(
            "parse_failure",
            None,
            exc.error_class,
            1,
            cost_status,
            float(ceiling if cost is None else cost),
            result.usage,
            result.timing,
            None,
            ProviderEvidence(result.response_model, result.provenance, None, None),
            messages,
            result.content,
        )
    evidence = ProviderEvidence(result.response_model, result.provenance, None, None)
    return Outcome(
        "valid",
        query,
        None,
        1,
        cost_status,
        float(ceiling if cost is None else cost),
        result.usage,
        result.timing,
        runtime.clock() - started,
        evidence,
        messages,
        result.content,
    )


def _redact(text: str | None, secrets: Sequence[str]) -> str | None:
    if text is None:
        return None
    for secret in secrets:
        text = text.replace(secret, REDACTED)
    return text


def make_row(
    case: Case, arm: Arm, outcome: Outcome, config: Config, runtime: Runtime
) -> dict[str, JsonValue]:
    status, query, fallback = outcome.status, outcome.query, False
    if (
        status in FAILURE_STATUSES
        and isinstance(arm, RewriteArm)
        and arm.fallback_original
    ):
        # Explicit opt-in only: the failure class stays on the row and the status never reads "valid".
        status, query, fallback = "fallback_original", case.current_message, True
    documents = (
        case.ranked_doc_ids
        if query is None or config.documents is None
        else rank(config.documents, query, case, "retrieval.documents")
    )
    skills = (
        case.ranked_skill_ids
        if query is None or config.skills is None
        else rank(config.skills, query, case, "retrieval.skills")
    )
    transport, route, provider, model = "none", "none", None, None
    if isinstance(arm, RewriteArm):
        if isinstance(arm.transport, HttpTransport):
            transport, route, provider, model = (
                "http",
                arm.transport.route.name,
                arm.transport.route.provider,
                arm.transport.route.model,
            )
        elif isinstance(arm.transport, FixtureTransport):
            transport = route = "fixture"
        else:
            transport = "native"
            route = "none" if arm.transport.route is None else arm.transport.route.name
            if arm.transport.route is not None:
                provider, model = (
                    arm.transport.route.provider,
                    arm.transport.route.model,
                )
    timing: JsonValue = None
    if outcome.timing is not None or outcome.valid_query_s is not None:
        observed = outcome.timing or Timing(None, None, None, None)
        timing = {
            "first_event_s": observed.first_event_s,
            "first_reasoning_s": observed.first_reasoning_s,
            "first_content_s": observed.first_content_s,
            "response_s": observed.response_s,
            "valid_query_s": outcome.valid_query_s,
        }
    row: dict[str, JsonValue] = {
        "schema": ROW_SCHEMA,
        "case_id": case.case_id,
        "group_id": case.group_id,
        "project_id": case.project_id,
        "split": case.split,
        "coverage": "resolvable" if case.resolvable_from_inputs else "unresolvable",
        "arm": arm.name,
        "arm_kind": "original" if isinstance(arm, OriginalArm) else "rewrite",
        "transport": transport,
        "route": route,
        "provider": provider,
        "model": model,
        "query_status": status,
        "query_error": outcome.error,
        "fallback": fallback,
        "query_length": None if query is None else len(query),
        "must_keep": must_keep(query, case.must_keep).as_json(),
        "retrieval": score_ranked(
            documents, case.gold_doc_ids, query is not None
        ).as_json(),
        "skills": score_ranked(skills, case.useful_skills, query is not None).as_json(),
        "attempts": outcome.attempts,
        "usage": None if outcome.usage is None else outcome.usage.as_json(),
        "timing": timing,
        "cost": {"status": outcome.cost_status, "usd": outcome.cost_usd},
        "provider_evidence": None
        if outcome.evidence is None
        else outcome.evidence.as_json(),
    }
    if runtime.retain_payloads:
        messages: JsonValue = None
        if outcome.messages is not None:
            messages = [
                {"role": m.role, "content": _redact(m.content, runtime.secrets)}
                for m in outcome.messages
            ]
        row["payload"] = {
            "messages": messages,
            "response_content": _redact(outcome.response_content, runtime.secrets),
            "response_reasoning": _redact(outcome.response_reasoning, runtime.secrets),
            "query": _redact(query, runtime.secrets),
        }
    return row


def run(
    cases: Sequence[Case], config: Config, runtime: Runtime, paid_enabled: bool
) -> tuple[list[dict[str, JsonValue]] | None, dict[str, JsonValue]]:
    plan = plan_messages(config, cases)
    refusals, ledgers = preflight(config, plan, paid_enabled, runtime.environ)
    if refusals:
        ordered = sorted(
            refusals,
            key=lambda item: (
                str(item["arm"]),
                str(item["route"]),
                str(item["reason"]),
            ),
        )
        return None, {"status": "refused", "refusals": cast(list[JsonValue], ordered)}
    rows: list[dict[str, JsonValue]] = []
    for arm in config.arms:
        for case in cases:
            if isinstance(arm, OriginalArm):
                outcome = Outcome(
                    "valid", case.current_message, None, 0, "offline_no_charge", None
                )
            else:
                outcome = run_rewrite(
                    arm, case, plan[(arm.name, case.case_id)], ledgers, runtime
                )
            rows.append(make_row(case, arm, outcome, config, runtime))
    stopped = any(ledger.stop_reason is not None for ledger in ledgers.values())
    summary: dict[str, JsonValue] = {
        "status": "stopped" if stopped else "completed",
        "rows": len(rows),
        "cases": len(cases),
        "arms": [arm.name for arm in config.arms],
        "spend": {name: ledger.as_json() for name, ledger in sorted(ledgers.items())},
    }
    return rows, summary


def cmd_validate(args: argparse.Namespace, _runtime_parts: "RuntimeParts") -> int:
    case_set = load_cases(
        Path(args.cases),
        TemporalBoundaries.parse(args.validation_start, args.heldout_start),
    )
    splits = {
        split: sum(1 for case in case_set.cases if case.split == split)
        for split in ("dev", "validation", "heldout")
    }
    print(
        json.dumps(
            {
                "valid": True,
                "cases": len(case_set.cases),
                "splits": splits,
                "checks": case_set.checks,
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_run(args: argparse.Namespace, parts: "RuntimeParts") -> int:
    output = outside_source(Path(args.output))
    case_set = load_cases(
        Path(args.cases),
        TemporalBoundaries.parse(args.validation_start, args.heldout_start),
    )
    fields, paths = read_config(Path(args.config))
    with import_paths(paths):
        config = parse_config(fields, case_set.cases)
        key_envs = {
            route.key_env
            for route in config.routes.values()
            if route.key_env is not None
        }
        secrets = tuple(
            sorted(
                {parts.environ[name] for name in key_envs if parts.environ.get(name)},
                key=len,
                reverse=True,
            )
        )
        runtime = Runtime(
            parts.opener, parts.clock, parts.environ, args.retain_payloads, secrets
        )
        rows, summary = run(case_set.cases, config, runtime, args.enable_paid_network)
    if rows is None:
        print(json.dumps(summary, sort_keys=True))
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    summary["output"] = str(output)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "completed" else 1


def cmd_report(args: argparse.Namespace, _parts: "RuntimeParts") -> int:
    output = outside_source(Path(args.output))
    raw_rows: list[object] = []
    for number, line in enumerate(
        Path(args.rows).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            raw_rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ReportError(f"row {number}: invalid JSON") from exc
    report = build_report(raw_rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"rows": report["rows"], "output": str(output)}, sort_keys=True))
    return 0


@dataclass(frozen=True)
class RuntimeParts:
    opener: Opener
    clock: Clock
    environ: Mapping[str, str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness.py", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def boundaries(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--validation-start",
            help="ISO-8601 time; dev cases must precede it, later splits must not",
        )
        command.add_argument(
            "--heldout-start",
            help="ISO-8601 time; heldout cases must not precede it, earlier splits must",
        )

    validate = sub.add_parser("validate", help="validate a cases JSONL file")
    validate.add_argument("--cases", required=True)
    boundaries(validate)
    validate.set_defaults(func=cmd_validate)

    run_command = sub.add_parser("run", help="run every configured arm over every case")
    run_command.add_argument("--cases", required=True)
    run_command.add_argument("--config", required=True)
    run_command.add_argument(
        "--output",
        required=True,
        help="per-case rows JSONL, outside the harness source",
    )
    boundaries(run_command)
    run_command.add_argument(
        "--enable-paid-network",
        action="store_true",
        help="allow HTTP routes that pass spend preflight",
    )
    run_command.add_argument(
        "--retain-payloads",
        action="store_true",
        help="store prompts, responses and query text in rows",
    )
    run_command.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="aggregate rows into a JSON report")
    report.add_argument("--rows", required=True)
    report.add_argument("--output", required=True)
    report.set_defaults(func=cmd_report)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    opener: Opener = default_opener,
    clock: Clock = time.monotonic,
    environ: Mapping[str, str] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    parts = RuntimeParts(opener, clock, os.environ if environ is None else environ)
    try:
        return int(args.func(args, parts))
    except (FixtureError, RouteConfigError, ConfigError, ReportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
