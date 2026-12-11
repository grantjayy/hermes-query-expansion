"""Per-case scores and grouped aggregates that keep failure and unscored denominators."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

from fixtures import JsonValue

ScoreStatus: TypeAlias = Literal["scored", "no_gold", "no_ranking", "no_query"]

ROW_SCHEMA = "query-expansion-row-v1"
REPORT_SCHEMA = "query-expansion-report-v1"
GROUP_FIELDS = ("arm", "route", "split", "coverage")


class ReportError(ValueError):
    """Rows cannot be aggregated."""


@dataclass(frozen=True)
class SetScore:
    status: ScoreStatus
    recall: float | None
    precision: float | None
    ranked_count: int | None

    def as_json(self) -> dict[str, JsonValue]:
        return {
            "status": self.status,
            "recall": self.recall,
            "precision": self.precision,
            "ranked_count": self.ranked_count,
        }


@dataclass(frozen=True)
class MustKeep:
    total: int
    kept: int
    recall: float | None
    missing_indexes: tuple[int, ...]

    def as_json(self) -> dict[str, JsonValue]:
        return {
            "total": self.total,
            "kept": self.kept,
            "recall": self.recall,
            "missing_indexes": list(self.missing_indexes),
        }


def score_ranked(
    ranked: Sequence[str] | None, gold: Sequence[str], has_query: bool
) -> SetScore:
    """Absent gold, ranking or query is unscored rather than zero, so means never absorb missing labels."""
    if not has_query:
        return SetScore("no_query", None, None, None)
    if not gold:
        return SetScore("no_gold", None, None, None if ranked is None else len(ranked))
    if ranked is None:
        return SetScore("no_ranking", None, None, None)
    hits = len(set(ranked) & set(gold))
    return SetScore(
        "scored", hits / len(gold), hits / len(ranked) if ranked else 0.0, len(ranked)
    )


def must_keep(query: str | None, terms: Sequence[str]) -> MustKeep:
    if query is None or not terms:
        return MustKeep(len(terms), 0, None, ())
    missing = tuple(index for index, term in enumerate(terms) if term not in query)
    kept = len(terms) - len(missing)
    return MustKeep(len(terms), kept, kept / len(terms), missing)


def _field(row: Mapping[str, object], name: str, number: int) -> object:
    if name not in row:
        raise ReportError(f"row {number}: missing {name}")
    return row[name]


def _text(row: Mapping[str, object], name: str, number: int) -> str:
    value = _field(row, name, number)
    if not isinstance(value, str):
        raise ReportError(f"row {number}: {name} must be text")
    return value


def _number(value: object, where: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportError(f"{where} must be a number or null")
    return float(value)


def _section(
    row: Mapping[str, object], name: str, number: int
) -> Mapping[str, object] | None:
    value = _field(row, name, number)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ReportError(f"row {number}: {name} must be an object or null")
    return cast(dict[str, object], value)


@dataclass(frozen=True)
class RowView:
    """The subset of a row the report needs, validated at the file boundary."""

    keys: tuple[str, ...]
    query_status: str
    query_length: float | None
    retrieval: tuple[str, float | None, float | None]
    skills: tuple[str, float | None, float | None]
    must_keep_recall: float | None
    usage: Mapping[str, float | None] | None
    cost_status: str
    cost_usd: float | None
    valid_query_s: float | None
    first_content_s: float | None


def parse_row(raw: object, number: int) -> RowView:
    if not isinstance(raw, dict):
        raise ReportError(f"row {number}: must be an object")
    row = cast(dict[str, object], raw)
    if row.get("schema") != ROW_SCHEMA:
        raise ReportError(f"row {number}: schema must be {ROW_SCHEMA}")

    def score(name: str) -> tuple[str, float | None, float | None]:
        section = _section(row, name, number)
        if section is None:
            raise ReportError(f"row {number}: {name} is required")
        return (
            _text(section, "status", number),
            _number(section.get("recall"), f"row {number}: {name}.recall"),
            _number(section.get("precision"), f"row {number}: {name}.precision"),
        )

    kept = _section(row, "must_keep", number)
    usage = _section(row, "usage", number)
    cost = _section(row, "cost", number)
    timing = _section(row, "timing", number)
    if kept is None or cost is None:
        raise ReportError(f"row {number}: must_keep and cost are required")
    return RowView(
        keys=tuple(_text(row, field, number) for field in GROUP_FIELDS),
        query_status=_text(row, "query_status", number),
        query_length=_number(
            _field(row, "query_length", number), f"row {number}: query_length"
        ),
        retrieval=score("retrieval"),
        skills=score("skills"),
        must_keep_recall=_number(kept.get("recall"), f"row {number}: must_keep.recall"),
        usage=None
        if usage is None
        else {
            key: _number(value, f"row {number}: usage.{key}")
            for key, value in usage.items()
        },
        cost_status=_text(cost, "status", number),
        cost_usd=_number(cost.get("usd"), f"row {number}: cost.usd"),
        valid_query_s=None
        if timing is None
        else _number(
            timing.get("valid_query_s"), f"row {number}: timing.valid_query_s"
        ),
        first_content_s=None
        if timing is None
        else _number(
            timing.get("first_content_s"), f"row {number}: timing.first_content_s"
        ),
    )


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _scores(
    scores: Sequence[tuple[str, float | None, float | None]],
) -> dict[str, JsonValue]:
    scored = [item for item in scores if item[0] == "scored"]
    return {
        "scored": len(scored),
        "unscored": dict(
            sorted(Counter(item[0] for item in scores if item[0] != "scored").items())
        ),
        "mean_recall": _mean([item[1] for item in scored if item[1] is not None]),
        "mean_precision": _mean([item[2] for item in scored if item[2] is not None]),
    }


USAGE_FIELDS = (
    "prompt_total",
    "prompt_cached",
    "completion_total",
    "completion_reasoning",
)


def summarize(rows: Sequence[RowView]) -> dict[str, JsonValue]:
    valid = sum(1 for row in rows if row.query_status == "valid")
    with_usage = [row.usage for row in rows if row.usage is not None]
    usage: dict[str, JsonValue] = {
        "rows_with_usage": len(with_usage),
        "rows_without_usage": len(rows) - len(with_usage),
    }
    for field in USAGE_FIELDS:
        values = [entry.get(field) for entry in with_usage]
        known = [value for value in values if value is not None]
        usage[field] = {
            "sum": sum(known),
            "known": len(known),
            "unknown": len(values) - len(known),
        }
    lengths = [row.query_length for row in rows if row.query_length is not None]
    kept = [row.must_keep_recall for row in rows if row.must_keep_recall is not None]
    latencies = [row.valid_query_s for row in rows if row.valid_query_s is not None]
    first_content = [
        row.first_content_s for row in rows if row.first_content_s is not None
    ]
    return {
        "rows": len(rows),
        "status_counts": dict(
            sorted(Counter(row.query_status for row in rows).items())
        ),
        "valid_queries": valid,
        "valid_rate": valid / len(rows),
        "mean_query_length": _mean(lengths),
        "must_keep": {"scored": len(kept), "mean_recall": _mean(kept)},
        "retrieval": _scores([row.retrieval for row in rows]),
        "skills": _scores([row.skills for row in rows]),
        "usage": usage,
        "cost": {
            "status_counts": dict(
                sorted(Counter(row.cost_status for row in rows).items())
            ),
            "charged_usd": sum(
                row.cost_usd for row in rows if row.cost_usd is not None
            ),
        },
        "latency": {
            "valid_query_timed": len(latencies),
            "mean_valid_query_s": _mean(latencies),
            "first_content_timed": len(first_content),
            "mean_first_content_s": _mean(first_content),
        },
    }


def build_report(raw_rows: Sequence[object]) -> dict[str, JsonValue]:
    rows = [parse_row(raw, number) for number, raw in enumerate(raw_rows, 1)]
    if not rows:
        raise ReportError("no rows to report")
    groups: dict[tuple[str, ...], list[RowView]] = {}
    for row in rows:
        groups.setdefault(row.keys, []).append(row)
    grouped: list[JsonValue] = []
    for keys in sorted(groups):
        entry: dict[str, JsonValue] = dict(zip(GROUP_FIELDS, keys, strict=True))
        entry.update(summarize(groups[keys]))
        grouped.append(entry)
    return {
        "schema": REPORT_SCHEMA,
        "rows": len(rows),
        "overall": summarize(rows),
        "groups": grouped,
    }
