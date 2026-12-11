"""Validated, immutable evaluation cases loaded from caller-supplied JSONL."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, TypeAlias, cast

JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)
Split: TypeAlias = Literal["dev", "validation", "heldout"]
HistoryStatus: TypeAlias = Literal["complete", "unavailable", "after_compaction"]

SPLITS: tuple[Split, ...] = ("dev", "validation", "heldout")
# Validate these before the rewrite builder selects a diagnostic from them.
HISTORY_STATUSES: tuple[HistoryStatus, ...] = (
    "complete",
    "unavailable",
    "after_compaction",
)


class FixtureError(ValueError):
    """Invalid evaluation input."""


def expect_object(
    value: object,
    where: str,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise FixtureError(f"{where} must be an object")
    fields = cast(dict[str, object], value)
    missing = sorted(required - fields.keys())
    if missing:
        raise FixtureError(f"{where} missing field(s): {', '.join(missing)}")
    unexpected = sorted(fields.keys() - required - optional)
    if unexpected:
        raise FixtureError(f"{where} has unexpected field(s): {', '.join(unexpected)}")
    return fields


def expect_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FixtureError(f"{where} must be non-empty text")
    return value


def expect_ids(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise FixtureError(f"{where} must be a list of non-empty strings")
    items = tuple(expect_text(item, where) for item in cast(list[object], value))
    if len(set(items)) != len(items):
        raise FixtureError(f"{where} contains duplicate ids")
    return items


def parse_time(value: object, where: str) -> datetime:
    text = expect_text(value, where)
    try:
        result = datetime.fromisoformat(text)
    except ValueError as exc:
        raise FixtureError(f"{where} must be ISO-8601, got {text!r}") from exc
    if result.tzinfo is None:
        raise FixtureError(f"{where} must include a timezone")
    return result


def as_json(value: object, where: str) -> JsonValue:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [as_json(item, where) for item in cast(list[object], value)]
    if isinstance(value, dict):
        return {
            expect_text(key, where): as_json(item, where)
            for key, item in cast(dict[object, object], value).items()
        }
    raise FixtureError(f"{where} must be JSON data")


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Document:
    doc_id: str
    available_at: datetime


@dataclass(frozen=True)
class Case:
    case_id: str
    group_id: str
    project_id: str
    split: Split
    created_at: datetime
    current_message: str
    authored_history: tuple[Message, ...]
    history_status: HistoryStatus
    planning_evidence: JsonValue
    must_keep: tuple[str, ...]
    gold_doc_ids: tuple[str, ...]
    useful_skills: tuple[str, ...]
    resolvable_from_inputs: bool
    evidence: tuple[Document, ...]
    # None means the caller supplied no ranking; an empty tuple is a supplied ranking with no hits.
    ranked_doc_ids: tuple[str, ...] | None
    ranked_skill_ids: tuple[str, ...] | None


@dataclass(frozen=True)
class TemporalBoundaries:
    """Caller-chosen split starts. No gap between splits is added; the caller owns that choice."""

    validation_start: datetime | None
    heldout_start: datetime | None

    @classmethod
    def parse(
        cls, validation_start: str | None, heldout_start: str | None
    ) -> "TemporalBoundaries":
        result = cls(
            None
            if validation_start is None
            else parse_time(validation_start, "validation_start"),
            None
            if heldout_start is None
            else parse_time(heldout_start, "heldout_start"),
        )
        if (
            result.validation_start
            and result.heldout_start
            and result.validation_start > result.heldout_start
        ):
            raise FixtureError("validation_start must not follow heldout_start")
        return result

    def check(self, case: Case) -> None:
        rank = SPLITS.index(case.split)
        if self.validation_start is not None and (rank == 0) != (
            case.created_at < self.validation_start
        ):
            raise FixtureError(
                f"case {case.case_id} ({case.split}) is on the wrong side of validation_start"
            )
        if self.heldout_start is not None and (rank == 2) != (
            case.created_at >= self.heldout_start
        ):
            raise FixtureError(
                f"case {case.case_id} ({case.split}) is on the wrong side of heldout_start"
            )

    def describe(self) -> JsonValue:
        if self.validation_start is None and self.heldout_start is None:
            return "not_supplied"
        return {
            "validation_start": None
            if self.validation_start is None
            else self.validation_start.isoformat(),
            "heldout_start": None
            if self.heldout_start is None
            else self.heldout_start.isoformat(),
        }


@dataclass(frozen=True)
class CaseSet:
    cases: tuple[Case, ...]
    # Records exactly which checks ran, so absent metadata is reported instead of silently passing.
    checks: dict[str, JsonValue]


CASE_FIELDS = frozenset(
    {"case_id", "group_id", "project_id", "split", "created_at", "input", "labels"}
)
INPUT_FIELDS = frozenset({"current_message", "authored_history", "history_status"})
LABEL_FIELDS = frozenset(
    {"must_keep", "gold_doc_ids", "useful_skills", "resolvable_from_inputs"}
)


def parse_case(raw: object) -> Case:
    record = expect_object(
        raw, "case", CASE_FIELDS, frozenset({"evidence", "retrieval"})
    )
    case_id = expect_text(record["case_id"], "case_id")
    where = f"case {case_id}"
    split = record["split"]
    if split not in SPLITS:
        raise FixtureError(f"{where}: split must be one of {', '.join(SPLITS)}")
    created_at = parse_time(record["created_at"], f"{where}.created_at")

    inputs = expect_object(
        record["input"],
        f"{where}.input",
        INPUT_FIELDS,
        frozenset({"planning_evidence"}),
    )
    history_raw = inputs["authored_history"]
    if not isinstance(history_raw, list):
        raise FixtureError(f"{where}.input.authored_history must be a list")
    history: list[Message] = []
    for item in cast(list[object], history_raw):
        turn = expect_object(
            item, f"{where}.input.authored_history[]", frozenset({"role", "content"})
        )
        history.append(
            Message(
                expect_text(turn["role"], "history role"),
                expect_text(turn["content"], "history content"),
            )
        )
    history_status = inputs["history_status"]
    if history_status not in HISTORY_STATUSES:
        raise FixtureError(
            f"{where}.input.history_status must be one of {', '.join(HISTORY_STATUSES)}"
        )

    labels = expect_object(record["labels"], f"{where}.labels", LABEL_FIELDS)
    resolvable = labels["resolvable_from_inputs"]
    if not isinstance(resolvable, bool):
        raise FixtureError(f"{where}.labels.resolvable_from_inputs must be a boolean")

    evidence: list[Document] = []
    evidence_raw = record.get("evidence", [])
    if not isinstance(evidence_raw, list):
        raise FixtureError(f"{where}.evidence must be a list")
    for item in cast(list[object], evidence_raw):
        document = expect_object(
            item, f"{where}.evidence[]", frozenset({"doc_id", "available_at"})
        )
        available_at = parse_time(
            document["available_at"], f"{where}.evidence.available_at"
        )
        if available_at > created_at:
            raise FixtureError(
                f"{where}: future evidence {document['doc_id']!r} is available after created_at"
            )
        evidence.append(
            Document(
                expect_text(document["doc_id"], f"{where}.evidence.doc_id"),
                available_at,
            )
        )
    if len({document.doc_id for document in evidence}) != len(evidence):
        raise FixtureError(f"{where}.evidence contains duplicate doc_id")

    retrieval = expect_object(
        record.get("retrieval", {}),
        f"{where}.retrieval",
        frozenset(),
        frozenset({"document_ids", "skill_ids"}),
    )
    ranked_docs = retrieval.get("document_ids")
    ranked_skills = retrieval.get("skill_ids")
    return Case(
        case_id=case_id,
        group_id=expect_text(record["group_id"], f"{where}.group_id"),
        project_id=expect_text(record["project_id"], f"{where}.project_id"),
        split=cast(Split, split),
        created_at=created_at,
        current_message=expect_text(
            inputs["current_message"], f"{where}.input.current_message"
        ),
        authored_history=tuple(history),
        history_status=cast(HistoryStatus, history_status),
        planning_evidence=as_json(
            inputs.get("planning_evidence"), f"{where}.input.planning_evidence"
        ),
        must_keep=expect_ids(labels["must_keep"], f"{where}.labels.must_keep"),
        gold_doc_ids=expect_ids(labels["gold_doc_ids"], f"{where}.labels.gold_doc_ids"),
        useful_skills=expect_ids(
            labels["useful_skills"], f"{where}.labels.useful_skills"
        ),
        resolvable_from_inputs=resolvable,
        evidence=tuple(evidence),
        ranked_doc_ids=None
        if ranked_docs is None
        else expect_ids(ranked_docs, f"{where}.retrieval.document_ids"),
        ranked_skill_ids=None
        if ranked_skills is None
        else expect_ids(ranked_skills, f"{where}.retrieval.skill_ids"),
    )


def normalized_input(case: Case) -> str:
    parts = [
        case.current_message,
        *(f"{turn.role}: {turn.content}" for turn in case.authored_history),
    ]
    return "\n".join(" ".join(part.casefold().split()) for part in parts)


def load_cases(path: Path, boundaries: TemporalBoundaries) -> CaseSet:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise FixtureError(f"cannot read cases {path}: {type(exc).__name__}") from exc
    cases: list[Case] = []
    seen: set[str] = set()
    owners: dict[str, dict[str, Split]] = {
        "group_id": {},
        "project_id": {},
        "normalized input": {},
    }
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            raw: object = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FixtureError(f"line {number}: invalid JSON") from exc
        try:
            case = parse_case(raw)
        except FixtureError as exc:
            raise FixtureError(f"line {number}: {exc}") from exc
        if case.case_id in seen:
            raise FixtureError(f"line {number}: duplicate case_id {case.case_id}")
        seen.add(case.case_id)
        for kind, value in (
            ("group_id", case.group_id),
            ("project_id", case.project_id),
            ("normalized input", normalized_input(case)),
        ):
            previous = owners[kind].setdefault(value, case.split)
            if previous != case.split:
                label = case.case_id if kind == "normalized input" else value
                raise FixtureError(
                    f"line {number}: {kind} of {label} crosses splits ({previous} and {case.split})"
                )
        boundaries.check(case)
        cases.append(case)
    if not cases:
        raise FixtureError(f"{path} contains no cases")
    with_evidence = sum(1 for case in cases if case.evidence)
    checks: dict[str, JsonValue] = {
        "cases": len(cases),
        "duplicate_case_ids": "checked",
        "group_split_leakage": "checked",
        "project_split_leakage": "checked",
        "cross_split_normalized_input_duplicates": "checked",
        "future_evidence": {
            "cases_with_evidence": with_evidence,
            "cases_without_evidence": len(cases) - with_evidence,
        },
        "temporal_boundaries": boundaries.describe(),
    }
    return CaseSet(tuple(cases), checks)
