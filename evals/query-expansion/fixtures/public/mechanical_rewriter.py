"""Mechanical builder and parser for the public smoke fixture. Carries case inputs, no prompt wording."""

import json

from fixtures import JsonValue


def build(
    current_message: str,
    history: list[dict[str, str]],
    history_status: str,
    planning_evidence: JsonValue = None,
) -> list[dict[str, str]]:
    inputs = {
        "current_message": current_message,
        "history": history,
        "history_status": history_status,
        "planning_evidence": planning_evidence,
    }
    return [{"role": "user", "content": json.dumps(inputs, sort_keys=True)}]


def parse(text: str) -> str:
    value: object = json.loads(text)
    if (
        not isinstance(value, dict)
        or set(value) != {"query"}
        or not isinstance(value["query"], str)
    ):
        raise ValueError("InvalidExpansionResponse")
    return value["query"]
