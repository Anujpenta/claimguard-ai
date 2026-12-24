"""Turns stored audit events into an ordered, cross-stage trace."""

from collections.abc import Iterable, Mapping
from typing import Any, Literal
from uuid import UUID

from claimguard.api.schemas import ClaimTrace, TraceStep

_PHASES: dict[str, Literal["intake", "redaction", "triage", "adjudication", "human_decision"]] = {
    "INTAKE": "intake",
    "INTAKE_WORKER": "intake",
    "redaction": "redaction",
    "triage": "triage",
    "adjudication": "adjudication",
    "review": "human_decision",
}


def build_trace(claim_id: UUID, events: Iterable[Mapping[str, Any]]) -> ClaimTrace:
    steps: list[TraceStep] = []
    request_ids: dict[str, None] = {}
    for event in events:
        request_ids[event["request_id"]] = None
        common = {key: event[key] for key in ("event_id", "request_id", "created_at")}
        details = dict(event["details"])
        calls = details.pop("mcp_tool_calls", [])
        steps.append(
            TraceStep(
                sequence=len(steps) + 1,
                # Submitting belongs to intake, although it is stored with the stage it starts.
                phase="intake"
                if event["event_type"] == "CLAIM_SUBMITTED"
                else _PHASES[event["stage"]],
                event_type=event["event_type"],
                details=details,
                **common,
            )
        )
        for call in calls:
            steps.append(
                TraceStep(
                    sequence=len(steps) + 1,
                    phase="mcp",
                    event_type="MCP_TOOL_CALL",
                    details=call,
                    **common,
                )
            )
    return ClaimTrace(claim_id=claim_id, request_ids=list(request_ids), steps=steps)


def provider_mode(model_name: str) -> Literal["REPLAY", "LIVE", "FAKE", "NOT_CALLED"]:
    if model_name == "not called":
        return "NOT_CALLED"
    if "(recorded " in model_name:
        return "REPLAY"
    return "FAKE" if model_name.startswith("fake") else "LIVE"
