"""Request and response models for the intake API."""

import hashlib
import json
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

# PostgreSQL text and jsonb cannot store NUL characters.
_NO_NUL = r"^[^\x00]*$"
ShortText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128, pattern=_NO_NUL)
]
LongText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000, pattern=_NO_NUL)
]
AttachmentRef = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1024, pattern=_NO_NUL)
]
CorrectedText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60_000, pattern=_NO_NUL)
]
Rationale = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000, pattern=_NO_NUL)
]
ClaimType = Literal["HEALTH", "AUTO", "LIFE", "GENERAL"]


class ClaimCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: ShortText
    claim_type: ClaimType
    incident_date: date
    claimed_amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    narrative: LongText
    attachment_refs: list[AttachmentRef] = Field(default_factory=list, max_length=50)
    # Optional but recommended: a declared name is always redacted, even if NER would miss it.
    claimant_name: ShortText | None = None

    def request_hash(self) -> str:
        """SHA-256 of the canonical body: sorted keys, amounts fixed to two decimals."""
        body = self.model_dump(mode="json")
        body["claimed_amount"] = f"{self.claimed_amount:.2f}"
        if self.claimant_name is None:
            # Keeps hashes stored before this field existed valid, so old retries still replay.
            del body["claimant_name"]
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


class ClaimAcceptedResponse(BaseModel):
    claim_id: UUID
    status: Literal["PENDING"] = "PENDING"
    created_at: datetime


class AuditEvent(BaseModel):
    event_id: int
    request_id: str
    stage: str
    event_type: str
    details: dict[str, Any]
    created_at: datetime


class AttachmentResponse(BaseModel):
    attachment_id: UUID
    filename: str
    content_type: str
    sha256: str
    # None until the worker has processed the file; "failed" if no text could be extracted.
    ocr_engine: str | None
    created_at: datetime


class SubmitResponse(BaseModel):
    claim_id: UUID
    status: Literal["SUBMITTED"] = "SUBMITTED"
    submitted_at: datetime


class AdjudicationRunResponse(BaseModel):
    """A recommendation for a human reviewer, never a payout or a final denial."""

    run_id: UUID
    verdict: str
    confidence: float
    cited_clause_ids: list[str]
    evidence_sufficient: bool
    rationale: str | None
    model_name: str
    prompt_version: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: Decimal
    created_at: datetime


class AdjudicationOutcome(BaseModel):
    """How the latest automatic assessment ended, e.g. ADJUDICATED or NEEDS_HUMAN_REVIEW."""

    outcome: str
    reason: str | None


class AssessmentResponse(BaseModel):
    assessment_id: UUID
    # The Gemini run for the same submission, if there was one.
    run_id: UUID | None
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    risk_score: int
    priority: str
    # Reflects fraud risk only. A low-risk claim may still not be covered: see latest_run.
    recommended_action: str
    triggered_rules: list[dict[str, Any]]
    mcp_tool_calls: list[dict[str, Any]]
    created_at: datetime


class HumanDecisionResponse(BaseModel):
    decision_id: UUID
    assessment_id: UUID | None
    actor_id: str
    actor_role: str
    decision: str
    approved_amount: Decimal | None
    rationale: str
    created_at: datetime


class ReviewQueueItem(BaseModel):
    claim_id: UUID
    status: str
    queue_priority: str | None
    risk_band: str | None
    risk_score: int | None
    recommended_action: str | None
    # Gemini's view on cover. Read it together with recommended_action.
    verdict: str | None
    policy_id: str
    claim_type: ClaimType
    claimed_amount: Decimal
    incident_date: date
    created_at: datetime


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["APPROVED", "REJECTED", "ESCALATED_TO_SIU"]
    # Only with APPROVED. None means the amount was not stated.
    approved_amount: Decimal | None = Field(default=None, gt=0, max_digits=12, decimal_places=2)
    # Shown to everyone who can read the claim, so it must not contain personal data.
    rationale: Rationale

    @model_validator(mode="after")
    def _amount_only_when_approved(self) -> Self:
        if self.approved_amount is not None and self.decision != "APPROVED":
            raise ValueError("approved_amount is only allowed with APPROVED")
        return self


class StatusResponse(BaseModel):
    claim_id: UUID
    status: str


class DecisionResponse(StatusResponse):
    decision_id: UUID


class ReopenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: Rationale


class AttachmentCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attachment_id: UUID
    extracted_text_redacted: CorrectedText


class RedactionOverrideRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    redacted_narrative: LongText
    attachments: list[AttachmentCorrection] = Field(default_factory=list, max_length=50)


class PacketAttachment(AttachmentResponse):
    extracted_text_redacted: str | None


class PacketEvidence(BaseModel):
    redacted_narrative: str | None
    redaction_summary: dict[str, Any]
    attachments: list[PacketAttachment]


class PacketAdjudication(BaseModel):
    """The AI view on cover: a recommendation, never a decision."""

    # How the automatic check ended, and why if it ended early.
    outcome: str | None
    reason: str | None
    # The fields below are None if no answer was produced.
    verdict: str | None = None
    confidence: float | None = None
    reasoning: str | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: Decimal | None = None
    # REPLAY: a recorded Gemini answer. NOT_CALLED: refused before asking a model.
    provider_mode: Literal["REPLAY", "LIVE", "FAKE", "NOT_CALLED"] | None = None


class RetrievedClause(BaseModel):
    clause_id: str
    section_title: str
    content: str
    rrf_score: float
    similarity: float
    cited: bool


class PolicyPanel(BaseModel):
    adjudication: PacketAdjudication
    retrieved_clauses: list[RetrievedClause]


class ReviewPanel(BaseModel):
    latest_assessment: AssessmentResponse | None
    human_decisions: list[HumanDecisionResponse]
    audit_events: list[AuditEvent]


class ClaimPacketResponse(BaseModel):
    """Everything a reviewer needs to decide. It never holds raw personal data."""

    claim_id: UUID
    status: str
    policy_id: str
    claim_type: ClaimType
    incident_date: date
    claimed_amount: Decimal
    risk_band: str | None
    queue_priority: str | None
    created_at: datetime
    submitted_at: datetime | None
    evidence: PacketEvidence
    policy: PolicyPanel
    review: ReviewPanel


class TraceStep(BaseModel):
    sequence: int
    phase: Literal["intake", "redaction", "triage", "mcp", "adjudication", "human_decision"]
    event_type: str
    # MCP calls are recorded inside their triage event, so they share its ID and time.
    event_id: int
    request_id: str
    details: dict[str, Any]
    created_at: datetime


class ClaimTrace(BaseModel):
    claim_id: UUID
    request_ids: list[str]
    steps: list[TraceStep]


class ReplayResponse(BaseModel):
    request_id: str
    # The full trace of every claim the request touched: intake, submit and review each have
    # their own request ID, so one ID alone would show only part of the story.
    claims: list[ClaimTrace]


class ClaimDetailResponse(BaseModel):
    claim_id: UUID
    policy_id: str
    claim_type: ClaimType
    incident_date: date
    claimed_amount: Decimal
    status: str
    # None until the worker has redacted the claim.
    redacted_narrative: str | None
    redaction_summary: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    submitted_at: datetime | None
    # Fraud flags, decisions and the audit trail are for reviewer roles only. Other callers get
    # None or an empty list, so that a claimant cannot learn what was flagged.
    restricted: bool = False
    # None until triage has run.
    risk_band: str | None
    queue_priority: str | None
    adjudication: AdjudicationOutcome | None
    latest_run: AdjudicationRunResponse | None
    latest_assessment: AssessmentResponse | None
    human_decisions: list[HumanDecisionResponse]
    attachments: list[AttachmentResponse]
    audit_events: list[AuditEvent]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    postgres: Literal["ok", "error"]
    pgvector: Literal["ok", "error"]
    redis: Literal["ok", "error"]
