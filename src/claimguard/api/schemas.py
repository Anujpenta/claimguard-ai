"""Request and response models for the intake API."""

import hashlib
import json
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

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
ClaimType = Literal["HEALTH", "AUTO", "LIFE", "GENERAL"]


class ClaimCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: ShortText
    claim_type: ClaimType
    incident_date: date
    claimed_amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    narrative: LongText
    attachment_refs: list[AttachmentRef] = Field(default_factory=list, max_length=50)

    def request_hash(self) -> str:
        """SHA-256 of the canonical body: sorted keys, amounts fixed to two decimals."""
        body = self.model_dump(mode="json")
        body["claimed_amount"] = f"{self.claimed_amount:.2f}"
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
    attachments: list[AttachmentResponse]
    audit_events: list[AuditEvent]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    postgres: Literal["ok", "error"]
    pgvector: Literal["ok", "error"]
    redis: Literal["ok", "error"]
