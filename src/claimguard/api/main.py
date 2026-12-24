"""FastAPI intake edge."""

import asyncio
import json
import logging
import re
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

import asyncpg
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from starlette.datastructures import UploadFile

from claimguard import db
from claimguard.api.schemas import (
    AdjudicationOutcome,
    AdjudicationRunResponse,
    AssessmentResponse,
    AttachmentResponse,
    AuditEvent,
    ClaimAcceptedResponse,
    ClaimCreate,
    ClaimDetailResponse,
    ClaimPacketResponse,
    ClaimTrace,
    DecisionRequest,
    DecisionResponse,
    HealthResponse,
    HumanDecisionResponse,
    PacketAdjudication,
    PacketAttachment,
    PacketEvidence,
    PolicyPanel,
    RedactionOverrideRequest,
    ReopenRequest,
    ReplayResponse,
    RetrievedClause,
    ReviewPanel,
    ReviewQueueItem,
    StatusResponse,
    SubmitResponse,
)
from claimguard.audit.trace import build_trace, provider_mode
from claimguard.auth import Actor, KeyRing, Role, allow_intake, require_role
from claimguard.config import Settings
from claimguard.ingestion import redactor
from claimguard.redis_client import RedisClient
from claimguard.storage import AttachmentStorage, UnsupportedFileType
from claimguard.ui.routes import mount_workbench

logger = logging.getLogger("claimguard.api")

_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
_IN_FLIGHT_POLLS = 20
_MAX_REPLAY_CLAIMS = 20
_IN_FLIGHT_POLL_SECONDS = 0.1
# Room for multipart boundaries and headers around the file itself.
_MULTIPART_OVERHEAD_BYTES = 16 * 1024
_UPLOAD_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


def _log(level: int, event: str, **fields: object) -> None:
    """Write one JSON log line. Never pass request bodies or header values here."""
    logger.log(level, json.dumps({"event": event, **fields}, default=str))


async def enforce_rate_limit(
    request: Request, x_client_id: Annotated[str | None, Header()] = None
) -> None:
    host = request.client.host if request.client else "unknown"
    client_id = f"id:{x_client_id}" if x_client_id else f"ip:{host}"
    wait = await request.app.state.redis.take_token(client_id)
    if wait:
        raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(wait)})


async def require_idempotency_key(
    idempotency_key: Annotated[str | None, Header()] = None,
) -> str:
    key = (idempotency_key or "").strip()
    if not key:
        raise HTTPException(400, "Idempotency-Key header is required")
    if len(key) > 255:
        raise HTTPException(400, "Idempotency-Key must be at most 255 characters")
    return key


def _replay(row: asyncpg.Record, request_hash: str, response: Response) -> ClaimAcceptedResponse:
    if row["request_hash"] != request_hash:
        raise _conflict()
    response.headers["X-Idempotent-Replay"] = "true"
    return ClaimAcceptedResponse(claim_id=row["claim_id"], created_at=row["created_at"])


def _conflict() -> HTTPException:
    return HTTPException(409, "Idempotency-Key was already used with a different payload")


async def _health(request: Request, response: Response) -> HealthResponse:
    (postgres, pgvector), redis_ok = await asyncio.gather(
        db.check_health(request.app.state.pool), request.app.state.redis.ping()
    )
    healthy = postgres and pgvector and redis_ok
    if not healthy:
        response.status_code = 503
    return HealthResponse(
        status="ok" if healthy else "degraded",
        postgres="ok" if postgres else "error",
        pgvector="ok" if pgvector else "error",
        redis="ok" if redis_ok else "error",
    )


async def _create_claim(
    claim: ClaimCreate,
    request: Request,
    response: Response,
    idempotency_key: Annotated[str, Depends(require_idempotency_key)],
) -> ClaimAcceptedResponse:
    pool: asyncpg.Pool = request.app.state.pool
    redis: RedisClient = request.app.state.redis
    request_hash = claim.request_hash()
    claim_id = uuid4()

    owner_hash = await redis.acquire_idempotency(idempotency_key, request_hash, claim_id)
    if owner_hash is not None:
        if owner_hash != request_hash:
            raise _conflict()
        # An identical request got here first. Give it time to commit, then replay its result.
        for _ in range(_IN_FLIGHT_POLLS):
            existing = await db.find_by_idempotency_key(pool, idempotency_key)
            if existing is not None:
                return _replay(existing, request_hash, response)
            await asyncio.sleep(_IN_FLIGHT_POLL_SECONDS)
        # The owner probably died before committing. Carry on: the DB constraint is the arbiter.

    try:
        row = await db.insert_claim(
            pool,
            claim_id=claim_id,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            request_id=request.state.request_id,
            claim=claim,
        )
    except BaseException:
        await redis.release_idempotency(idempotency_key, request_hash, claim_id)
        raise

    if row is None:  # Redis had lost the key, but PostgreSQL still has the claim.
        existing = await db.find_by_idempotency_key(pool, idempotency_key)
        if existing is None:
            raise HTTPException(503, "Please retry", headers={"Retry-After": "1"})
        return _replay(existing, request_hash, response)

    await _enqueue(redis, claim_id)
    return ClaimAcceptedResponse(claim_id=claim_id, created_at=row["created_at"])


async def _enqueue(redis: RedisClient, claim_id: UUID) -> None:
    try:
        await redis.enqueue_claim(claim_id)
    except (RedisError, OSError):
        # The data is committed, so accept it. The worker's sweep will enqueue it later.
        _log(logging.ERROR, "enqueue_failed", claim_id=claim_id)


async def _upload_attachment(
    claim_id: UUID, request: Request, response: Response
) -> AttachmentResponse:
    pool: asyncpg.Pool = request.app.state.pool
    max_bytes: int = request.app.state.settings.max_upload_bytes

    # Checked before reading: parsing the form writes the whole body to disk. The server
    # never reads past the declared length. This is why `file` is not an UploadFile parameter.
    length = request.headers.get("Content-Length", "")
    if not length.isdecimal():
        raise HTTPException(411, "Content-Length header is required")
    if int(length) > max_bytes + _MULTIPART_OVERHEAD_BYTES:
        raise _too_large(max_bytes)
    if not await db.claim_exists(pool, claim_id):
        raise HTTPException(404, "Claim not found")

    async with request.form(max_files=1, max_fields=1) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(400, "Multipart field 'file' is required")
        data = await file.read()
    if len(data) > max_bytes:
        raise _too_large(max_bytes)

    try:
        stored = await asyncio.to_thread(request.app.state.storage.save, claim_id, data)
    except UnsupportedFileType as exc:
        raise HTTPException(415, str(exc)) from None
    row, created = await db.insert_attachment(
        pool,
        claim_id=claim_id,
        stored=stored,
        size=len(data),
        request_id=request.state.request_id,
    )
    if created:
        await _enqueue(request.app.state.redis, claim_id)
    else:
        response.headers["X-Idempotent-Replay"] = "true"
    return AttachmentResponse(**dict(row))


async def _submit_claim(
    claim_id: UUID,
    request: Request,
    response: Response,
    actor: Annotated[Actor, Depends(allow_intake)],
    rerun: bool = False,
) -> SubmitResponse:
    """Queue a claim for adjudication. Use rerun=true to decide it again, e.g. after new bills."""
    submission = await db.submit_claim(
        request.app.state.pool,
        claim_id,
        rerun=rerun,
        request_id=request.state.request_id,
        actor=actor,
    )
    if submission.outcome == "not_found":
        raise HTTPException(404, "Claim not found")
    if submission.outcome == "unknown_policy":
        raise HTTPException(422, "The claim's policy_id does not match a known policy")
    if submission.outcome == "closed":
        raise HTTPException(409, "Claim is decided or with SIU; an admin can reopen it")
    if submission.outcome == "already_decided":
        raise HTTPException(409, "Claim was already processed; use rerun=true to run it again")
    if submission.outcome == "in_progress":
        response.headers["X-Idempotent-Replay"] = "true"
    else:
        await _enqueue(request.app.state.redis, claim_id)
    assert submission.submitted_at is not None
    return SubmitResponse(claim_id=claim_id, submitted_at=submission.submitted_at)


def _too_large(max_bytes: int) -> HTTPException:
    return HTTPException(413, f"File exceeds the {max_bytes} byte limit")


async def _get_claim(
    claim_id: UUID, request: Request, actor: Annotated[Actor, Depends(allow_intake)]
) -> ClaimDetailResponse:
    found = await db.get_claim(request.app.state.pool, claim_id)
    if found is None:
        raise HTTPException(404, "Claim not found")
    if actor.role is Role.INTAKE:
        basic: dict[str, Any] = dict(found.claim) | {"risk_band": None, "queue_priority": None}
        return ClaimDetailResponse(
            **basic,
            restricted=True,
            adjudication=None,
            latest_run=None,
            latest_assessment=None,
            human_decisions=[],
            attachments=[AttachmentResponse(**dict(row)) for row in found.attachments],
            audit_events=[],
        )
    outcome = _outcome(found)
    return ClaimDetailResponse(
        **dict(found.claim),
        # A submit event is also in this stage, but has no outcome yet.
        adjudication=AdjudicationOutcome(outcome=outcome["status"], reason=outcome.get("reason"))
        if "status" in outcome
        else None,
        latest_run=AdjudicationRunResponse(**dict(found.latest_run)) if found.latest_run else None,
        latest_assessment=AssessmentResponse(**dict(found.latest_assessment))
        if found.latest_assessment
        else None,
        human_decisions=[HumanDecisionResponse(**dict(row)) for row in found.human_decisions],
        attachments=[AttachmentResponse(**dict(row)) for row in found.attachments],
        audit_events=[AuditEvent(**dict(event)) for event in found.events],
    )


def _outcome(view: db.ClaimView) -> dict[str, Any]:
    """Details of the latest adjudication event: its outcome, or a submit that is in progress."""
    details: dict[str, Any] = next(
        (event["details"] for event in reversed(view.events) if event["stage"] == "adjudication"),
        {},
    )
    return details


async def _get_packet(claim_id: UUID, request: Request) -> ClaimPacketResponse:
    """The full review packet: redacted evidence, policy grounding, fraud triage and decisions."""
    found = await db.get_packet(request.app.state.pool, claim_id)
    if found is None:
        raise HTTPException(404, "Claim not found")
    view, texts, run = found
    outcome = _outcome(view)
    adjudication = PacketAdjudication(
        outcome=outcome.get("status"), reason=outcome.get("reason")
    )
    clauses: list[RetrievedClause] = []
    if run is not None:
        raw = run["raw_response_redacted"]
        cited = set(run["cited_clause_ids"])
        adjudication = PacketAdjudication(
            **adjudication.model_dump(include={"outcome", "reason"}),
            **{k: run[k] for k in PacketAdjudication.model_fields if k in run},
            reasoning=raw.get("rationale"),
            provider_mode=provider_mode(run["model_name"]),
        )
        clauses = [
            RetrievedClause(**clause, cited=clause["clause_id"] in cited)
            for clause in raw.get("retrieved", [])
        ]
    claim = dict(view.claim)
    return ClaimPacketResponse(
        **{k: claim[k] for k in ClaimPacketResponse.model_fields if k in claim},
        evidence=PacketEvidence(
            redacted_narrative=claim["redacted_narrative"],
            redaction_summary=claim["redaction_summary"],
            attachments=[
                PacketAttachment(**dict(row), extracted_text_redacted=texts[row["attachment_id"]])
                for row in view.attachments
            ],
        ),
        policy=PolicyPanel(adjudication=adjudication, retrieved_clauses=clauses),
        review=ReviewPanel(
            latest_assessment=AssessmentResponse(**dict(view.latest_assessment))
            if view.latest_assessment
            else None,
            human_decisions=[HumanDecisionResponse(**dict(row)) for row in view.human_decisions],
            audit_events=[AuditEvent(**dict(event)) for event in view.events],
        ),
    )


async def _claim_audit(claim_id: UUID, request: Request) -> ClaimTrace:
    """The ordered trace of one claim, from intake to the human decision."""
    events = await db.get_audit_trail(request.app.state.pool, claim_id)
    if not events:
        raise HTTPException(404, "Claim not found")
    return build_trace(claim_id, events)


async def _replay_request(request_id: str, request: Request) -> ReplayResponse:
    """Find the claims a request touched, and return their full traces."""
    pool = request.app.state.pool
    claims = await db.find_claims_by_request(pool, request_id, _MAX_REPLAY_CLAIMS)
    if not claims:
        raise HTTPException(404, "No audit events for this request ID")
    return ReplayResponse(
        request_id=request_id,
        claims=[
            build_trace(claim_id, await db.get_audit_trail(pool, claim_id)) for claim_id in claims
        ],
    )


async def _review_queue(
    request: Request,
    status: Annotated[
        list[
            Literal[
                "PENDING_HUMAN_APPROVAL",
                "NEEDS_REDACTION_REVIEW",
                "ESCALATED_TO_SIU",
                "APPROVED",
                "REJECTED",
            ]
        ],
        Query(description="Escalated and decided claims are listed only when asked for."),
    ] = ["PENDING_HUMAN_APPROVAL", "NEEDS_REDACTION_REVIEW"],  # noqa: B006
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ReviewQueueItem]:
    """Claims waiting for a person: most urgent first, then oldest first."""
    rows = await db.list_review_queue(request.app.state.pool, statuses=status, limit=limit)
    return [ReviewQueueItem(**dict(row)) for row in rows]


async def _decide(
    claim_id: UUID,
    body: DecisionRequest,
    request: Request,
    actor: Annotated[Actor, Depends(require_role(Role.ADJUSTER, Role.SIU_REVIEWER, Role.ADMIN))],
) -> DecisionResponse:
    """Record a human decision. HIGH risk and SIU cases need an siu_reviewer or admin."""
    _refuse_pii("rationale", body.rationale, names=False)
    result = await db.record_decision(
        request.app.state.pool,
        claim_id,
        decision=body.decision,
        approved_amount=body.approved_amount,
        rationale=body.rationale,
        actor=actor,
        request_id=request.state.request_id,
    )
    if result.outcome == "not_found":
        raise HTTPException(404, "Claim not found")
    if result.outcome == "siu_required":
        raise HTTPException(403, "Requires role: siu_reviewer, admin")
    if result.outcome == "not_reviewable":
        raise HTTPException(409, f"Claim is {result.status}, not awaiting this decision")
    if result.outcome == "amount_too_high":
        raise HTTPException(422, "approved_amount exceeds the claimed amount")
    assert result.decision_id is not None and result.status is not None
    return DecisionResponse(
        claim_id=claim_id, status=result.status, decision_id=result.decision_id
    )


async def _reopen(
    claim_id: UUID,
    body: ReopenRequest,
    request: Request,
    actor: Annotated[Actor, Depends(require_role(Role.ADMIN))],
) -> StatusResponse:
    """Reopen an approved or rejected claim, so that it can be submitted again."""
    _refuse_pii("rationale", body.rationale, names=False)
    previous = await db.reopen_claim(
        request.app.state.pool,
        claim_id,
        rationale=body.rationale,
        actor=actor,
        request_id=request.state.request_id,
    )
    if previous is None:
        raise HTTPException(404, "Claim not found")
    if previous not in ("APPROVED", "REJECTED"):
        raise HTTPException(409, f"Claim is {previous}; only decided claims can be reopened")
    return StatusResponse(claim_id=claim_id, status="QUEUED_FOR_PROCESSING")


async def _override_redaction(
    claim_id: UUID,
    body: RedactionOverrideRequest,
    request: Request,
    actor: Annotated[Actor, Depends(require_role(Role.ADJUSTER, Role.ADMIN))],
) -> StatusResponse:
    """Replace redacted text that needs correcting. Submit the claim again afterwards."""
    corrections = {a.attachment_id: a.extracted_text_redacted for a in body.attachments}
    if len(corrections) != len(body.attachments):
        raise HTTPException(422, "Each attachment may be corrected only once")
    _refuse_pii("redacted_narrative", body.redacted_narrative)
    for text in corrections.values():
        _refuse_pii("extracted_text_redacted", text)
    outcome = await db.override_redaction(
        request.app.state.pool,
        claim_id,
        narrative=body.redacted_narrative,
        attachments=corrections,
        actor=actor,
        request_id=request.state.request_id,
    )
    if outcome == "not_found":
        raise HTTPException(404, "Claim not found")
    if outcome == "not_in_review":
        raise HTTPException(409, "Claim is not in NEEDS_REDACTION_REVIEW")
    if outcome == "unknown_attachment":
        raise HTTPException(422, "An attachment does not belong to this claim")
    await _enqueue(request.app.state.redis, claim_id)
    return StatusResponse(claim_id=claim_id, status="QUEUED_FOR_PROCESSING")


def _refuse_pii(field: str, text: str, *, names: bool = True) -> None:
    """These texts are shown and audited, so refuse any that visibly contain personal data."""
    if found := redactor.find_labelled(text, names=names):
        raise HTTPException(422, f"{field} appears to contain personal data: {', '.join(found)}")


async def _request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    supplied = request.headers.get("X-Request-ID", "")
    request_id = supplied if _REQUEST_ID.fullmatch(supplied) else str(uuid4())
    request.state.request_id = request_id
    started = time.perf_counter()
    error: str | None = None
    try:
        response = await call_next(request)
    except Exception as exc:
        # Log the type only: exception messages can quote claim data.
        error = type(exc).__name__
        response = JSONResponse({"detail": "Internal server error"}, status_code=500)
    response.headers["X-Request-ID"] = request_id
    _log(
        logging.ERROR if error else logging.INFO,
        "request",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
        **({"error": error} if error else {}),
    )
    return response


async def _validation_error(_: Request, exc: Exception) -> Response:
    """Like FastAPI's default 422, minus the echo of the submitted values."""
    assert isinstance(exc, RequestValidationError)
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    # json.dumps escapes to ASCII; JSONResponse would crash on field names with lone surrogates.
    return Response(json.dumps({"detail": errors}), 422, media_type="application/json")


async def _dependency_unavailable(_: Request, exc: Exception) -> JSONResponse:
    _log(logging.ERROR, "dependency_unavailable", error=type(exc).__name__)
    return JSONResponse(
        {"detail": "Service temporarily unavailable"}, 503, headers={"Retry-After": "5"}
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()  # type: ignore[call-arg]
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(config.log_level.upper())
    # Parsed here so that a malformed setting stops the API from starting.
    keys = config.auth_api_keys.get_secret_value() if config.auth_api_keys else ""
    keyring = KeyRing.parse(keys)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pool = await db.create_pool(config.database_url)
        app.state.redis = RedisClient(config)
        app.state.settings = config
        app.state.keyring = keyring
        app.state.storage = AttachmentStorage(config.storage_root)
        try:
            yield
        finally:
            await app.state.redis.close()
            await app.state.pool.close()

    app = FastAPI(title="ClaimGuard AI", version="1.0.0", lifespan=lifespan)
    app.middleware("http")(_request_context)
    app.add_exception_handler(RequestValidationError, _validation_error)
    for error in (RedisError, asyncpg.PostgresConnectionError, asyncpg.InterfaceError, OSError):
        app.add_exception_handler(error, _dependency_unavailable)

    app.get("/health", response_model=HealthResponse)(_health)
    limited = Depends(enforce_rate_limit)
    intake = [limited, Depends(allow_intake)]
    app.post(
        "/claims", status_code=202, response_model=ClaimAcceptedResponse, dependencies=intake
    )(_create_claim)
    app.post(
        "/claims/{claim_id}/attachments",
        status_code=202,
        response_model=AttachmentResponse,
        dependencies=intake,
        openapi_extra=_UPLOAD_OPENAPI,
    )(_upload_attachment)
    app.post(
        "/claims/{claim_id}/submit",
        status_code=202,
        response_model=SubmitResponse,
        dependencies=[limited],
    )(_submit_claim)
    app.get("/claims/{claim_id}", response_model=ClaimDetailResponse)(_get_claim)

    reviewer = Depends(require_role(Role.ADJUSTER, Role.SIU_REVIEWER, Role.ADMIN))
    app.get(
        "/claims/{claim_id}/packet", response_model=ClaimPacketResponse, dependencies=[reviewer]
    )(_get_packet)
    app.get("/claims/{claim_id}/audit", response_model=ClaimTrace, dependencies=[reviewer])(
        _claim_audit
    )
    app.get(
        "/audit/replay/{request_id}", response_model=ReplayResponse, dependencies=[reviewer]
    )(_replay_request)

    # Rate limited too, which slows down key guessing.
    app.get(
        "/review-queue",
        response_model=list[ReviewQueueItem],
        dependencies=[limited, reviewer],
    )(_review_queue)
    app.post(
        "/claims/{claim_id}/decision", response_model=DecisionResponse, dependencies=[limited]
    )(_decide)
    app.post(
        "/claims/{claim_id}/redaction-override",
        response_model=StatusResponse,
        dependencies=[limited],
    )(_override_redaction)
    app.post(
        "/claims/{claim_id}/reopen", response_model=StatusResponse, dependencies=[limited]
    )(_reopen)
    mount_workbench(app, config)
    return app
