"""Deterministic fraud rules. No I/O and no AI: the same input always gives the same result."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

Band = Literal["LOW", "MEDIUM", "HIGH"]

_PRIORITY = {"LOW": "NORMAL", "MEDIUM": "ELEVATED", "HIGH": "URGENT"}
_ACTION = {"LOW": "NO_FRAUD_FLAGS", "MEDIUM": "REVIEW", "HIGH": "ESCALATE_SIU"}
# Just below round approval limits.
_THRESHOLD_RANGES = (
    (Decimal("47500"), Decimal("49999.99")),
    (Decimal("95000"), Decimal("99999.99")),
)
_MAX_BILL_GAP_DAYS = 30
_MAX_TOTAL_DIFFERENCE = Decimal("0.10")

_INVOICE = re.compile(
    r"(?i)\b(?:invoice|bill|receipt|estimate)[ \t]*(?:number|no|num|id|#)?[ \t]*[.:#]+[ \t]*"
    r"(?P<id>[A-Z0-9][A-Z0-9/-]{3,40})"
)
_DATE_LABEL = re.compile(
    r"(?im)\b(?:(?:service|invoice|bill|billing|admission|repair|estimate) date|date of service"
    r"|^\s*date)\s*[:.]*\s*(?P<date>[A-Za-z0-9][A-Za-z0-9 ,./-]{5,24})"
)
_TOTAL = re.compile(
    r"(?i)(?<!sub )(?<!sub-)\b(?P<label>grand total|total due|amount due|balance due|total amount"
    r"|total payable|total)\b[^\d\n]{0,15}(?P<amount>\d[\d,]*(?:\.\d{1,2})?)"
)


@dataclass(frozen=True)
class Policy:
    status: str
    effective_from: date
    effective_to: date | None


@dataclass(frozen=True)
class Duplicates:
    """Other claims that share an artefact with this one."""

    file_claims: tuple[str, ...] = ()
    invoice_claims: tuple[str, ...] = ()


@dataclass(frozen=True)
class TriageInput:
    incident_date: date
    claimed_amount: Decimal
    policy: Policy | None
    bill_texts: Sequence[str] = ()
    duplicates: Duplicates = Duplicates()


@dataclass(frozen=True)
class RuleHit:
    rule: str
    severity: Literal["MEDIUM", "HIGH"]
    points: int
    # Shown to reviewers and audited, so it must never hold personal data.
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Assessment:
    band: Band
    score: int
    priority: str
    recommended_action: str
    hits: tuple[RuleHit, ...]


def assess(data: TriageInput) -> Assessment:
    checks = (
        _policy_inactive_or_out_of_range(data),
        _early_loss(data),
        _threshold_proximity(data),
        _duplicate(data),
        _cross_document_mismatch(data),
    )
    return score(tuple(hit for hit in checks if hit))


def score(hits: tuple[RuleHit, ...]) -> Assessment:
    total = sum(hit.points for hit in hits)
    band: Band = "LOW"
    if total >= 60 or any(hit.severity == "HIGH" for hit in hits):
        band = "HIGH"
    elif total >= 25:
        band = "MEDIUM"
    return Assessment(band, total, _PRIORITY[band], _ACTION[band], hits)


def _policy_inactive_or_out_of_range(data: TriageInput) -> RuleHit | None:
    policy = data.policy
    if policy is None:
        reason = "policy_not_found"
    elif policy.status != "ACTIVE":
        reason = "policy_not_active"
    elif data.incident_date < policy.effective_from:
        reason = "incident_before_policy_start"
    elif policy.effective_to and data.incident_date > policy.effective_to:
        reason = "incident_after_policy_end"
    else:
        return None
    return RuleHit("POLICY_INACTIVE_OR_OUT_OF_RANGE", "HIGH", 60, {"reason": reason})


def _early_loss(data: TriageInput) -> RuleHit | None:
    if data.policy is None:
        return None
    days = (data.incident_date - data.policy.effective_from).days
    detail = {"days_after_policy_start": days}
    if 0 <= days <= 7:
        return RuleHit("EARLY_LOSS_30D", "HIGH", 50, detail)
    if 8 <= days <= 30:
        return RuleHit("EARLY_LOSS_30D", "MEDIUM", 25, detail)
    return None


def _threshold_proximity(data: TriageInput) -> RuleHit | None:
    for low, high in _THRESHOLD_RANGES:
        if low <= data.claimed_amount <= high:
            detail = {"claimed_amount": str(data.claimed_amount), "range": f"{low}-{high}"}
            return RuleHit("THRESHOLD_PROXIMITY", "MEDIUM", 25, detail)
    return None


def _duplicate(data: TriageInput) -> RuleHit | None:
    found = data.duplicates
    if not found.file_claims and not found.invoice_claims:
        return None
    detail = {
        "same_file_claims": list(found.file_claims),
        "same_invoice_claims": list(found.invoice_claims),
    }
    return RuleHit("DUPLICATE_INVOICE_OR_FILE", "HIGH", 60, detail)


def _cross_document_mismatch(data: TriageInput) -> RuleHit | None:
    problems: list[dict[str, Any]] = []
    for text in data.bill_texts:
        # An ambiguous date such as 03/04/2026 counts only if every reading of it is a problem.
        readings = bill_dates(text)
        if readings and all(_bad_bill_date(day, data) for day in readings):
            problems.append({"check": "bill_date", "bill_date": str(readings[0])})

    totals = [total for text in data.bill_texts if (total := bill_total(text)) is not None]
    if totals:
        difference = sum(totals) - data.claimed_amount
        # If a bill has no readable total, the sum is only a minimum, so ignore a shortfall.
        complete = len(totals) == len(data.bill_texts)
        if (abs(difference) if complete else difference) > (
            data.claimed_amount * _MAX_TOTAL_DIFFERENCE
        ):
            problems.append({"check": "bill_total", "billed": str(sum(totals))})
    if not problems:
        return None
    return RuleHit("CROSS_DOC_MISMATCH", "MEDIUM", 30, {"problems": problems})


def _bad_bill_date(day: date, data: TriageInput) -> bool:
    if data.policy and day < data.policy.effective_from:
        return True
    return abs((day - data.incident_date).days) > _MAX_BILL_GAP_DAYS


def invoice_ids(text: str) -> set[str]:
    """Labelled invoice numbers, normalised so that common OCR confusions still match."""
    return {
        normalise_invoice(match["id"])
        for match in _INVOICE.finditer(text)
        if any(c.isdigit() for c in match["id"])
    }


def normalise_invoice(value: str) -> str:
    # The letters O, I and L look like 0, 1 and 1. Keep in step with the SQL in mcp_server.
    return re.sub(r"[^A-Z0-9]", "", value.upper()).translate(str.maketrans("OIL", "011"))


def bill_dates(text: str) -> list[date]:
    """Possible readings of the first labelled bill date, or an empty list."""
    for match in _DATE_LABEL.finditer(text):
        raw = match["date"].strip()
        readings = []
        for pattern, formats in (
            (r"\d{4}-\d{1,2}-\d{1,2}", ("%Y-%m-%d",)),
            (r"\d{1,2}[/.-]\d{1,2}[/.-]\d{4}", ("%d/%m/%Y", "%m/%d/%Y")),
            (r"\d{1,2} [A-Za-z]{3,9},? \d{4}", ("%d %b %Y", "%d %B %Y")),
            (r"[A-Za-z]{3,9} \d{1,2},? \d{4}", ("%b %d %Y", "%B %d %Y")),
        ):
            found = re.match(pattern, raw)
            if not found:
                continue
            value = found.group().replace(",", "")
            if "%d/" in formats[0]:
                value = re.sub(r"[.-]", "/", value)
            for form in formats:
                try:
                    day = datetime.strptime(value, form).date()
                except ValueError:
                    continue
                if day not in readings:
                    readings.append(day)
            break
        if readings:
            return readings
    return []


def bill_total(text: str) -> Decimal | None:
    """The bill's final total: the last specific label, such as "Total Due", else plain "Total"."""
    matches = list(_TOTAL.finditer(text))
    specific = [match for match in matches if match["label"].lower() != "total"]
    chosen = (specific or matches)[-1:]
    return Decimal(chosen[0]["amount"].replace(",", "")) if chosen else None
