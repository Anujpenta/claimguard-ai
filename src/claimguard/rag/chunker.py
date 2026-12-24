"""Split policy documents into one chunk per clause."""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

_HEADING = re.compile(r"^## +(?P<id>(?:CLAUSE-\d+(?:\.\d+)*|EXCL-\d+)) +(?P<title>\S.*)$", re.M)


@dataclass(frozen=True)
class Clause:
    clause_id: str
    title: str
    content: str


@dataclass(frozen=True)
class PolicyDocument:
    policy_ids: tuple[str, ...]
    product_type: str
    version: str
    effective_from: date
    effective_to: date | None
    title: str
    clauses: tuple[Clause, ...]


def load_policy(path: Path) -> PolicyDocument:
    return parse_policy(path.read_text(encoding="utf-8"))


def parse_policy(text: str) -> PolicyDocument:
    """Parse `key: value` front matter followed by `## CLAUSE-1.1 Title` sections."""
    parts = text.split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError("Policy must start with front matter between --- lines")
    meta = dict(line.split(": ", 1) for line in parts[1].strip().splitlines())
    ends = meta.get("effective_to")
    return PolicyDocument(
        policy_ids=tuple(item.strip() for item in meta["policy_ids"].split(",")),
        product_type=meta["product_type"],
        version=meta["version"],
        effective_from=date.fromisoformat(meta["effective_from"]),
        effective_to=date.fromisoformat(ends) if ends else None,
        title=meta["title"],
        clauses=_split_clauses(parts[2]),
    )


def _split_clauses(body: str) -> tuple[Clause, ...]:
    headings = list(_HEADING.finditer(body))
    # A mistyped heading would silently merge its text into the clause before it.
    if len(headings) != len(re.findall(r"^#+ ", body, re.M)) or not headings:
        raise ValueError("Every heading must look like '## CLAUSE-1.1 Title' or '## EXCL-01 Title'")
    clauses = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        content = " ".join(body[heading.end() : end].split())
        if not content:
            raise ValueError(f"{heading['id']} has no text")
        clauses.append(Clause(heading["id"], heading["title"].strip(), content))
    if len({clause.clause_id for clause in clauses}) != len(clauses):
        raise ValueError("Clause IDs must be unique within a policy")
    return tuple(clauses)
