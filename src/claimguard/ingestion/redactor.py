"""PII detection (regex + spaCy NER) and replacement with surrogate tokens.

Errs towards over-redaction. Labelled fields and structured identifiers are the reliable part.
Unlabelled names in free text can still be missed: tests/test_stage2_name_recall.py measures it.
"""

import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

Tokenise = Callable[[str, str], str]

# Highest priority first: decides the type when overlapping matches are merged.
_PRIORITY = ("EMAIL", "ID", "ACCOUNT", "DOB", "PHONE", "VEHICLE", "ADDRESS", "CLAIMANT", "PERSON")
_NAME_TYPES = ("CLAIMANT", "PERSON")

_DATE = (
    r"(?:\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})"
)
_CODE = r"[A-Za-z0-9]+(?:[ -]?[A-Za-z]{0,3}\d[A-Za-z0-9]*)*"
_NUMBER_WORD = r"(?:\s*(?:number|no|num|#))?\.?"

# Each pattern's `v` group is the value to redact.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kind, re.compile(pattern))
    for kind, pattern in (
        ("EMAIL", r"(?P<v>[\w.+%-]+\s?@\s?[\w-]+(?:\.[\w-]+)+)"),
        ("EMAIL", r"(?i)\be-?mail(?:\s+address)?\s*[:;]\s*(?P<v>\S+)"),
        ("DOB", rf"(?i)\b(?:dob|d\.o\.b\.?|date of birth|birth\s?date|born(?: on)?)\s*[:;]?\s*(?P<v>{_DATE})"),
        # National IDs: US SSN, Indian Aadhaar and PAN.
        ("ID", r"\b(?P<v>\d{3}[- ]\d{2}[- ]\d{4})\b"),
        ("ID", r"(?<![\d-])(?P<v>\d{4}[ -]\d{4}[ -]\d{4})(?![ -]?\d)"),
        ("ID", r"\b(?P<v>[A-Z]{5}\d{4}[A-Z])\b"),
        (
            "ID",
            r"(?i)\b(?:ssn|social security|national id|aadhaa?r|passport|pan|(?:driver'?s?|driving) licen[cs]e"
            rf"|(?:member|patient|customer|subscriber|employee) id){_NUMBER_WORD}\s*(?:[:;]|is)?\s*(?P<v>{_CODE})",
        ),
        ("ID", rf"(?im)^\s*id{_NUMBER_WORD}\s*[:;]\s*(?P<v>{_CODE})"),
        ("ACCOUNT", r"\b(?P<v>[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?)\b"),
        ("ACCOUNT", rf"(?i)\b(?:bank |savings )?(?:account|acct|a/c|iban|card){_NUMBER_WORD}\s*(?:[:;]|is)?\s*(?P<v>{_CODE})"),
        ("ACCOUNT", r"(?<![\d.-])(?P<v>\d{4}(?:[ -]?\d{4}){2}[ -]?\d{1,7})(?![\d.])"),
        ("PHONE", r"(?<![\w-])(?P<v>(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4})(?![\w-])"),
        ("PHONE", r"(?<![\w-])(?P<v>(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5})(?![\w-])"),
        ("PHONE", r"(?<!\w)(?P<v>\+\d{1,3}(?:[ .-]?\d{2,5}){2,5})\b"),
        ("PHONE", rf"(?i)\b(?:phone|telephone|tel|mobile|cell|contact|fax){_NUMBER_WORD}\s*[:;]\s*(?P<v>[+(]?\d[\d ().-]{{5,}}\d)"),
        ("VEHICLE", r"\b(?P<v>(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-HJ-NPR-Z0-9]{17})\b"),
        ("VEHICLE", rf"(?i)\b(?:vin|(?:licen[cs]e|number) plate|plate|vehicle reg(?:istration)?){_NUMBER_WORD}\s*[:;]\s*(?P<v>{_CODE})"),
        ("ADDRESS", r"(?i)\baddress\s*[:;]\s*(?P<v>[^\n@]+)(?=\n|$)"),
        (
            "ADDRESS",
            r"\b(?P<v>\d{1,5}[A-Z]?\s+(?:[A-Z][\w'.]*\s+){1,3}"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Boulevard|Blvd|Court|Ct)\b\.?)",
        ),
        # Any other long bare number.
        ("ID", r"(?<![\w.#-])(?P<v>\d{9,18})(?![\w.-])"),
    )
)  # fmt: skip

_INVOICE_NUMBER = re.compile(
    r"(?i)\b(?:invoice|bill|receipt|estimate)[ \t]*(?:number|no|num|#)?[ \t]*[.:#]+[ \t]*(?P<v>\d+)\b"
)

# Only initials and titles keep their full stop. After any other word it ends the sentence.
_DOTTED = r"(?:[^\W\d_]|(?i:Dr|Mr|Mrs|Ms|Jr|Sr|St))\."
_WORD = rf"(?:{_DOTTED}|[^\W\d_][\w'’-]*)"
_CAPITALISED = rf"(?:(?![a-z]){_DOTTED}|[^\W\d_a-z][\w'’-]*)"
_NAME = rf"{_CAPITALISED}(?:[ \t]+(?:(?:de|der|van|von|bin|al|la|du)[ \t]+)*{_CAPITALISED}){{0,3}}"
# Uncapitalised names are accepted only where the context leaves little doubt.
_FIELD_NAME = rf"{_NAME}|{_WORD}(?:[ \t]+{_WORD}){{1,2}}(?=[ \t]*$)"
_NAME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "CLAIMANT",
        re.compile(
            r"(?m)\b(?i:patient|claimant|insured|policy\s?holder|customer|member|account holder"
            rf"|beneficiary|bill(?:ed)? to|vehicle owner)(?i:\s+name)?\s*[:;][ \t]*(?P<v>{_FIELD_NAME})"
        ),
    ),
    ("CLAIMANT", re.compile(rf"(?m)^\s*(?i:(?:full |first |last )?name)\s*[:;][ \t]*(?P<v>{_FIELD_NAME})")),
    ("CLAIMANT", re.compile(rf"\b(?i:name is)\s+(?P<v>{_NAME}|{_WORD}(?:\s+{_WORD})?)")),
    (
        "PERSON",
        re.compile(
            r"\b(?i:attending physician|physician|doctor|surgeon|technician|mechanic|adjuster"
            rf"|witness|driver)\s*[:;]\s*(?P<v>{_NAME})"
        ),
    ),
    # Contexts where only a person fits. NER sometimes labels these names as firms or places.
    (
        "PERSON",
        re.compile(
            r"\b(?i:my|his|her|their|our)\s+(?i:(?:late|elder|older|younger|eldest|youngest)\s+)?"
            r"(?i:wife|husband|spouse|partner|son|daughter|child|brother|sister|mother|father"
            r"|parent|uncle|aunt|cousin|nephew|niece|grandmother|grandfather|friend|colleague"
            rf"|neighbou?r|roommate|co-?worker),?\s+(?P<v>{_NAME})"
        ),
    ),
    (
        "PERSON",
        re.compile(rf"\b(?i:witnessed|signed|driven|accompanied) by\s+(?P<v>{_NAME})"),
    ),
    ("PERSON", re.compile(rf"\b(?P<v>{_CAPITALISED}(?:[ \t]+{_CAPITALISED}){{1,2}}),\s+who\b")),
    ("PERSON", re.compile(rf"\b(?:Dr|DR|Mr|MR|Mrs|MRS|Ms|MS)\b\.?\s+(?P<v>{_NAME})")),
)

_TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof"}
# Words that end a name: OCR puts neighbouring fields on one line, and NER mislabels bill terms.
_NOT_NAMES = frozenset(
    """
    a account address admitted age amount an anaesthesia and anesthesia approved at attending auto bank bill billing born
    brake bumper by card care charge charges claim claimant claims clinic consultation contact
    cost customer damage date denied department description details diagnosis dob doctor due email
    estimate file for fracture from general gender health hospital id insurance insured invoice is
    items item labor labour lab license life md medical medicine member mobile name national no
    number of on paint parts patient payment pharmacy phone physician plate policy policyholder
    procedure provider qty quantity radiology rear rate receipt repair replacement room service
    services sex signed ssn state statement status subtotal supplies surgery tax technician tel
    the therapy to total treatment unit vehicle vin visit was who with x-ray xray
    """.split()
)

_FIRM_WORDS = frozenset(
    """
    associates autos bank brothers centre center co college company corp diagnostics enterprises
    garage group hospitals inc industries institute labs limited llc llp ltd motors nursing pvt
    road school services solutions sons street towers trust university works
    """.split()
)


@dataclass(frozen=True)
class Entity:
    type: str
    value: str
    token: str


@dataclass(frozen=True)
class Redaction:
    text: str
    entities: tuple[Entity, ...]
    # Number of replacements per entity type.
    counts: dict[str, int]


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    type: str
    value: str


# Name parts that are also everyday words. In lowercase they are left alone, so that a claimant
# called Bill Banks does not blank out every mention of a bill.
_ORDINARY_WORDS = frozenset(
    """
    august banks bill bush can carpenter chase church cook cross day dean drew ford frank grace
    grant green hill hope hunter joy june king lane long love mark may miller park paul pat penny
    price rich rob rose stone summer sue taylor van walker ward west white will winter wood young
    """.split()
)
_TOKEN = re.compile(r"\b[A-Z_]+#[0-9A-F]{12}\b")


def redact(
    texts: Mapping[str, str], tokenise: Tokenise, claimant_name: str | None = None
) -> dict[str, Redaction]:
    """Redact related texts together, so a name found in one is removed from all of them.

    claimant_name is removed wherever it appears, whether or not detection would find it.
    """
    detected = {scope: list(_detect(text)) for scope, text in texts.items()}
    declared = [_Span(0, 0, "CLAIMANT", claimant_name)] if claimant_name else []
    known = _known_values([*declared, *(span for spans in detected.values() for span in spans)])
    any_case = _lowercase_parts(claimant_name)
    return {
        scope: _replace(
            text, [*detected[scope], *_find_known(text, known, any_case)], known, tokenise
        )
        for scope, text in texts.items()
    }


def scrub(
    text: str,
    known_values: Iterable[tuple[str, str]],
    tokenise: Tokenise,
    claimant_name: str | None = None,
) -> str:
    """Replace every already-known (type, value) in text. Runs no detection of its own."""
    known = _known_values([_Span(0, 0, kind, value) for kind, value in known_values])
    any_case = _lowercase_parts(claimant_name)
    return _replace(text, list(_find_known(text, known, any_case)), known, tokenise).text


def find_residual(text: str) -> dict[str, int]:
    """Count PII still detectable in redacted text, by type. Surrogate tokens do not count."""
    # A same-length mask keeps the surrounding text in place for the patterns.
    masked = _TOKEN.sub(lambda match: "\u2588" * len(match.group()), text)
    spans = [span for span in _detect(masked) if any(c.isalnum() for c in span.value)]
    # Overlapping matches are one finding, reported as the highest-priority type.
    found = Counter(
        min((span.type for span in group), key=_PRIORITY.index) for _, _, group in _merge(spans)
    )
    return dict(sorted(found.items()))


def find_labelled(text: str, *, names: bool = True) -> list[str]:
    """Types of PII found by patterns alone. Fast, but misses names without a label or title."""
    masked = _TOKEN.sub(lambda match: "\u2588" * len(match.group()), text)
    spans = _match_patterns(masked, names=names)
    return sorted({span.type for span in spans if any(c.isalnum() for c in span.value)})


def strip_tokens(text: str) -> str:
    """Drop surrogate tokens, which carry no meaning for search."""
    return _TOKEN.sub(" ", text)


def _lowercase_parts(claimant_name: str | None) -> frozenset[str]:
    return frozenset(_fold(claimant_name or "").split()) - _ORDINARY_WORDS


@lru_cache(maxsize=1)
def _ner() -> Any:
    # Imported here because the API uses this module without NER, and spaCy is large.
    import spacy

    return spacy.load("en_core_web_lg", exclude=["parser", "tagger", "attribute_ruler", "lemmatizer"])


def _detect(text: str) -> Iterator[_Span]:
    yield from _match_patterns(text)
    for start, end in _find_people(text):
        for line in text[start:end].splitlines(keepends=True):
            yield from _name_span(text, start, start + len(line), "PERSON")
            start += len(line)


def _match_patterns(text: str, *, names: bool = True) -> Iterator[_Span]:
    invoices = {match.start("v") for match in _INVOICE_NUMBER.finditer(text)}
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            value = match["v"].rstrip(" .,;")
            # A long invoice number is not personal, and fraud checks need it.
            if match.start("v") in invoices and value.isdigit():
                continue
            # Identifiers always contain a digit; this rejects "card payment" and similar.
            if value and (kind in ("EMAIL", "ADDRESS") or any(c.isdigit() for c in value)):
                yield _Span(match.start("v"), match.start("v") + len(value), kind, value)
    for kind, pattern in _NAME_PATTERNS if names else ():
        for match in pattern.finditer(text):
            yield from _name_span(text, match.start("v"), match.end("v"), kind)


def _find_people(text: str) -> Iterator[tuple[int, int]]:
    for entity in _ner()(text).ents:
        if entity.label_ == "PERSON":
            yield entity.start_char, entity.end_char
        elif entity.label_ in ("ORG", "GPE") and _looks_like_unknown_name(entity):
            yield entity.start_char, entity.end_char


def _looks_like_unknown_name(entity: Any) -> bool:
    """Two or three words, at least one unknown to the model: likelier a person than a firm."""
    words = [token for token in entity if token.is_alpha]
    return (
        len(words) == len(entity)
        and 2 <= len(words) <= 3
        and any(token.is_oov for token in words)
        and not any(token.lower_ in _NOT_NAMES or token.lower_ in _FIRM_WORDS for token in words)
    )


def _name_span(text: str, start: int, end: int, kind: str) -> Iterator[_Span]:
    """Trim titles and trailing field labels, then yield what is left if it looks like a name."""
    words = list(re.finditer(r"[^\s,:;|]+", text[start:end]))
    while words and words[0].group().rstrip(".").lower() in _TITLES:
        words.pop(0)
    kept: list[re.Match[str]] = []
    for word in words:
        bare = word.group().strip(".'’()").lower()
        if bare in _NOT_NAMES or any(c.isdigit() for c in bare) or not bare:
            break
        kept.append(word)
    if not kept:
        return
    first, last = start + kept[0].start(), start + kept[-1].end()
    value = text[first:last].rstrip(".'’")
    if sum(c.isalpha() for c in value) >= 2:
        yield _Span(first, first + len(value), kind, value)


def _known_values(spans: Iterable[_Span]) -> dict[str, tuple[str, str]]:
    """Map every string that must disappear to its (type, canonical value)."""
    known: dict[str, tuple[str, str]] = {}
    names: dict[str, str] = {}
    for span in sorted(spans, key=lambda s: _PRIORITY.index(s.type)):
        key = _fold(span.value)
        if span.type in _NAME_TYPES:
            names.setdefault(key, span.type)
        if len(key) >= 4 or span.type in _NAME_TYPES:
            known.setdefault(key, (span.type, span.value))

    # "Whitfield" means the same person as "Jordan Whitfield", unless two people share it.
    owners: dict[str, set[str]] = {}
    for name in names:
        parts = name.split()
        if len(parts) > 1:
            for part in parts:
                if len(part.strip(".")) >= 3:
                    owners.setdefault(part, set()).add(name)
    for part, full_names in owners.items():
        if len(full_names) == 1:
            known[part] = known[next(iter(full_names))]
        else:
            known.setdefault(part, ("PERSON", part.title()))
    return known


def _find_known(
    text: str, known: Mapping[str, tuple[str, str]], any_case: frozenset[str]
) -> Iterator[_Span]:
    if not known:
        return
    alternatives = "|".join(
        r"\s+".join(re.escape(word) for word in key.split())
        for key in sorted(known, key=len, reverse=True)
    )
    for match in re.finditer(rf"(?<!\w)(?:{alternatives})(?!\w)", text, re.IGNORECASE):
        kind, value = known.get(_fold(match.group()), ("PERSON", match.group()))
        # A single name part must be capitalised: "Grant" is a name, "grant" is a verb.
        # Parts of the declared claimant name are the exception.
        found = _fold(match.group())
        if (
            kind in _NAME_TYPES
            and match.group().islower()
            and " " not in found
            and found != _fold(value)
            and found not in any_case
        ):
            continue
        yield _Span(match.start(), match.end(), kind, value)


def _replace(
    text: str,
    spans: list[_Span],
    known: Mapping[str, tuple[str, str]],
    tokenise: Tokenise,
) -> Redaction:
    entities: dict[str, Entity] = {}
    counts: Counter[str] = Counter()
    pieces: list[str] = []
    position = 0
    for start, end, members in _merge(spans):
        best = min(members, key=lambda s: (_PRIORITY.index(s.type), s.start - s.end))
        covers_all = best.start == start and best.end == end
        # Partly overlapping matches are redacted as one, so no fragment is left behind.
        value = best.value if covers_all else text[start:end]
        kind, value = known.get(_fold(value), (best.type, value))
        token = tokenise(kind, value)
        entities.setdefault(token, Entity(kind, value, token))
        counts[kind] += 1
        pieces += [text[position:start], token]
        position = end
    pieces.append(text[position:])
    return Redaction("".join(pieces), tuple(entities.values()), dict(sorted(counts.items())))


def _merge(spans: list[_Span]) -> Iterator[tuple[int, int, list[_Span]]]:
    group: list[_Span] = []
    end = 0
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if group and span.start >= end:
            yield group[0].start, end, group
            group = []
        end = max(end, span.end) if group else span.end
        group.append(span)
    if group:
        yield group[0].start, end, group


def _fold(value: str) -> str:
    return " ".join(value.casefold().split())
