"""Measures how many names in free text the redactor removes, and how much else it hides.

These names and sentences were not used to tune the redactor. Keep it that way: if you change
the redactor because of a failure here, replace the affected cases with new ones.

Measured when written: 92% of capitalised and 89% of lowercase names removed. The misses are mostly
names that are also ordinary words, such as "Banks" and "Hill".
"""

import re
from collections.abc import Callable

import pytest

from claimguard.ingestion import redactor

NAMES = """
Arjun Nair|Shreya Kulkarni|Gurpreet Kaur|Vikram Chauhan|Nandini Bose|Imran Qureshi
Chinedu Eze|Abena Owusu|Thabo Nkosi|Leila Haddad|Omar Benali|Mehmet Yilmaz|Dmitri Volkov
Agnieszka Nowak|Lars Eriksen|Giulia Conti|Javier Morales|Camila Duarte|Pierre Lefebvre
Li Meiling|Kenji Watanabe|Min-jun Park|Tran Van Duc|Putri Wulandari|Aoife Brennan
Hannah Fletcher|George Whitaker|Denise Jackson|Tyrone Banks|Rose Hill
""".replace("\n", "|").strip("|").split("|")

SENTENCES = [
    "The ambulance crew handed {} over to the hospital staff.",
    "According to {}, the traffic light was red when we crossed.",
    "I share the policy with {} and we both want this settled.",
    "{} slipped on the stairs and could not walk afterwards.",
    "The invoice was collected by {} on 2026-02-18.",
]

NO_NAMES = [
    "The Ford Focus was towed from Station Road to a garage in Pune after the collision.",
    "Fortis Hospital billed 5200.00 for Knee Arthroscopy under Spinal Block.",
    "Invoice No: EST-A-2026-0303, Policy No: POL-2001, Total Due: 1575.00",
    "Diagnosis: Chronic Kidney Disease, Stage 3, with Iron Deficiency.",
    "Discharge Summary: Patient stable, advised Bed Rest and Paracetamol.",
    "Front Windshield, Side Mirror and Head Lamp need replacement.",
    "Hyundai Service Centre confirmed the estimate on Tuesday, 3 February 2026.",
    "the roof leaked during heavy rain and the kitchen ceiling collapsed",
    "Exclusion EXCL-09 and CLAUSE-4.2 apply to Cosmetic Treatment.",
    "Axis Bank returned the cheque because the signature did not match.",
    "I was riding my Royal Enfield near Bandra when a truck hit me.",
    "Lab Tests: Complete Blood Count, Lipid Profile, Liver Function.",
    "The waiting period of 30 days ended before the incident in London.",
    "Consultation 180.00, Pharmacy 42.75, Nursing Charges 210.00",
    "We need the original receipts, the police report and the repair photos.",
]


def tokenise(kind: str, _: str) -> str:
    return f"{kind}#"


def redact(text: str) -> str:
    return redactor.redact({"text": text}, tokenise)["text"].text


@pytest.mark.parametrize(
    ("style", "minimum"), [(str, 0.90), (str.lower, 0.85)], ids=["capitalised", "lowercase"]
)
def test_names_in_free_text_are_removed(style: Callable[[str], str], minimum: float) -> None:
    leaked = []
    for name in NAMES:
        for sentence in SENTENCES:
            text = sentence.format(style(name))
            # Any part of the name left behind is a leak.
            if set(re.findall(r"[\w'-]+", redact(text))) & set(style(name).split()):
                leaked.append(text)
    total = len(NAMES) * len(SENTENCES)
    recall = 1 - len(leaked) / total
    print(f"recall {recall:.1%} ({len(leaked)} of {total} missed)")
    assert recall >= minimum, leaked


def test_text_without_names_is_left_alone() -> None:
    changed = [redact(text) for text in NO_NAMES if redact(text) != text]
    print(f"{len(changed)} of {len(NO_NAMES)} changed")
    assert changed == []
