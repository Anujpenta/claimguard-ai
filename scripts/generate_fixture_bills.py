"""Generate the synthetic bills in fixtures/bills/. Every person and identifier is fictitious.

Usage: python scripts/generate_fixture_bills.py
"""

import hashlib
import io
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "bills"
PAGE = (1240, 1754)  # A4 at 150 dpi
SPECKLE_FRACTION = 0.004
CREATED = datetime(2026, 1, 1, tzinfo=UTC)  # Fixed, so output is reproducible.

BILLS: list[dict[str, Any]] = [
    {
        "name": "bill_health_clean_01",
        "claim_type": "HEALTH",
        "rotation_degrees": 0.0,
        "title": "Northgate Community Clinic",
        "lines": [
            "MEDICAL INVOICE",
            "Invoice No: INV-H-2026-0101",
            "Service Date: 2026-01-15",
            "Policy No: POL-1001",
            "",
            "Patient: Jordan Whitfield",
            "Date of Birth: 1984-03-12",
            "Member ID: SYN-900-12-3456",
            "Phone: (202) 555-0143",
            "Email: jordan.whitfield@example.org",
            "Address: 14 Alder Lane, Springfield",
            "Attending Physician: Dr. Elena Marsh",
            "",
            "Diagnosis: Closed fracture of left wrist",
            "Consultation 180.00",
            "X-ray imaging 320.50",
            "Splint and supplies 750.00",
            "Total Due: 1250.50",
            "Refund Account: 9000 1111 2222 3333",
        ],
        "pii": {
            "CLAIMANT": ["Jordan Whitfield"],
            "PERSON": ["Elena Marsh"],
            "DOB": ["1984-03-12"],
            "ID": ["SYN-900-12-3456"],
            "PHONE": ["(202) 555-0143"],
            "EMAIL": ["jordan.whitfield@example.org"],
            "ADDRESS": ["14 Alder Lane, Springfield"],
            "ACCOUNT": ["9000 1111 2222 3333"],
        },
        "facts": ["INV-H-2026-0101", "2026-01-15", "POL-1001", "fracture of left wrist", "1250.50"],
    },
    {
        "name": "bill_health_noisy_02",
        "claim_type": "HEALTH",
        "rotation_degrees": -2.4,
        "title": "Riverside Day Hospital",
        "lines": [
            "MEDICAL INVOICE",
            "Invoice No: INV-H-2026-0202",
            "Service Date: 2026-02-03",
            "Policy No: POL-1002",
            "",
            "Patient: Priya Raman",
            "Date of Birth: 1991-07-25",
            "National ID: 900-45-6789",
            "Phone: (202) 555-0178",
            "Email: priya.raman@example.org",
            "Attending Physician: Dr. Samuel Okoro",
            "",
            "Diagnosis: Acute appendicitis",
            "Surgery 2400.00",
            "Room charges 600.00",
            "Total Due: 3000.00",
        ],
        "pii": {
            "CLAIMANT": ["Priya Raman"],
            "PERSON": ["Samuel Okoro"],
            "DOB": ["1991-07-25"],
            "ID": ["900-45-6789"],
            "PHONE": ["(202) 555-0178"],
            "EMAIL": ["priya.raman@example.org"],
        },
        "facts": ["INV-H-2026-0202", "2026-02-03", "POL-1002", "Acute appendicitis", "3000.00"],
    },
    {
        "name": "bill_auto_noisy_03",
        "claim_type": "AUTO",
        "rotation_degrees": 1.9,
        "title": "Harbour Road Auto Repair",
        "lines": [
            "REPAIR ESTIMATE",
            "Invoice No: EST-A-2026-0303",
            "Service Date: 2026-02-18",
            "Policy No: POL-2001",
            "",
            "Customer: Marcus Delgado",
            "Phone: (202) 555-0196",
            "Email: marcus.delgado@example.org",
            "License Plate: SYN 4821",
            "Technician: Hannah Brooks",
            "",
            "Damage: Rear bumper and tail lamp",
            "Parts 890.00",
            "Labour 410.00",
            "Paint 275.00",
            "Total Due: 1575.00",
        ],
        "pii": {
            "CLAIMANT": ["Marcus Delgado"],
            "PERSON": ["Hannah Brooks"],
            "PHONE": ["(202) 555-0196"],
            "EMAIL": ["marcus.delgado@example.org"],
            "VEHICLE": ["SYN 4821"],
        },
        "facts": ["EST-A-2026-0303", "2026-02-18", "POL-2001", "Rear bumper", "1575.00"],
    },
]


def new_pdf() -> FPDF:
    pdf = FPDF(format="A4")
    pdf.set_creation_date(CREATED)
    pdf.set_auto_page_break(False)
    pdf.add_page()
    return pdf


def write_digital_pdf(bill: dict[str, Any], path: Path) -> None:
    pdf = new_pdf()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 14, bill["title"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=12)
    for line in bill["lines"]:
        pdf.cell(0, 9, line, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def draw_scan(bill: dict[str, Any]) -> Image.Image:
    """Render the bill as a skewed, speckled greyscale scan."""
    page = Image.new("L", PAGE, 255)
    draw = ImageDraw.Draw(page)
    draw.text((110, 110), bill["title"], font=ImageFont.load_default(44), fill=20)
    font = ImageFont.load_default(30)
    for row, line in enumerate(bill["lines"]):
        draw.text((110, 210 + row * 58), line, font=font, fill=20)
    page = page.rotate(bill["rotation_degrees"], resample=Image.Resampling.BICUBIC, fillcolor=255)

    rng = random.Random(bill["name"])
    pixels = page.load()
    assert pixels is not None
    for _ in range(int(PAGE[0] * PAGE[1] * SPECKLE_FRACTION)):
        pixels[rng.randrange(PAGE[0]), rng.randrange(PAGE[1])] = rng.choice((0, 90, 255))
    return page


def write_scans(bill: dict[str, Any], png: Path, pdf_path: Path) -> None:
    buffer = io.BytesIO()
    draw_scan(bill).save(buffer, "PNG", optimize=True)
    png.write_bytes(buffer.getvalue())
    pdf = new_pdf()  # Image only: there is no embedded text to extract.
    pdf.image(buffer, x=0, y=0, w=210, h=297)
    pdf.output(str(pdf_path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for bill in BILLS:
        pdf, png = OUT / f"{bill['name']}.pdf", OUT / f"{bill['name']}.png"
        if bill["rotation_degrees"]:
            write_scans(bill, png, pdf)
            files = [pdf, png]
        else:
            write_digital_pdf(bill, pdf)
            files = [pdf]
        for file in files:
            entries.append(
                {
                    "file": file.name,
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    "scanned": bool(bill["rotation_degrees"]),
                    **{k: bill[k] for k in ("claim_type", "rotation_degrees", "pii", "facts")},
                }
            )
    manifest = {"note": "Synthetic data only. All people and IDs are fictitious.", "bills": entries}
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {len(entries)} bills and manifest.json to {OUT}")


if __name__ == "__main__":
    main()
