"""Text extraction: embedded PDF text first, OpenCV clean-up and Tesseract otherwise."""

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2
import pytesseract
from PIL import Image, ImageOps
from pypdf import PdfReader

# pypdf warnings can quote document content.
logging.getLogger("pypdf").setLevel(logging.CRITICAL)

MAX_PAGES = 20
MAX_PIXELS = 40_000_000
DOCUMENT_TIMEOUT_SECONDS = 120
_MIN_EMBEDDED_CHARS = 20
_RENDER_DPI = 300
_MIN_OCR_WIDTH = 1600

GrayImage = np.ndarray[Any, np.dtype[np.uint8]]


class ExtractionError(Exception):
    """Messages must never include document content."""


@dataclass(frozen=True)
class Extraction:
    text: str
    engine: str


def extract_text(path: Path, content_type: str) -> Extraction:
    deadline = time.monotonic() + DOCUMENT_TIMEOUT_SECONDS
    if content_type == "application/pdf":
        extraction = _extract_pdf(path, deadline)
    else:
        extraction = Extraction(_ocr(_load_image(path), deadline), "tesseract")
    # PostgreSQL text cannot hold NUL, and broken PDF fonts can yield lone surrogates.
    text = extraction.text.replace("\x00", "").encode("utf-8", "replace").decode()
    if not text.strip():
        raise ExtractionError("no text found")
    return Extraction(text, extraction.engine)


def _extract_pdf(path: Path, deadline: float) -> Extraction:
    pages = PdfReader(path).pages
    if len(pages) > MAX_PAGES:
        # Refuse rather than silently drop pages.
        raise ExtractionError("too many pages")
    texts: list[str] = []
    engines: set[str] = set()
    for index, page in enumerate(pages):
        embedded = page.extract_text()
        if len("".join(embedded.split())) >= _MIN_EMBEDDED_CHARS:
            texts.append(embedded)
            engines.add("pypdf")
        else:
            texts.append(_ocr(_render_page(path, index), deadline))
            engines.add("tesseract")
    return Extraction("\n\n".join(texts), "+".join(sorted(engines)))


def _render_page(path: Path, index: int) -> GrayImage:
    with pypdfium2.PdfDocument(path) as document:
        page = document[index]
        width, height = page.get_size()
        scale = min(_RENDER_DPI / 72, (MAX_PIXELS / max(width * height, 1)) ** 0.5)
        return _to_gray(page.render(scale=scale).to_pil())


def _load_image(path: Path) -> GrayImage:
    with Image.open(path) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ExtractionError("image too large")
        return _to_gray(ImageOps.exif_transpose(image))


def _to_gray(image: Image.Image) -> GrayImage:
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    return np.asarray(image.convert("L"), dtype=np.uint8)


def _ocr(image: GrayImage, deadline: float) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ExtractionError("document timed out")
    return str(
        pytesseract.image_to_string(
            Image.fromarray(preprocess(image)), lang="eng", config="--psm 6", timeout=remaining
        )
    )


def preprocess(image: GrayImage) -> GrayImage:
    """Remove speckle, straighten and binarise a scanned page."""
    clean = np.asarray(cv2.medianBlur(image, 3), dtype=np.uint8)
    if clean.shape[1] < _MIN_OCR_WIDTH:
        factor = _MIN_OCR_WIDTH / clean.shape[1]
        if clean.size * factor**2 <= MAX_PIXELS:
            clean = np.asarray(
                cv2.resize(clean, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC),
                dtype=np.uint8,
            )
    clean = _rotate(clean, estimate_skew(clean), background=255)
    _, binary = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.asarray(binary, dtype=np.uint8)


def estimate_skew(image: GrayImage) -> float:
    """Return the rotation in degrees that best levels the text lines (within 8 degrees).

    Level text gives the sharpest contrast between ink rows and the gaps between them.
    """
    scale = min(1.0, 800 / max(image.shape))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, inverted = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = np.asarray(inverted, dtype=np.uint8)

    def sharpness(angle: float) -> float:
        rows = _rotate(ink, angle, background=0).sum(axis=1, dtype=np.float64)
        return float(np.square(np.diff(rows)).sum())

    coarse = max(np.arange(-8.0, 8.01, 0.5), key=sharpness)
    return float(max(np.arange(coarse - 0.5, coarse + 0.51, 0.1), key=sharpness))


def _rotate(image: GrayImage, angle: float, *, background: int) -> GrayImage:
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=(background,)
    )
    return np.asarray(rotated, dtype=np.uint8)
