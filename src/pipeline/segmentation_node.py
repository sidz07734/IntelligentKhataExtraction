"""
segmentation_node.py — LangGraph node for cell-grid based extraction.
Supports: BDA Khata Patra, BBMP Namune-9.
"""

import re
import statistics
from typing import Optional

import cv2
import numpy as np

from src.db.registry import SchemaRegistry
from src.models import FieldExtraction
from src.ocr.translate import translate_kn_to_en
from src.ocr.vision import get_client as get_vision_client
from src.state import PipelineState
from src.utils.geometry import has_kannada
from src.utils.logger import log

from google.cloud import vision as gvision


def _detect_cells(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if 500 < area < 80000:
            ar = w / h if h > 0 else 0
            if 0.2 < ar < 15 and cv2.contourArea(c) > area * 0.5:
                candidates.append((x, y, x + w, y + h, area))
    candidates.sort(key=lambda c: c[4], reverse=True)
    filtered = []
    for x1, y1, x2, y2, _ in candidates:
        overlap = False
        for ex1, ey1, ex2, ey2 in filtered:
            ox = max(0, min(x2, ex2) - max(x1, ex1))
            oy = max(0, min(y2, ey2) - max(y1, ey1))
            if ox * oy > (x2 - x1) * (y2 - y1) * 0.25:
                overlap = True
                break
        if not overlap:
            filtered.append((x1, y1, x2, y2))
    return filtered[:60]


def _gap_fill(cells):
    if len(cells) < 10:
        return cells
    sorted_cells = sorted(cells, key=lambda c: (c[1], c[0]))
    rows, current_row = [], [sorted_cells[0]]
    current_y = sorted_cells[0][1]
    for cell in sorted_cells[1:]:
        if abs(cell[1] - current_y) < 35:
            current_row.append(cell)
        else:
            rows.append(current_row)
            current_row = [cell]
            current_y = cell[1]
    if current_row:
        rows.append(current_row)
    for row in rows:
        row.sort(key=lambda c: c[0])
    extra = []
    for row in rows:
        if len(row) >= 3:
            for i in range(len(row) - 1):
                cur, nxt = row[i], row[i + 1]
                gap = nxt[0] - cur[2]
                avg_w = (cur[2] - cur[0] + nxt[2] - nxt[0]) / 2
                if 0.8 * avg_w < gap < 2.0 * avg_w:
                    nx1, nx2 = cur[2] + 5, nxt[0] - 5
                    if nx2 > nx1 + 20:
                        extra.append((nx1, cur[1], nx2, cur[3]))
    return cells + extra


def _organize_grid(cells):
    if not cells:
        return {}
    sorted_cells = sorted(cells, key=lambda c: (c[1], c[0]))
    rows, current_row = [], [sorted_cells[0]]
    row_y = sorted_cells[0][1]
    for cell in sorted_cells[1:]:
        if abs(cell[1] - row_y) < 30:
            current_row.append(cell)
        else:
            rows.append(current_row)
            current_row = [cell]
            row_y = cell[1]
    if current_row:
        rows.append(current_row)
    for row in rows:
        row.sort(key=lambda c: c[0])
    grid = {}
    for ri, row in enumerate(rows):
        for ci, (x1, y1, x2, y2) in enumerate(row):
            grid[f"r{ri}_c{ci}"] = {
                "coordinates": (x1, y1, x2, y2),
                "row": ri, "col": ci,
                "dimensions": (x2 - x1, y2 - y1),
            }
    return grid


def _preprocess_cell(cell_img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY) if len(cell_img.shape) == 3 else cell_img.copy()
    min_side = min(gray.shape[:2])
    if min_side < 150:
        scale = 150 / min_side
        gray = cv2.resize(gray, (int(gray.shape[1] * scale), int(gray.shape[0] * scale)),
                          interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    gray = cv2.filter2D(gray, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 11, 2)
    return gray


def _ocr_cell(cell_img: np.ndarray) -> tuple[str, float]:
    try:
        processed = _preprocess_cell(cell_img)
        _, buf = cv2.imencode(".png", processed)
        client = get_vision_client()
        img_obj = gvision.Image(content=buf.tobytes())
        ctx = gvision.ImageContext(language_hints=["kn", "en"])
        resp = client.document_text_detection(image=img_obj, image_context=ctx)
        if resp.error.message or not resp.text_annotations:
            return "", 0.0
        text = " ".join(resp.text_annotations[0].description.strip().split())
        confidences = []
        if resp.full_text_annotation:
            for page in resp.full_text_annotation.pages:
                for block in page.blocks:
                    for para in block.paragraphs:
                        for word in para.words:
                            if word.confidence:
                                confidences.append(float(word.confidence))
        return text, (statistics.mean(confidences) if confidences else 0.5)
    except Exception as e:
        log.warning(f"[seg] cell OCR error: {e}")
        return "", 0.0


# ── Header matching ──────────────────────────────────────────────────────────

# Fields whose value is BELOW (not to the right), may need 2-row lookahead
_BELOW_FIRST = {"area", "dimensions", "north", "south", "east", "west",
                "owner_name", "father_name", "plot_number", "site_number"}

# Fields that can be 2 rows below the header (BDA layout)
_TWO_ROW_BELOW = {"dimensions", "area", "north", "south", "east", "west"}

_INLINE_EXCLUDED = {"north", "south", "east", "west"}

# Blocklist entries are checked BEFORE _match_keyword to prevent substring matches
_HEADER_BLOCKLIST = {
    "ಬಡಾವಣೆ ಹೆಸರು", "ಸತನ ವರ್ಗೀಕರಣ", "ಸತ್ತಿನ ಮಾದರಿ",
    "ಸರ್ವೇ ಸಂಖ್ಯೆ", "ಹಂತ ಘಟ", "ಹಂತ ಘಟ್ಟ", "ಫೇಸ್", "ಬಾಕ್",
    "ಸ್ವಾಧೀನತೆಗೆ ಪೂರಕ ದಾಖಲೆಗಳು", "ಹಕ್ಕು, ಬದಲಾವಣೆ ಕಡತದ ಸಂಖ್ಯೆ",
    "ಋತುವಾರು", "ಮಣ್ಣಿನ ನಮೂನೆ", "ಮರಗಳ ಸಂಖ್ಯೆ",
    "ಹಕ್ಕು, ಬದಲಾವಣೆ",
    "ಹಕ್ಕು ಬದಲಾವಣೆ",
    "ಸತ್ತಿನ ಭಾವಚಿತ್ರ",
    "ಸರ್ವೇ ಸಂಖೆ",
    "ವಿಭಾಗ",   # administrative zone — not a boundary direction
    "ಫ್ಲಾಟ್ ಸಂಖ್ಯೆ",
    "ಮಾಲೀಕರ ಗುರುತಿನ ದಾಖಲೆ",  # ID document label, not owner_name header
    "ಸ್ವಾಧೀನತೆಗೆ ಪೂರಕ",       # already partially blocked but add partial
    "ಮಾಲೀಕರ ಗುರುತಿನ ದಾಖಲೆ",   # owner ID doc label, not a field header
    "ಮಾಲೀಕರ ಭಾವಚಿತ್ರ",         # owner photo label
    "ಸತ್ತಿನ ವಿಳಾಸ",   # property address — consuming direction value cells
}

_KEYWORD_MAP: list[tuple[str, str]] = [
    ("ನಿವೇಶನ ಸಂಖ್ಯೆ", "plot_number"),
    ("ಸತ್ತಿನ ಸಂಖ್ಯೆ", "plot_number"),
    ("ಸತ್ತಿನ ಹಳೇ ಸಂಖ್ಯೆ", "plot_number"),
    ("ಸರ್ವೇ ನಂಬರ್", "plot_number"),
    ("ಹಿಸ್ಸಾ", "site_number"),
    ("ನಿವೇಶನ ವಿಸ್ತೀರ್ಣ", "area"),
    ("ಸ್ವತ್ತಿನ ವಿಸ್ತೀರ್ಣ", "area"),
    ("ಒಟ್ಟು ವಿಸ್ತೀರ್ಣ", "area"),
    ("ಒಟ್ಟು ಇಸ್ತೀರ್ಣ", "area"),
    ("ಪೂರ್ವ ಪಶ್ಚಿಮ", "dimensions"),
    ("ಉತ್ತರ ದಕ್ಷಿಣ", "dimensions"),
    ("ಆಯಾಮಗಳು ಪೂರ್ವ", "dimensions"),
    ("ಆಯಾಮಗಳು ಉತ್ತರ", "dimensions"),
    ("ಮಾಲೀಕರ ಹೆಸರು", "owner_name"),
    ("ಕಚ್ಚಿ ಅಥವಾ ಸ್ವಾಧೀನದಾರನ ಹೆಸರು", "owner_name"),
    ("ತಂದೆ/ತಾಯಿ", "father_name"),
    ("ತಂದೆಯ ಹೆಸರು", "father_name"),
    ("ಗ್ರಾಮದ ಹೆಸರು", "village"),
    ("ತಾಲೂಕು", "taluk"),
    ("ಜಿಲ್ಲೆ", "district"),
    ("ದಿನಾಂಕ", "registration_date"),
    ("ವಾರ್ಡ್", "ward_number"),
    ("ಖಾತೆ ನಂ", "khata_number"),
    ("ಖಾತೆ", "khata_number"),
    ("ಗ್ರಾಮ", "village"),
    ("ವಿಳಾಸ", "address"),
    ("ಚಕ್ಕುಬಂದಿ – ಉತ್ತರ", "north"),
    ("ಚಕ್ಕುಬಂದಿ - ಉತ್ತರ", "north"),
    ("ಚಕ್ಕುಬಂದಿ – ಪೂರ್ವ", "east"),
    ("ಚಕ್ಕುಬಂದಿ - ಪೂರ್ವ", "east"),
    ("ಚಕ್ಕುಬಂದಿ - ಪಶ್ಚಿಮ", "west"),
    ("ಚಕ್ಕುಬಂದಿ – ಪಶ್ಚಿಮ", "west"),
    ("ಚಕ್ಕುಬಂದಿ - ದಕ್ಷಿಣ", "south"),
    ("ಚಕ್ಕುಬಂದಿ – ದಕ್ಷಿಣ", "south"),
    ("ಪೂರ್ವ", "east"),
    ("ಪಶ್ಚಿಮ", "west"),
    ("ಉತ್ತರ", "north"),
    ("ಉತರ", "north"),
    ("ದಕ್ಷಿಣ", "south"),
    ("ತಂದೆ", "father_name"),
    ("plot no", "plot_number"),
    ("plot number", "plot_number"),
    ("survey no", "plot_number"),
    ("north", "north"),
    ("south", "south"),
    ("east", "east"),
    ("west", "west"),
    ("ward no", "ward_number"),
    ("khata no", "khata_number"),
    ("district", "district"),
    ("taluk", "taluk"),
    ("owner name", "owner_name"),
    ("father name", "father_name"),
    ("registration date", "registration_date"),
]


def _strip_rtc_prefix(text: str) -> str:
    return re.sub(r'^[\d\s.]+[.)]\s*', '', text).strip()


def _match_keyword(text: str) -> Optional[str]:
    text_lower = text.lower()
    for kw, field in _KEYWORD_MAP:
        if kw.lower() in text_lower:
            return field
    return None


def _match_to_canonical(text: str, registry: SchemaRegistry) -> Optional[str]:
    stripped = text.strip().rstrip(":：").strip()
    for blocked in _HEADER_BLOCKLIST:
        if blocked in stripped:
            log.info(f"[seg] blocklist hit: '{stripped[:30]}' matched '{blocked}'")
            return None
    canonical = registry.lookup(stripped)
    if canonical:
        return canonical
    result = _match_keyword(stripped)
    if result:
        log.info(f"[seg] keyword match: '{stripped[:30]}' → {result}")
        return result
    clean = _strip_rtc_prefix(stripped)
    if clean != stripped:
        canonical = registry.lookup(clean)
        if canonical:
            return canonical
        return _match_keyword(clean)
    return None


def _parse_inline(text: str) -> tuple[Optional[str], Optional[str]]:
    if ":" not in text:
        return None, None
    label_part, value_part = text.split(":", 1)
    value_part = value_part.strip()
    if not value_part or value_part.upper() in {"NA", "N/A", "-", ""}:
        return None, None
    canonical = _match_keyword(label_part.strip())
    if canonical and canonical not in _INLINE_EXCLUDED:
        return canonical, value_part
    return None, None


_JUNK_EXACT = {
    "no text found", "na", "n/a", "-", "", "error:",
    "na na", "na na na", "na/na/na",
    "banashankari",
    "layout /ಬಡಾವಣೆ",
    "bda allotted / ಬಿಡಿಎ ಹಂಚಿಕೆ ಮಾಡಲಾದ cazio",
    "sna",
}

_JUNK_PATTERNS = [
    r"^site size",
    r"^floor number",
    r"^\+\+",
    r"^0\.00\.00\.00",
    r"^\d \d$",
]


def _is_junk(text: str) -> bool:
    t = text.strip().lower()
    if t in _JUNK_EXACT:
        return True
    for pattern in _JUNK_PATTERNS:
        if re.match(pattern, t):
            return True
    return False


def _translate_value(value: str) -> tuple[str, bool]:
    clean = "".join(c for c in value.strip() if c.isprintable())
    if not has_kannada(clean):
        return clean, True
    translated, _ = translate_kn_to_en(clean)
    if translated and translated != clean:
        return translated, True
    return clean, False


def _extract_fields_from_grid(grid: dict[str, dict], image: np.ndarray) -> dict[str, FieldExtraction]:
    registry = SchemaRegistry()

    cell_texts: dict[str, str] = {}
    cell_confs: dict[str, float] = {}
    for cell_id, cell_data in grid.items():
        x1, y1, x2, y2 = cell_data["coordinates"]
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        text, conf = _ocr_cell(crop)
        cell_texts[cell_id] = text
        cell_confs[cell_id] = conf
        log.info(f"[seg] {cell_id}: '{text[:40]}' conf={conf:.2f}")

    extractions: dict[str, FieldExtraction] = {}

    def _add(canonical: str, value: str, ocr_conf: float, header_text: str) -> None:
        if _is_junk(value):
            return
        if canonical in extractions and extractions[canonical].ocr_confidence >= ocr_conf:
            return
        display, translation_valid = _translate_value(value)
        raw_kn = value if has_kannada(value) else None
        extractions[canonical] = FieldExtraction(
            field=canonical,
            header_text=header_text,
            value=display,
            raw_kannada=raw_kn,
            translated=display if raw_kn else None,
            ocr_confidence=ocr_conf,
            llm_confidence=0.0,
            final_confidence=ocr_conf,
            translation_valid=translation_valid,
            status="review",
            reason="segmentation",
        )

    # Pass 1: inline
    inline_cell_ids: set[str] = set()
    for cell_id, text in cell_texts.items():
        if not text:
            continue
        canonical, inline_val = _parse_inline(text)
        if canonical and inline_val:
            _add(canonical, inline_val, cell_confs[cell_id], text)
            inline_cell_ids.add(cell_id)

    # Pass 2: header → value
    header_cells: dict[str, str] = {}
    for cell_id, text in cell_texts.items():
        if not text or cell_id in inline_cell_ids:
            continue
        canonical = _match_to_canonical(text, registry)
        if canonical:
            header_cells[cell_id] = canonical

    log.info(f"[seg] identified {len(header_cells)} header cells: {list(header_cells.values())}")

    def _find_value_cell(cell_id: str, canonical: str) -> Optional[str]:
        data = grid.get(cell_id)
        if not data:
            return None
        ri, ci = data["row"], data["col"]
        right        = f"r{ri}_c{ci + 1}"
        below        = f"r{ri + 1}_c{ci}"
        below2       = f"r{ri + 2}_c{ci}"
        below_right2 = f"r{ri + 1}_c{ci + 2}"

        if canonical in _BELOW_FIRST:
            if canonical == "area":
                ordered = [below_right2, below, below2, right]
            elif canonical in _TWO_ROW_BELOW:
                ordered = [below, below2, right]
            else:
                ordered = [below, right]
        else:
            ordered = [right, below]

        for cid in ordered:
            if cid in grid and cid not in header_cells and cid not in inline_cell_ids:
                val = cell_texts.get(cid, "")
                if not _is_junk(val):
                    return cid
        return None

    seen_fields: set[str] = set()
    dim_header_cells: list[str] = []

    for cell_id, canonical in header_cells.items():
        if canonical == "dimensions":
            dim_header_cells.append(cell_id)
        if canonical in seen_fields:
            continue
        val_id = _find_value_cell(cell_id, canonical)
        if val_id:
            _add(canonical, cell_texts[val_id], cell_confs[val_id],
                 cell_texts.get(cell_id, ""))
            seen_fields.add(canonical)

    # Combine E-W and N-S dimension values into "X x Y"
    if len(dim_header_cells) >= 2:
        vals = []
        confs = []
        for cid in dim_header_cells:
            vid = _find_value_cell(cid, "dimensions")
            if vid:
                v = cell_texts.get(vid, "")
                if v and not _is_junk(v):
                    vals.append(v)
                    confs.append(cell_confs.get(vid, 0.5))
        if len(vals) == 2:
            combined = f"{vals[0]} X {vals[1]}"
            avg_conf = sum(confs) / len(confs)
            display, translation_valid = _translate_value(combined)
            # Force-set combined value — always better than single dimension
            extractions["dimensions"] = FieldExtraction(
                field="dimensions",
                header_text="combined dimensions",
                value=display,
                ocr_confidence=avg_conf,
                llm_confidence=0.0,
                final_confidence=avg_conf,
                translation_valid=translation_valid,
                status="review",
                reason="segmentation",
            )

    return extractions


def segmentation_node(state: PipelineState) -> PipelineState:
    image = state["image"]
    log.info("[seg] running cell detection on original image…")
    raw_cells = _detect_cells(image)
    log.info(f"[seg] detected {len(raw_cells)} cells")
    filled = _gap_fill(raw_cells)
    log.info(f"[seg] after gap-fill: {len(filled)} cells")
    grid = _organize_grid(filled)
    log.info(f"[seg] grid organized: {len(grid)} cells")
    extractions = _extract_fields_from_grid(grid, image)
    log.info(f"[seg] extracted {len(extractions)} fields: {list(extractions.keys())}")
    method_scores = {f: "segmentation" for f in extractions}
    return {
        "segmentation_cells": grid,
        "field_extractions": {k: v.model_dump() for k, v in extractions.items()},
        "method_scores": method_scores,
    }