import json

from src import config
from src.llm import client as llm
from src.llm.prompts import (
    GLOBAL_RULES,
    OCR_CORRECTION_PROMPT,
    VALUE_SELECTION_PROMPT,
)
from src.models import (
    Candidate,
    FieldExtraction,
    Header,
    LLMOCRCorrection,
    LLMSelectionResponse,
    TextBlob,
)
from src.state import PipelineState
from src.utils.geometry import has_kannada
from src.utils.logger import log

# Values that look valid but are actually junk
_BLOB_JUNK = {"na na", "na na na", "na/na/na", "null", "none", "n/a", "na", ""}


def _select_value(field: str, header_text: str, candidates: list[Candidate], blobs_by_id: dict[str, TextBlob]) -> LLMSelectionResponse:
    payload = [
        {
            "text": c.text,
            "ocr_confidence": round(blobs_by_id[c.blob_id].avg_confidence, 3) if c.blob_id in blobs_by_id else 0.0,
            "spatial_distance": int(c.distance),
            "relation_to_header": c.relation,
        }
        for c in candidates
    ]
    prompt = VALUE_SELECTION_PROMPT.format(
        field=field,
        header_text=header_text,
        candidates_json=json.dumps(payload, ensure_ascii=False, indent=2),
    )
    return llm.parse(
        model=config.MAPPING_MODEL,
        system=GLOBAL_RULES,
        user=prompt,
        schema=LLMSelectionResponse,
    )


def _ocr_correct(field: str, raw_candidates: list[str]) -> LLMOCRCorrection | None:
    if not raw_candidates:
        return None
    prompt = OCR_CORRECTION_PROMPT.format(
        field=field,
        candidates_json=json.dumps(raw_candidates, ensure_ascii=False),
    )
    try:
        return llm.parse(
            model=config.MAPPING_MODEL,
            system=GLOBAL_RULES,
            user=prompt,
            schema=LLMOCRCorrection,
        )
    except Exception as e:
        log.warning(f"[mapping] OCR correction failed for {field}: {e}")
        return None


def map_fields(
    headers: list[Header],
    candidates_per_header: dict[str, list[Candidate]],
    blobs: list[TextBlob],
    prev_extractions: dict[str, dict],
) -> dict[str, FieldExtraction]:
    blobs_by_id = {b.id: b for b in blobs}
    header_by_field = {h.canonical_field: h for h in headers}

    out: dict[str, FieldExtraction] = {}

    # ── Step 1: Process fields that blob found headers for ──────────────────
    for field, cands in candidates_per_header.items():

        # Guard: don't overwrite any field that already has a decent result
        prev = prev_extractions.get(field)
        if prev:
            prev_ext = FieldExtraction(**prev)
            if (
                prev_ext.value is not None
                and prev_ext.final_confidence >= config.REVIEW_THRESHOLD
            ):
                log.info(f"[mapping] keeping prior result for {field} "
                         f"(conf={prev_ext.final_confidence:.2f})")
                out[field] = prev_ext
                continue

        if not cands:
            out[field] = FieldExtraction(
                field=field,
                header_text=header_by_field[field].original_text if field in header_by_field else "",
                value=None,
                final_confidence=0.0,
                status="rejected",
                reason="no candidates",
            )
            continue

        header = header_by_field.get(field)
        header_text = header.original_text if header else ""

        try:
            sel = _select_value(field, header_text, cands, blobs_by_id)
        except Exception as e:
            log.error(f"[mapping] selection failed for {field}: {e}")
            out[field] = FieldExtraction(
                field=field,
                header_text=header_text,
                value=None,
                final_confidence=0.0,
                status="rejected",
                reason=f"llm error: {e}",
            )
            continue

        # Normalize junk strings
        if sel.value and sel.value.strip().lower() in _BLOB_JUNK:
            sel.value = None

        corrected_value = sel.value
        if sel.value and len(sel.value) <= 6 and sel.confidence < 0.7:
            correction = _ocr_correct(field, [sel.value] + sel.alternatives[:2])
            if correction and correction.confidence > sel.confidence:
                corrected_value = correction.best
                sel.alternatives = correction.alternatives or sel.alternatives

        ocr_conf = 0.0
        chosen_blob = next((b for b in blobs if b.text == sel.value), None) if sel.value else None
        if chosen_blob:
            ocr_conf = chosen_blob.avg_confidence

        raw_kn = corrected_value if corrected_value and has_kannada(corrected_value) else None

        out[field] = FieldExtraction(
            field=field,
            header_text=header_text,
            value=corrected_value,
            alternatives=sel.alternatives,
            raw_kannada=raw_kn,
            ocr_confidence=ocr_conf,
            llm_confidence=sel.confidence,
            final_confidence=sel.confidence,
            status="review",
            reason=sel.reason,
        )

    # ── Step 2: Carry forward any prior results blob didn't touch ───────────
    # If a field had a good result from segmentation but blob didn't find a
    # header for it, it would be lost. Preserve it here.
    for field, prev_dict in prev_extractions.items():
        if field in out:
            continue  # already processed above
        prev_ext = FieldExtraction(**prev_dict)
        if prev_ext.value is not None and prev_ext.final_confidence >= config.REVIEW_THRESHOLD:
            log.info(f"[mapping] carrying forward prior result for {field} "
                     f"(conf={prev_ext.final_confidence:.2f})")
            out[field] = prev_ext

    return out


def mapping_node(state: PipelineState) -> PipelineState:
    headers = [Header(**h) for h in state["headers"]]
    cands_raw = state["candidates_per_header"]
    cands = {k: [Candidate(**c) for c in v] for k, v in cands_raw.items()}
    blobs = [TextBlob(**b) for b in state["blobs"]]
    prev = state.get("field_extractions") or {}

    extractions = map_fields(headers, cands, blobs, prev)

    # Preserve retry_count across iterations
    for f, ext in extractions.items():
        if f in prev:
            ext.retry_count = prev[f].get("retry_count", 0)

    log.info(f"[mapping] mapped {len(extractions)} fields")
    return {"field_extractions": {k: v.model_dump() for k, v in extractions.items()}}