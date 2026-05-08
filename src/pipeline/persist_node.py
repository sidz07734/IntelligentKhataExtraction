import json
from pathlib import Path

from src.db.repository import save_record
from src.models import FieldExtraction, KhataRecord, Stamp
from src.state import PipelineState
from src.utils.logger import log


def _build_record(state: PipelineState) -> KhataRecord:
    fields = {k: FieldExtraction(**v) for k, v in (state.get("field_extractions") or {}).items()}
    stamps = [Stamp(**s) for s in (state.get("stamps") or [])]
    return KhataRecord(
        document_id=state["document_id"],
        image_path=state["image_path"],
        fields=fields,
        stamps=stamps,
    )


def _dump_artifacts(state: PipelineState, record: KhataRecord) -> None:
    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "blobs.json").write_text(
        json.dumps(state.get("blobs", []), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "layout_graph.json").write_text(
        json.dumps(state.get("layout_graph", {}), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "zones.json").write_text(
        json.dumps(state.get("zones", []), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "headers.json").write_text(
        json.dumps(state.get("headers", []), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "candidates.json").write_text(
        json.dumps(state.get("candidates_per_header", {}), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "khata_record.json").write_text(
        record.model_dump_json(indent=2), encoding="utf-8"
    )

    # ── New: dual-method artifacts ─────────────────────────────────────────
    (out_dir / "grid_quality.json").write_text(
        json.dumps(state.get("grid_quality", {}), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "segmentation_cells.json").write_text(
        json.dumps(state.get("segmentation_cells", {}), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "method_scores.json").write_text(
        json.dumps(state.get("method_scores", {}), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Append extraction_method to khata_record for easy inspection
    record_dict = json.loads(record.model_dump_json())
    record_dict["extraction_method"] = state.get("extraction_method", "unknown")
    record_dict["grid_quality"] = state.get("grid_quality", {})
    (out_dir / "khata_record.json").write_text(
        json.dumps(record_dict, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def persist_node(state: PipelineState) -> PipelineState:
    record = _build_record(state)
    _dump_artifacts(state, record)
    log.info(f"[persist] method={state.get('extraction_method', '?')} "
             f"grid_conf={state.get('grid_quality', {}).get('confidence', '?')}")
    try:
        save_record(record)
    except Exception as e:
        log.error(f"[persist] DB save failed: {e}")
        errors = state.get("errors") or []
        errors.append(f"db_save_failed: {e}")
        return {"final_record": record.model_dump(), "errors": errors}
    return {"final_record": record.model_dump()}