from typing import TypedDict, Any


class PipelineState(TypedDict, total=False):
    image_path: str
    document_id: str
    output_dir: str

    image: Any                   # np.ndarray BGR
    image_clahe: Any             # np.ndarray BGR (CLAHE-enhanced)

    words: list[dict]            # serialized Word
    blobs: list[dict]            # serialized TextBlob
    layout_graph: dict[str, list[dict]]
    zones: list[dict]            # serialized Zone

    headers: list[dict]          # serialized Header
    candidates_per_header: dict[str, list[dict]]

    field_extractions: dict[str, dict]   # canonical_field -> FieldExtraction dict

    stamps: list[dict]
    final_record: dict

    iteration: int
    errors: list[str]

    # ── Dual-method routing ────────────────────────────────────────────────
    # "segmentation" or "blob" — set by grid_detector_node
    extraction_method: str

    # Raw grid quality metrics from grid_detector_node
    # {
    #   "confidence": float,        overall grid quality score 0-1
    #   "h_lines": int,             horizontal lines detected
    #   "v_lines": int,             vertical lines detected
    #   "cells_detected": int,      raw cell count
    #   "coverage": float,          fraction of image area covered by cells
    #   "cell_width_cv": float,     coefficient of variation of cell widths
    #   "cell_height_cv": float,    coefficient of variation of cell heights
    #   "recommended_method": str   "segmentation" or "blob"
    # }
    grid_quality: dict

    # Raw cell grid produced by segmentation_node
    # { cell_id: { coordinates, row, col, dimensions, original_text, translated_text } }
    segmentation_cells: dict

    # Which method produced each field's extraction
    # { canonical_field: "segmentation" | "blob" }
    method_scores: dict