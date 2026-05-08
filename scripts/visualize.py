"""Render annotated overlays on the original image so you can eyeball what the pipeline saw.

Usage:
    python scripts/visualize.py <output_dir>

Reads blobs.json / headers.json / zones.json / stamps.json from <output_dir> plus
the original image (path stored in khata_record.json) and writes:
    <output_dir>/viz_blobs.png          — every blob (green) labelled with id
    <output_dir>/viz_headers.png        — headers (blue) + their candidates (orange)
    <output_dir>/viz_full.png           — everything overlaid (zones + blobs + headers + stamps)
    <output_dir>/viz_segmentation.png   — cell grid overlay (only when method=segmentation)

OpenCV's putText can't render Kannada — labels show the blob ID and field name (ASCII).
Use blobs.json to cross-reference id → original text.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

THIS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(THIS))


GREEN  = (0, 200, 0)
BLUE   = (220, 70, 0)
ORANGE = (0, 140, 255)
RED    = (60, 60, 230)
PURPLE = (200, 60, 200)
GREY   = (120, 120, 120)
TEAL   = (180, 180, 0)
YELLOW = (0, 215, 255)


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _draw_blob(img, blob, color, thickness=1, label=None):
    bb = blob["bbox"]
    x1, y1, x2, y2 = bb["x1"], bb["y1"], bb["x2"], bb["y2"]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.rectangle(img, (x1, y1 - 18), (x1 + 8 * len(label) + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_zone(img, zone, color):
    bb = zone["bbox"]
    x1, y1, x2, y2 = bb["x1"], bb["y1"], bb["x2"], bb["y2"]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, zone["name"].upper(), (x1 + 8, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def _draw_stamp(img, stamp):
    bb = stamp["bbox"]
    cx = (bb["x1"] + bb["x2"]) // 2
    cy = (bb["y1"] + bb["y2"]) // 2
    r  = (bb["x2"] - bb["x1"]) // 2
    cv2.circle(img, (cx, cy), r, RED, 3)
    cv2.putText(img, "STAMP", (bb["x1"], max(15, bb["y1"] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)


def _draw_seg_cell(img, cell_id: str, cell_data: dict, field_name: str | None = None):
    """Draw a segmentation cell with its ID and optional canonical field name."""
    coords = cell_data["coordinates"]
    x1, y1, x2, y2 = coords
    cv2.rectangle(img, (x1, y1), (x2, y2), TEAL, 2)

    label = field_name if field_name else cell_id
    cv2.rectangle(img, (x1, y1), (x1 + 8 * len(label) + 6, y1 + 18), TEAL, -1)
    cv2.putText(img, label, (x1 + 3, y1 + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA)


# ── Segmentation overlay ────────────────────────────────────────────────────

def _viz_segmentation(image, seg_cells: dict, record: dict, output_dir: Path) -> None:
    """
    Draw the cell grid detected by the segmentation path.
    Header cells (those whose cell_id maps to a canonical field) are drawn
    in TEAL; unmatched cells in GREY.
    """
    img = image.copy()

    # Build reverse map: cell_id → canonical_field from khata_record fields
    # We can't recover this perfectly without headers.json, but we draw all cells
    # and mark known ones from method_scores.
    method_scores = _load_json(output_dir / "method_scores.json") or {}
    seg_fields = {f for f, m in method_scores.items() if m == "segmentation"}

    for cell_id, cell_data in seg_cells.items():
        coords = cell_data["coordinates"]
        x1, y1, x2, y2 = coords
        cv2.rectangle(img, (x1, y1), (x2, y2), TEAL, 2)
        cv2.putText(img, cell_id, (x1 + 3, y1 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEAL, 1, cv2.LINE_AA)

    # Legend
    cv2.rectangle(img, (10, 10), (380, 80), (255, 255, 255), -1)
    cv2.rectangle(img, (10, 10), (380, 80), (0, 0, 0), 1)
    cv2.rectangle(img, (20, 22), (40, 36), TEAL, -1)
    cv2.putText(img, "segmentation cell", (50, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"total cells: {len(seg_cells)}  fields: {len(seg_fields)}",
                (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    out_path = output_dir / "viz_segmentation.png"
    cv2.imwrite(str(out_path), img)
    print(f"✓ {out_path} ({len(seg_cells)} cells)")


# ── Main ────────────────────────────────────────────────────────────────────

def visualize(output_dir: Path) -> None:
    record = _load_json(output_dir / "khata_record.json")
    image_path = record["image_path"]
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)

    extraction_method = record.get("extraction_method", "blob")
    grid_quality      = record.get("grid_quality", {})
    print(f"ℹ  Method: {extraction_method.upper()}  "
          f"grid_conf={grid_quality.get('confidence', '?')}")

    blobs      = _load_json(output_dir / "blobs.json") or []
    zones      = _load_json(output_dir / "zones.json") or []
    headers    = _load_json(output_dir / "headers.json") or []
    candidates = _load_json(output_dir / "candidates.json") or {}
    seg_cells  = _load_json(output_dir / "segmentation_cells.json") or {}

    blobs_by_id     = {b["id"]: b for b in blobs}
    header_blob_ids = {h["blob_id"] for h in headers}

    # 1) Blobs only
    img1 = image.copy()
    for b in blobs:
        _draw_blob(img1, b, GREEN, 1, b["id"])
    cv2.imwrite(str(output_dir / "viz_blobs.png"), img1)
    print(f"✓ {output_dir / 'viz_blobs.png'} ({len(blobs)} blobs)")

    # 2) Headers + candidates
    img2 = image.copy()
    for b in blobs:
        _draw_blob(img2, b, GREY, 1, None)
    for h in headers:
        if h["blob_id"] not in blobs_by_id:
            continue
        hb = blobs_by_id[h["blob_id"]]
        _draw_blob(img2, hb, BLUE, 3,
                   f"{h['canonical_field']}({h['confidence']:.2f})")
        cands = candidates.get(h["canonical_field"], [])
        for c in cands[:5]:
            cb = blobs_by_id.get(c["blob_id"])
            if cb is None:
                continue
            _draw_blob(img2, cb, ORANGE, 2, c["blob_id"])
            hb_box = hb["bbox"]
            cb_box = cb["bbox"]
            p1 = (int((hb_box["x1"] + hb_box["x2"]) / 2),
                  int((hb_box["y1"] + hb_box["y2"]) / 2))
            p2 = (int((cb_box["x1"] + cb_box["x2"]) / 2),
                  int((cb_box["y1"] + cb_box["y2"]) / 2))
            cv2.arrowedLine(img2, p1, p2, ORANGE, 1, tipLength=0.04)
    cv2.imwrite(str(output_dir / "viz_headers.png"), img2)
    print(f"✓ {output_dir / 'viz_headers.png'} ({len(headers)} headers)")

    # 3) Full overlay
    img3 = image.copy()
    for z in zones:
        _draw_zone(img3, z, PURPLE)
    for b in blobs:
        is_header = b["id"] in header_blob_ids
        _draw_blob(img3, b, BLUE if is_header else GREEN,
                   2 if is_header else 1, b["id"])
    for h in headers:
        if h["blob_id"] not in blobs_by_id:
            continue
        hb = blobs_by_id[h["blob_id"]]
        bb = hb["bbox"]
        cv2.putText(img3, h["canonical_field"], (bb["x1"], bb["y2"] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 1, cv2.LINE_AA)
    for s in (record.get("stamps") or []):
        _draw_stamp(img3, s)

    legend_y = 40
    cv2.rectangle(img3, (10, 10), (380, 145), (255, 255, 255), -1)
    cv2.rectangle(img3, (10, 10), (380, 145), (0, 0, 0), 1)
    for label, color in [("blob", GREEN), ("header", BLUE),
                          ("zone", PURPLE), ("stamp", RED),
                          ("seg cell", TEAL)]:
        cv2.rectangle(img3, (20, legend_y - 12), (40, legend_y + 2), color, -1)
        cv2.putText(img3, label, (50, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        legend_y += 25

    # Print method badge
    badge = f"METHOD: {extraction_method.upper()}"
    cv2.rectangle(img3, (10, image.shape[0] - 40),
                  (20 + 14 * len(badge), image.shape[0] - 10),
                  (0, 0, 0), -1)
    cv2.putText(img3, badge,
                (15, image.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                YELLOW if extraction_method == "segmentation" else GREEN,
                2, cv2.LINE_AA)

    cv2.imwrite(str(output_dir / "viz_full.png"), img3)
    print(f"✓ {output_dir / 'viz_full.png'} (everything)")

    # 4) Segmentation overlay (only when cells exist)
    if seg_cells:
        _viz_segmentation(image, seg_cells, record, output_dir)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/visualize.py <output_dir>")
        sys.exit(1)
    visualize(Path(sys.argv[1]).resolve())python main.py data\input\khata3.png test_seg