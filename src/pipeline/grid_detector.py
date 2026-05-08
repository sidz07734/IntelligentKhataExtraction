"""
grid_detector.py — decides segmentation vs blob routing.
"""

import statistics
from typing import TypedDict

import cv2
import numpy as np

from src import config
from src.state import PipelineState
from src.utils.logger import log


class GridQuality(TypedDict):
    confidence: float
    h_lines: int
    v_lines: int
    cells_detected: int
    coverage: float
    cell_width_cv: float
    cell_height_cv: float
    recommended_method: str


def _detect_lines(image: np.ndarray) -> tuple[int, int]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape
    min_h_len = int(w * config.ZONE_LINE_MIN_LEN_RATIO)
    min_v_len = int(h * 0.15)

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 30), 1))
    h_lines_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=2)
    h_raw = cv2.HoughLinesP(h_lines_img, 1, np.pi / 180, threshold=60,
                             minLineLength=min_h_len, maxLineGap=20)

    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 30)))
    v_lines_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=2)
    v_raw = cv2.HoughLinesP(v_lines_img, 1, np.pi / 180, threshold=60,
                             minLineLength=min_v_len, maxLineGap=20)

    def _cluster(lines, axis: int) -> int:
        if lines is None:
            return 0
        coords = [(ln[0][1] + ln[0][3]) // 2 if axis == 0 else (ln[0][0] + ln[0][2]) // 2
                  for ln in lines]
        coords.sort()
        clusters, prev = 0, -999
        for c in coords:
            if c - prev > 15:
                clusters += 1
                prev = c
        return clusters

    return _cluster(h_raw, 0), _cluster(v_raw, 1)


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


def _cell_stats(cells, image_area: int) -> tuple[float, float, float]:
    if not cells:
        return 0.0, 1.0, 1.0
    widths = [x2 - x1 for x1, y1, x2, y2 in cells]
    heights = [y2 - y1 for x1, y1, x2, y2 in cells]
    total_area = sum(w * h for w, h in zip(widths, heights))
    coverage = min(1.0, total_area / max(1, image_area))

    def _cv(vals):
        if len(vals) < 2:
            return 0.0
        mean = statistics.mean(vals)
        return statistics.stdev(vals) / mean if mean else 1.0

    return coverage, _cv(widths), _cv(heights)


def assess_grid_quality(image: np.ndarray) -> GridQuality:
    h_img, w_img = image.shape[:2]
    image_area = h_img * w_img

    n_h, n_v = _detect_lines(image)
    cells = _detect_cells(image)
    coverage, width_cv, height_cv = _cell_stats(cells, image_area)

    h_score = min(1.0, n_h / max(1, config.GRID_MIN_H_LINES * 2))
    v_score = min(1.0, n_v / max(1, config.GRID_MIN_V_LINES * 2))
    cell_score = min(1.0, len(cells) / max(1, config.GRID_MIN_CELLS * 2))
    avg_cv = (width_cv + height_cv) / 2
    regularity_score = max(0.0, 1.0 - avg_cv / config.GRID_CELL_CV_THRESHOLD)
    coverage_score = min(1.0, coverage / config.GRID_MIN_COVERAGE)

    confidence = (
        0.25 * h_score
        + 0.15 * v_score
        + 0.25 * cell_score
        + 0.20 * regularity_score
        + 0.15 * coverage_score
    )

    # Hard disqualifiers
    if n_h < config.GRID_MIN_H_LINES or len(cells) < config.GRID_MIN_CELLS:
        confidence = min(confidence, config.GRID_CONFIDENCE_THRESHOLD - 0.01)

    # RTC-style: many vertical lines but very few horizontal = not a standard Khata grid
    # Route to blob instead
    if n_v > n_h * 3 and n_h < config.GRID_MIN_H_LINES * 2:
        confidence = min(confidence, config.GRID_CONFIDENCE_THRESHOLD - 0.01)

    method = "segmentation" if confidence >= config.GRID_CONFIDENCE_THRESHOLD else "blob"

    return GridQuality(
        confidence=round(confidence, 3),
        h_lines=n_h,
        v_lines=n_v,
        cells_detected=len(cells),
        coverage=round(coverage, 3),
        cell_width_cv=round(width_cv, 3),
        cell_height_cv=round(height_cv, 3),
        recommended_method=method,
    )


def grid_detector_node(state: PipelineState) -> PipelineState:
    image = state["image"]
    quality = assess_grid_quality(image)
    log.info(
        f"[grid] h={quality['h_lines']} v={quality['v_lines']} "
        f"cells={quality['cells_detected']} coverage={quality['coverage']:.2f} "
        f"conf={quality['confidence']:.2f} → {quality['recommended_method'].upper()}"
    )
    return {
        "grid_quality": dict(quality),
        "extraction_method": quality["recommended_method"],
    }


def method_router(state: PipelineState) -> str:
    return state.get("extraction_method", "blob")