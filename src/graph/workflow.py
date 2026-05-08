from langgraph.graph import END, START, StateGraph

from src.pipeline.blobs_node import blobs_node
from src.pipeline.candidates_node import candidates_node
from src.pipeline.confidence_node import confidence_node
from src.pipeline.graph_node import graph_node
from src.pipeline.grid_detector import grid_detector_node, method_router
from src.pipeline.headers_node import headers_node
from src.pipeline.mapping_node import mapping_node
from src.pipeline.ocr_node import ocr_node
from src.pipeline.persist_node import persist_node
from src.pipeline.retry_node import retry_planner_node, retry_router
from src.pipeline.segmentation_node import segmentation_node
from src.pipeline.stamps_node import stamps_node
from src.pipeline.validation_node import validation_node
from src.pipeline.zones_node import zones_node
from src.state import PipelineState
from src.utils.logger import log


def _ensure_blob_graph(state: PipelineState) -> PipelineState:
    """
    Guard node inserted between retry_planner and candidates.

    When the segmentation path ran first, blobs / layout_graph / zones /
    headers are not yet in state. This node builds them lazily so the blob
    retry can proceed normally.

    When the blob path ran originally all keys already exist; each inner
    call is essentially a no-op that returns the existing values.
    """
    updates: dict = {}
    merged = {**state}

    if not merged.get("blobs"):
        log.info("[retry-guard] building blobs for blob-fallback…")
        partial = blobs_node(merged)
        updates.update(partial)
        merged.update(partial)

    if not merged.get("layout_graph"):
        log.info("[retry-guard] building layout graph for blob-fallback…")
        partial = graph_node(merged)
        updates.update(partial)
        merged.update(partial)

    if not merged.get("zones"):
        log.info("[retry-guard] building zones for blob-fallback…")
        partial = zones_node(merged)
        updates.update(partial)
        merged.update(partial)

    if not merged.get("headers"):
        log.info("[retry-guard] detecting headers for blob-fallback…")
        partial = headers_node(merged)
        updates.update(partial)

    return updates


def build_graph():
    g = StateGraph(PipelineState)

    # ── Shared entry ────────────────────────────────────────────────────────
    g.add_node("ocr", ocr_node)
    g.add_node("grid_detector", grid_detector_node)

    # ── Segmentation path ───────────────────────────────────────────────────
    g.add_node("segmentation", segmentation_node)

    # ── Blob path ───────────────────────────────────────────────────────────
    g.add_node("blobs", blobs_node)
    g.add_node("layout_graph", graph_node)
    g.add_node("zones", zones_node)
    g.add_node("headers", headers_node)
    g.add_node("candidates", candidates_node)
    g.add_node("mapping", mapping_node)

    # ── Retry guard (lazy blob-graph builder for segmentation fallback) ─────
    g.add_node("retry_guard", _ensure_blob_graph)

    # ── Shared tail ─────────────────────────────────────────────────────────
    g.add_node("validation", validation_node)
    g.add_node("confidence", confidence_node)
    g.add_node("retry_planner", retry_planner_node)
    g.add_node("stamps", stamps_node)
    g.add_node("persist", persist_node)

    # ── Edges ───────────────────────────────────────────────────────────────
    g.add_edge(START, "ocr")
    g.add_edge("ocr", "grid_detector")

    # Route after grid detection
    g.add_conditional_edges(
        "grid_detector",
        method_router,
        {
            "segmentation": "segmentation",
            "blob": "blobs",
        },
    )

    # Segmentation → shared tail (skips blob-specific nodes)
    g.add_edge("segmentation", "validation")

    # Blob path
    g.add_edge("blobs", "layout_graph")
    g.add_edge("layout_graph", "zones")
    g.add_edge("zones", "headers")
    g.add_edge("headers", "candidates")
    g.add_edge("candidates", "mapping")
    g.add_edge("mapping", "validation")

    # Shared tail
    g.add_edge("validation", "confidence")
    g.add_conditional_edges(
        "confidence",
        retry_router,
        {"retry": "retry_planner", "continue": "stamps"},
    )

    # Retry: always goes through blob candidates.
    # retry_guard lazily builds blob graph if segmentation path ran first.
    g.add_edge("retry_planner", "retry_guard")
    g.add_edge("retry_guard", "candidates")

    g.add_edge("stamps", "persist")
    g.add_edge("persist", END)

    return g.compile()


app = build_graph()