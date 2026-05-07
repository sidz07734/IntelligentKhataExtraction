"""End-to-end Khata extraction CLI.

Usage:
    python main.py <image_path> [output_subdir]
"""
import asyncio
import hashlib
import sys
from pathlib import Path

from src import config
from src.graph.workflow import app
from src.utils.logger import log


def _document_id(image_path: str) -> str:
    p = Path(image_path)
    digest = hashlib.md5(p.read_bytes()).hexdigest()[:10]
    return f"{p.stem}_{digest}"


async def run(image_path: str, output_subdir: str | None = None) -> dict:
    if not Path(image_path).exists():
        raise FileNotFoundError(image_path)

    doc_id = _document_id(image_path)
    out_dir = config.OUTPUT_DIR / (output_subdir or doc_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    initial_state = {
        "image_path": image_path,
        "document_id": doc_id,
        "output_dir": str(out_dir),
        "iteration": 0,
        "errors": [],
        "field_extractions": {},
    }

    log.info(f"🏠 Starting Khata extraction for {image_path}")
    log.info(f"📁 Output dir: {out_dir}")

    final_state = await app.ainvoke(initial_state, config={"recursion_limit": 50})

    record = final_state.get("final_record", {})
    fields = record.get("fields", {}) if record else {}

    log.info("=" * 60)
    log.info("EXTRACTED FIELDS:")
    for name, ext in fields.items():
        log.info(
            f"  {name:24s} = {ext.get('value')!r:40s} "
            f"[{ext.get('status'):8s}] conf={ext.get('final_confidence', 0):.2f}"
        )
    log.info("=" * 60)
    if final_state.get("errors"):
        log.warning(f"⚠️  Errors: {final_state['errors']}")
    log.info(f"✅ Done. Output: {out_dir}")

    return final_state


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <image_path> [output_subdir]")
        sys.exit(1)
    image_path = sys.argv[1]
    output_subdir = sys.argv[2] if len(sys.argv) >= 3 else None
    asyncio.run(run(image_path, output_subdir))


if __name__ == "__main__":
    main()
