import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
SCHEMA_REGISTRY_PATH = DATA_DIR / "schema_registry.json"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")

MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "khata_extraction")

HEADER_MODEL = os.getenv("HEADER_MODEL", "gpt-4o-mini")
MAPPING_MODEL = os.getenv("MAPPING_MODEL", "gpt-4o-mini")

ACCEPT_THRESHOLD = 0.80
REVIEW_THRESHOLD = 0.50
MAX_RETRIES = 2

LINE_Y_TOLERANCE_RATIO = 0.6
BLOB_GAP_RATIO = 1.4
NEIGHBOR_MAX_DIST = 400
ZONE_LINE_MIN_LEN_RATIO = 0.4

# ── Grid quality thresholds (segmentation vs blob routing) ──────────────────
# Minimum number of horizontal + vertical lines for a "good" grid
GRID_MIN_H_LINES = 4
GRID_MIN_V_LINES = 2
# Minimum number of cells that must be detected for segmentation to proceed
GRID_MIN_CELLS = 8
# Grid confidence score above this → use segmentation; below → use blob
GRID_CONFIDENCE_THRESHOLD = 0.55
# Cell regularity: max allowed coefficient-of-variation in cell widths/heights
GRID_CELL_CV_THRESHOLD = 0.60
# Minimum fraction of image area that detected cells must cover
GRID_MIN_COVERAGE = 0.25

KNOWN_FIELDS = {
    "owner_name": "VARCHAR(255)",
    "property_use": "VARCHAR(100)",
    "site_number": "VARCHAR(50)",
    "plot_number": "VARCHAR(50)",
    "area": "VARCHAR(50)",
    "dimensions": "VARCHAR(50)",
    "registration_date": "VARCHAR(50)",
    "north": "VARCHAR(255)",
    "south": "VARCHAR(255)",
    "east": "VARCHAR(255)",
    "west": "VARCHAR(255)",
    "khata_number": "VARCHAR(50)",
    "ward_number": "VARCHAR(50)",
    "village": "VARCHAR(100)",
    "district": "VARCHAR(100)",
    "taluk": "VARCHAR(100)",
    "address": "TEXT",
    "father_name": "VARCHAR(255)",
}