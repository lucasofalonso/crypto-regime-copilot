from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_RAW_YAHOO_DIR = DATA_RAW_DIR / "yahoo"
DATA_INTERIM_DIR = DATA_DIR / "interim"
DATA_INTERIM_YAHOO_DIR = DATA_INTERIM_DIR / "yahoo"
