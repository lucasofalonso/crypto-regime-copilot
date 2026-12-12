from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_RAW_YAHOO_DIR = DATA_RAW_DIR / "yahoo"
KB_DIR = PROJECT_ROOT / "kb"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
RECORDED_ANSWERS_PATH = PROJECT_ROOT / "demo" / "recorded_answers.json"
