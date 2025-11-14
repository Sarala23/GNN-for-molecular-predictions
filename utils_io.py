# edgewise/utils_io.py
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def to_dict(obj):
    try:
        return dict(obj)
    except Exception:
        return getattr(obj, "__dict__", {})
