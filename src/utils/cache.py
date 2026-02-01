# src/utils/cache.py

import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict

CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def load_cache(key: str, max_age_days: int) -> Optional[Dict]:
    path = _cache_path(key)
    if not path.exists():
        return None

    with open(path, "r") as f:
        payload = json.load(f)

    timestamp = datetime.fromisoformat(payload["timestamp"])
    if datetime.utcnow() - timestamp > timedelta(days=max_age_days):
        return None

    return payload["data"]


def save_cache(key: str, data: Dict) -> None:
    payload = {
        "timestamp": datetime.utcnow().isoformat(),
        "data": data,
    }
    with open(_cache_path(key), "w") as f:
        json.dump(payload, f, indent=2)
