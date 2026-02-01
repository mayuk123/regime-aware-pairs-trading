import json
from pathlib import Path
from datetime import datetime
from typing import Dict

from src.research.lifecycle import PairLifecycle, PairState


REGISTRY_PATH = Path("data/pair_registry.json")


def load_registry() -> Dict[str, PairLifecycle]:
    if not REGISTRY_PATH.exists():
        return {}

    raw = json.loads(REGISTRY_PATH.read_text())
    registry = {}

    for key, v in raw.items():
        registry[key] = PairLifecycle(
            ticker_x=v["ticker_x"],
            ticker_y=v["ticker_y"],
            state=PairState(v["state"]),
            pass_ratio=v["pass_ratio"],
            last_updated=v["last_updated"],
        )

    return registry


def save_registry(registry: Dict[str, PairLifecycle]) -> None:
    REGISTRY_PATH.parent.mkdir(exist_ok=True)

    out = {
        k: {
            "ticker_x": v.ticker_x,
            "ticker_y": v.ticker_y,
            "state": v.state.value,
            "pass_ratio": v.pass_ratio,
            "last_updated": v.last_updated,
        }
        for k, v in registry.items()
    }

    REGISTRY_PATH.write_text(json.dumps(out, indent=2))


def pair_key(x: str, y: str) -> str:
    return f"{x}__{y}"
