from enum import Enum
from dataclasses import dataclass
from typing import Dict


class PairState(str, Enum):
    CANDIDATE = "CANDIDATE"
    FORMED = "FORMED"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    BROKEN = "BROKEN"


@dataclass
class PairLifecycle:
    ticker_x: str
    ticker_y: str
    state: PairState
    pass_ratio: float
    last_updated: str

    def transition(self, metrics: Dict) -> PairState:
        """
        Decide next state based on rolling cointegration metrics.
        """

        pass_ratio = metrics["pass_ratio"]
        is_active = metrics["is_active"]

        if self.state == PairState.CANDIDATE:
            if pass_ratio >= 0.6:
                return PairState.FORMED

        elif self.state == PairState.FORMED:
            if is_active:
                return PairState.ACTIVE

        elif self.state == PairState.ACTIVE:
            if not is_active:
                return PairState.PAUSED

        elif self.state == PairState.PAUSED:
            if is_active:
                return PairState.ACTIVE
            elif pass_ratio < 0.2:
                return PairState.BROKEN

        return self.state
