# main.py

from datetime import datetime

from config.universe import UNIVERSE
from src.research.pair_correlation import compute_pairwise_correlations
from src.research.cointegration import engle_granger_test, align_price_series
from src.research.spread_diagnostics import spread_diagnostics
from src.trading.signal_rules import generate_pair_signals
from src.research.rolling_cointegration import rolling_cointegration_test

from src.system.pair_registry import (
    load_registry,
    save_registry,
    pair_key,
)
from src.research.lifecycle import PairLifecycle, PairState


def main():
    # ------------------------------------------------------------------
    # Load persistent pair registry (Step 8)
    # ------------------------------------------------------------------
    registry = load_registry()

    # ------------------------------------------------------------------
    # Pair discovery (correlation filter)
    # ------------------------------------------------------------------
    pairs = compute_pairwise_correlations(
        tickers=UNIVERSE,
        min_overlap_days=252,
        corr_threshold=0.7,
    )

    print("\nCandidate pairs (by return correlation):\n")
    for t1, t2, corr in pairs:
        print(f"{t1:5s} - {t2:5s} | corr = {corr:.3f}")

    print("\nRolling cointegration + trading readiness:\n")

    # ------------------------------------------------------------------
    # Process each candidate pair
    # ------------------------------------------------------------------
    for t1, t2, _ in pairs:
        key = pair_key(t1, t2)

        try:
            # ----------------------------------------------------------
            # Run rolling cointegration (formation stability)
            # ----------------------------------------------------------
            roll = rolling_cointegration_test(t1, t2)

            # ----------------------------------------------------------
            # Initialize lifecycle if new pair
            # ----------------------------------------------------------
            if key not in registry:
                registry[key] = PairLifecycle(
                    ticker_x=t1,
                    ticker_y=t2,
                    state=PairState.CANDIDATE,
                    pass_ratio=0.0,
                    last_updated="",
                )

            lifecycle = registry[key]

            # ----------------------------------------------------------
            # Transition lifecycle state
            # ----------------------------------------------------------
            new_state = lifecycle.transition(roll)

            lifecycle.state = new_state
            lifecycle.pass_ratio = roll["pass_ratio"]
            lifecycle.last_updated = datetime.utcnow().isoformat()

            # ----------------------------------------------------------
            # Print non-tradable states
            # ----------------------------------------------------------
            if lifecycle.state != PairState.ACTIVE:
                print(
                    f"{t1:5s} - {t2:5s} | "
                    f"{lifecycle.state.value} | "
                    f"pass_ratio={roll['pass_ratio']:.2f}"
                )
                continue

            # ----------------------------------------------------------
            # ACTIVE pairs only: diagnostics + signal
            # ----------------------------------------------------------
            coint = engle_granger_test(t1, t2)
            prices = align_price_series(t1, t2)

            diag = spread_diagnostics(
                prices,
                hedge_ratio=coint["hedge_ratio"],
                intercept=coint["intercept"],
            )

            spread = prices["x"] - (
                coint["intercept"] + coint["hedge_ratio"] * prices["y"]
            )
            zscore = (spread - diag["spread_mean"]) / diag["spread_std"]

            signals = generate_pair_signals(
                zscore=zscore,
                half_life=diag["half_life"],
            )

            print(
                f"{t1:5s} - {t2:5s} | "
                f"ACTIVE | "
                f"pass_ratio={roll['pass_ratio']:.2f} | "
                f"latest_z={zscore.iloc[-1]:.2f} | "
                f"position={signals['position'].iloc[-1]}"
            )

        except Exception as e:
            print(f"{t1} - {t2} | ERROR: {e}")

    # ------------------------------------------------------------------
    # Persist registry state (Step 8 memory)
    # ------------------------------------------------------------------
    save_registry(registry)


if __name__ == "__main__":
    main()
