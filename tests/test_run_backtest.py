from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.run_backtest import sample_mean_variance_strategy


def test_sample_mean_variance_strategy_respects_config_bounds() -> None:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-01", periods=120, freq="B")
    # Give asset A a strong positive drift so an unconstrained MV solver hits the upper bound.
    returns = pd.DataFrame(
        {
            "A": 0.003 + rng.normal(0.0, 0.005, len(dates)),
            "B": 0.0005 + rng.normal(0.0, 0.01, len(dates)),
            "C": 0.0002 + rng.normal(0.0, 0.01, len(dates)),
            "D": 0.0001 + rng.normal(0.0, 0.01, len(dates)),
            "E": 0.0000 + rng.normal(0.0, 0.01, len(dates)),
        },
        index=dates,
    )
    config = {
        "bounds": (0.0, 0.25),
        "turnover_penalty": 0.001,
    }
    result = sample_mean_variance_strategy(
        train_returns=returns,
        val_returns=returns.iloc[-20:],
        previous_weights=None,
        config=config,
    )
    weights = result["weights"]
    assert float(weights.max()) <= 0.25 + 1e-4
    assert np.isclose(float(weights.sum()), 1.0, atol=1e-5)
