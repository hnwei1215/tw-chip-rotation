from __future__ import annotations

import numpy as np
import pandas as pd


def score_baseline_themes(
    theme_features: pd.DataFrame,
    weights: dict[str, float] | None = None,
    use_margin_risk: bool = True,
    use_etf_flow: bool = True,
    use_settlement_regime: bool = True,
) -> pd.DataFrame:
    """Track A: Transparent multi-factor Z-score theme scoring with ablation toggles."""
    if theme_features.empty:
        return theme_features.copy()

    w = dict(
        weights
        or {
            "spot_chips": 0.40,
            "margin_risk": 0.20,
            "etf_flow": 0.20,
            "settlement_regime": 0.20,
        }
    )
    w_spot = float(w.get("spot_chips", 0.40))
    w_margin = float(w.get("margin_risk", 0.20)) if use_margin_risk else 0.0
    w_etf = float(w.get("etf_flow", 0.20)) if use_etf_flow else 0.0
    w_settle = float(w.get("settlement_regime", 0.20)) if use_settlement_regime else 0.0

    w_sum = max(w_spot + w_margin + w_etf + w_settle, 1e-9)
    df = theme_features.copy()
    raw_z = (
        w_spot * df["spot_chip_score"].fillna(0.0)
        + w_margin * df["margin_risk_score"].fillna(0.0)
        + w_etf * df["etf_flow_score"].fillna(0.0)
        + w_settle * df["settlement_adj_score"].fillna(0.0)
    ) / w_sum

    # Map composite Z-score smoothly onto 0-100 interpretable score
    df["baseline_z"] = raw_z
    df["baseline_score"] = (50.0 + 18.0 * raw_z).clip(0.0, 100.0)
    df["ml_score"] = np.nan
    df["final_score"] = df["baseline_score"]

    # Cross-sectional rank per (trade_date, track): rank 1 = strongest theme
    df["theme_rank"] = (
        df.groupby(["trade_date", "track"])["final_score"]
        .rank(ascending=False, method="first")
        .astype(int)
    )
    df["theme_rank_pct"] = (
        df.groupby(["trade_date", "track"])["final_score"]
        .rank(ascending=False, pct=True)
    )
    return df
