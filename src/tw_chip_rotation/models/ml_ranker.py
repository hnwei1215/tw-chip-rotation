from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from ..config import AppConfig


ML_FEATURE_COLS = [
    "spot_chip_score",
    "margin_risk_score",
    "etf_flow_score",
    "settlement_adj_score",
    "foreign_intensity",
    "active_trust_intensity",
    "passive_trust_intensity",
    "chip_5d_intensity",
    "chip_10d_intensity",
    "slope_intensity",
    "chip_breadth",
    "persist_5d_avg",
    "theme_ret_20d",
    "theme_above_ma20",
    "day_trade_avg",
    "heavyweight_bias",
    "foreign_oi_z",
    "retail_mtx_long_short_ratio",
    "days_to_weekly_expiry",
    "days_to_monthly_expiry",
    "days_to_ftse_expiry",
]


@dataclass
class WalkForwardMLResult:
    scored_df: pd.DataFrame
    feature_importance: pd.DataFrame
    oos_ic_baseline: float
    oos_ic_lgbm: float
    oos_ic_ridge: float
    oos_dates_count: int


def _compute_theme_forward_returns(
    theme_df: pd.DataFrame,
    stock_panel: pd.DataFrame,
    curated_constituents: pd.DataFrame,
    horizon_days: int = 5,
) -> pd.DataFrame:
    """Compute strictly forward theme equal-weight open-to-close excess return over `horizon_days` for ML target."""
    sp = stock_panel[["trade_date", "stock_id", "open", "close"]].copy()
    sp["trade_date"] = pd.to_datetime(sp["trade_date"]).dt.date
    sp = sp.sort_values(["stock_id", "trade_date"])

    # Next trading day open -> close at t + horizon_days (tradable forward return!)
    g = sp.groupby("stock_id")
    sp["next_open"] = g["open"].shift(-1)
    sp["fwd_close"] = g["close"].shift(-horizon_days)
    sp["fwd_ret"] = (sp["fwd_close"] / sp["next_open"].replace(0, np.nan)) - 1.0

    m = curated_constituents[["theme_id", "stock_id", "effective_date"]].copy()
    m["effective_date"] = pd.to_datetime(m["effective_date"]).dt.date
    joined = sp.merge(m, on="stock_id", how="inner")
    joined = joined[joined["trade_date"] >= joined["effective_date"]]
    th_ret = joined.groupby(["trade_date", "theme_id"], as_index=False)["fwd_ret"].mean()

    # Cross-sectional excess return (market neutral label for ranking)
    th_ret["mkt_avg_fwd"] = th_ret.groupby("trade_date")["fwd_ret"].transform("mean")
    th_ret["target_excess_ret"] = th_ret["fwd_ret"] - th_ret["mkt_avg_fwd"]
    return theme_df.merge(th_ret[["trade_date", "theme_id", "target_excess_ret"]], on=["trade_date", "theme_id"], how="left")


def run_walk_forward_ml(
    cfg: AppConfig,
    scored_baseline: pd.DataFrame,
    stock_panel: pd.DataFrame,
    curated_constituents: pd.DataFrame,
) -> WalkForwardMLResult:
    """Track B: Strictly causal Walk-Forward ML ranker (LightGBM + Ridge) with Embargo gap.

    Trains only on dates <= test_start - embargo_days - horizon_days so no target label ever
    overlaps the out-of-sample test window.
    """
    ml_cfg = cfg.settings.get("ml", {})
    horizon = int(ml_cfg.get("target_horizon_days", 5))
    min_train_days = int(ml_cfg.get("min_train_days", 360))
    embargo = int(ml_cfg.get("embargo_days", 10))
    step_days = int(ml_cfg.get("retrain_every_days", 60))

    df = scored_baseline.copy()
    cur_mask = df["track"] == "curated"
    cur_df = _compute_theme_forward_returns(df[cur_mask].copy(), stock_panel, curated_constituents, horizon_days=horizon)

    all_dates = sorted(cur_df["trade_date"].unique().tolist())
    use_cols = [c for c in ML_FEATURE_COLS if c in cur_df.columns]

    pred_lgbm = pd.Series(np.nan, index=cur_df.index, dtype=float)
    pred_ridge = pd.Series(np.nan, index=cur_df.index, dtype=float)
    importances: list[np.ndarray] = []

    if len(all_dates) > min_train_days + embargo + horizon + 20:
        for test_start_idx in range(min_train_days + embargo + horizon, len(all_dates), step_days):
            train_end_idx = test_start_idx - embargo - horizon
            test_end_idx = min(test_start_idx + step_days, len(all_dates))
            train_dates = set(all_dates[:train_end_idx])
            test_dates = set(all_dates[test_start_idx:test_end_idx])

            tr = cur_df[cur_df["trade_date"].isin(train_dates)].dropna(subset=["target_excess_ret"])
            te = cur_df[cur_df["trade_date"].isin(test_dates)]
            if len(tr) < 200 or te.empty:
                continue

            X_tr = tr[use_cols].fillna(0.0).to_numpy(dtype=float)
            y_tr = tr["target_excess_ret"].to_numpy(dtype=float)
            X_te = te[use_cols].fillna(0.0).to_numpy(dtype=float)

            # Standardize for Ridge
            mu = X_tr.mean(axis=0)
            sd = np.where(X_tr.std(axis=0) == 0, 1.0, X_tr.std(axis=0))
            ridge = Ridge(alpha=50.0)
            ridge.fit((X_tr - mu) / sd, y_tr)
            pred_ridge.loc[te.index] = ridge.predict((X_te - mu) / sd)

            # Shallow regularized LightGBM to prevent overfitting
            lgbm = LGBMRegressor(
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            )
            lgbm.fit(X_tr, y_tr)
            pred_lgbm.loc[te.index] = lgbm.predict(X_te)
            importances.append(lgbm.feature_importances_.astype(float))

    cur_df["ml_raw_lgbm"] = pred_lgbm
    cur_df["ml_raw_ridge"] = pred_ridge
    # Ensemble 60% LGBM + 40% Ridge, normalized cross-sectionally to 0-100
    cur_df["ml_raw"] = 0.6 * cur_df["ml_raw_lgbm"] + 0.4 * cur_df["ml_raw_ridge"]

    def _to_100(s: pd.Series) -> pd.Series:
        if s.isna().all():
            return s
        sd = s.std(ddof=0)
        if sd == 0 or np.isnan(sd):
            return pd.Series(50.0, index=s.index)
        return (50.0 + 18.0 * (s - s.mean()) / sd).clip(0.0, 100.0)

    cur_df["ml_score"] = cur_df.groupby("trade_date")["ml_raw"].transform(_to_100)

    # Compute out-of-sample Spearman Rank IC comparison on dates where ML predictions exist
    oos = cur_df.dropna(subset=["ml_raw", "target_excess_ret"])
    ic_base, ic_lgb, ic_rid = [], [], []
    for _, grp in oos.groupby("trade_date"):
        if len(grp) < 4:
            continue
        ic_base.append(grp["baseline_score"].corr(grp["target_excess_ret"], method="spearman"))
        ic_lgb.append(grp["ml_raw_lgbm"].corr(grp["target_excess_ret"], method="spearman"))
        ic_rid.append(grp["ml_raw_ridge"].corr(grp["target_excess_ret"], method="spearman"))

    oos_ic_base = float(np.nanmean(ic_base)) if ic_base else 0.0
    oos_ic_lgb = float(np.nanmean(ic_lgb)) if ic_lgb else 0.0
    oos_ic_rid = float(np.nanmean(ic_rid)) if ic_rid else 0.0

    # Merge ml_score back into full scored_df
    out = df.merge(
        cur_df[["trade_date", "theme_id", "track", "ml_score"]],
        on=["trade_date", "theme_id", "track"],
        how="left",
        suffixes=("", "_new"),
    )
    if "ml_score_new" in out.columns:
        out["ml_score"] = out["ml_score_new"]
        out = out.drop(columns=["ml_score_new"])

    if importances:
        mean_imp = np.mean(importances, axis=0)
        imp_df = pd.DataFrame({"feature": use_cols, "importance": mean_imp}).sort_values("importance", ascending=False)
    else:
        imp_df = pd.DataFrame({"feature": use_cols, "importance": [0.0] * len(use_cols)})

    return WalkForwardMLResult(
        scored_df=out,
        feature_importance=imp_df,
        oos_ic_baseline=oos_ic_base,
        oos_ic_lgbm=oos_ic_lgb,
        oos_ic_ridge=oos_ic_rid,
        oos_dates_count=int(oos["trade_date"].nunique()),
    )
