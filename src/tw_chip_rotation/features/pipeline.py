from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import numpy as np
import pandas as pd

from ..config import AppConfig
from ..storage.warehouse import Warehouse
from ..themes.dynamic_cluster import compute_dynamic_clusters
from .etf_flows import compute_etf_features
from .settlement import compute_futures_settlement_regime


@dataclass
class FeatureBundle:
    stock_panel: pd.DataFrame
    theme_features: pd.DataFrame
    regime_df: pd.DataFrame
    dynamic_clusters: pd.DataFrame


def _winsorize_zscore(series: pd.Series, limits: tuple[float, float] = (0.01, 0.99)) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if len(s) < 2:
        return pd.Series(0.0, index=s.index)
    lo, hi = s.quantile(limits[0]), s.quantile(limits[1])
    clipped = s.clip(lo, hi)
    std = clipped.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(0.0, index=s.index)
    return ((clipped - clipped.mean()) / std).clip(-3.5, 3.5)


def _compute_stock_panel(
    cfg: AppConfig,
    prices: pd.DataFrame,
    inst: pd.DataFrame,
    margin: pd.DataFrame,
    tdcc: pd.DataFrame,
    stock_etf: pd.DataFrame,
) -> pd.DataFrame:
    df = prices.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df = df.sort_values(["stock_id", "trade_date"]).reset_index(drop=True)

    # Merge institutional
    if not inst.empty:
        ins = inst.copy()
        ins["trade_date"] = pd.to_datetime(ins["trade_date"]).dt.date
        df = df.merge(
            ins[
                [
                    "trade_date",
                    "stock_id",
                    "foreign_net_twd",
                    "trust_net_twd",
                    "dealer_self_net_twd",
                    "dealer_hedge_net_twd",
                    "total_inst_net_twd",
                ]
            ],
            on=["trade_date", "stock_id"],
            how="left",
        )
    for c in ["foreign_net_twd", "trust_net_twd", "dealer_self_net_twd", "dealer_hedge_net_twd", "total_inst_net_twd"]:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0)

    # Merge ETF active/passive trust decomposition & event flags
    if not stock_etf.empty:
        se = stock_etf[
            [
                "trade_date",
                "stock_id",
                "passive_trust_twd",
                "active_trust_twd",
                "etf_event_state",
                "etf_event_score",
                "quarter_dress_signal",
            ]
        ].copy()
        df = df.merge(se, on=["trade_date", "stock_id"], how="left")
    else:
        df["passive_trust_twd"] = 0.0
        df["active_trust_twd"] = df["trust_net_twd"]
        df["etf_event_state"] = "NONE"
        df["etf_event_score"] = 0.0
        df["quarter_dress_signal"] = 0.0

    df["passive_trust_twd"] = df["passive_trust_twd"].fillna(0.0)
    df["active_trust_twd"] = df["active_trust_twd"].fillna(df["trust_net_twd"])
    df["etf_event_state"] = df["etf_event_state"].fillna("NONE")
    df["etf_event_score"] = df["etf_event_score"].fillna(0.0)
    df["quarter_dress_signal"] = df["quarter_dress_signal"].fillna(0.0)

    # Merge margin/short/day-trade
    if not margin.empty:
        mg = margin.copy()
        mg["trade_date"] = pd.to_datetime(mg["trade_date"]).dt.date
        df = df.merge(
            mg[
                [
                    "trade_date",
                    "stock_id",
                    "margin_net_chg_shares",
                    "short_net_chg_shares",
                    "sbl_short_chg_shares",
                    "day_trade_shares",
                    "day_trade_ratio",
                ]
            ],
            on=["trade_date", "stock_id"],
            how="left",
        )
    for c in ["margin_net_chg_shares", "short_net_chg_shares", "sbl_short_chg_shares", "day_trade_shares", "day_trade_ratio"]:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0)

    # Recompute day_trade_ratio if missing
    zero_dt = (df["day_trade_ratio"] == 0) & (df["day_trade_shares"] > 0) & (df["volume"] > 0)
    df.loc[zero_dt, "day_trade_ratio"] = (df.loc[zero_dt, "day_trade_shares"] / df.loc[zero_dt, "volume"]).clip(0.0, 1.0)

    # Merge weekly TDCC strictly causally: available_date <= trade_date!
    if tdcc is not None and not tdcc.empty:
        td = tdcc.copy()
        td["available_ts"] = pd.to_datetime(td["available_date"]).astype("datetime64[ns]")
        td = td.sort_values(["stock_id", "available_ts"]).reset_index(drop=True)
        td["major_400_chg_1w"] = td.groupby("stock_id")["major_400_pct"].diff(1).fillna(0.0)
        td["major_400_chg_4w"] = td.groupby("stock_id")["major_400_pct"].diff(4).fillna(0.0)
        td["major_1000_chg_1w"] = td.groupby("stock_id")["major_1000_pct"].diff(1).fillna(0.0)

        df["trade_ts"] = pd.to_datetime(df["trade_date"]).astype("datetime64[ns]")
        # merge_asof requires global sort on key
        df_sorted = df.sort_values("trade_ts").reset_index(drop=True)
        td_sorted = td[
            ["available_ts", "stock_id", "major_400_pct", "major_400_chg_1w", "major_400_chg_4w", "major_1000_chg_1w"]
        ].sort_values("available_ts")
        df = pd.merge_asof(
            df_sorted,
            td_sorted,
            left_on="trade_ts",
            right_on="available_ts",
            by="stock_id",
            direction="backward",
        )
        df = df.drop(columns=["trade_ts", "available_ts"]).sort_values(["stock_id", "trade_date"]).reset_index(drop=True)
    for c in ["major_400_pct", "major_400_chg_1w", "major_400_chg_4w", "major_1000_chg_1w"]:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0)

    # Stock-level technical & normalized chip indicators (strictly causal)
    g = df.groupby("stock_id", group_keys=False)
    df["daily_ret"] = (df["close"] / df["prev_close"].replace(0, np.nan) - 1.0).fillna(0.0)
    df["adv_20d"] = g["turnover_twd"].transform(lambda x: x.rolling(20, min_periods=5).mean())

    # True Range & ATR-14
    atr_win = int(cfg.settings["strategy"].get("atr_window", 14))
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["prev_close"]).abs()
    tr3 = (df["low"] - df["prev_close"]).abs()
    df["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))
    df["atr"] = g["tr"].transform(lambda x: x.rolling(atr_win, min_periods=5).mean()).fillna(df["close"] * 0.025)

    # Chip intensities normalized by daily turnover
    denom = df["turnover_twd"].clip(lower=1e6)
    df["foreign_int"] = (df["foreign_net_twd"] / denom).clip(-0.5, 0.5)
    df["active_trust_int"] = (df["active_trust_twd"] / denom).clip(-0.4, 0.4)
    df["passive_trust_int"] = (df["passive_trust_twd"] / denom).clip(-0.4, 0.4)
    df["dealer_self_int"] = (df["dealer_self_net_twd"] / denom).clip(-0.3, 0.3)
    df["core_chip_int"] = 0.48 * df["foreign_int"] + 0.38 * df["active_trust_int"] + 0.14 * df["dealer_self_int"]

    # Trend persistence & 5d/10d institutional accumulation (aligned with real Taiwan T+5..T+10 wave!)
    df["chip_3d"] = g["core_chip_int"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    df["chip_5d"] = g["core_chip_int"].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df["chip_10d"] = g["core_chip_int"].transform(lambda x: x.rolling(10, min_periods=1).mean())
    df["chip_20d"] = g["core_chip_int"].transform(lambda x: x.rolling(20, min_periods=3).mean())
    df["chip_slope"] = df["chip_5d"] - df["chip_20d"]
    df["inst_buy_persist_5d"] = g["core_chip_int"].transform(lambda x: (x > 0).rolling(5, min_periods=1).mean())

    # Price trend confirmation (avoid catching falling knives with 1-day bounce)
    df["ma20"] = g["close"].transform(lambda x: x.rolling(20, min_periods=5).mean())
    df["above_ma20"] = (df["close"] >= df["ma20"]).astype(float)
    df["ret_10d"] = g["close"].transform(lambda x: x.pct_change(10)).fillna(0.0).clip(-0.35, 0.50)
    df["ret_20d"] = g["close"].transform(lambda x: x.pct_change(20)).fillna(0.0).clip(-0.40, 0.70)

    # Margin retail divergence & SBL covering
    vol_denom = df["volume"].clip(lower=1000.0)
    df["margin_chg_ratio"] = (df["margin_net_chg_shares"] / vol_denom).clip(-0.3, 0.3)
    df["sbl_cover_ratio"] = (-df["sbl_short_chg_shares"] / vol_denom).clip(-0.2, 0.2)
    # Day-trade overheat: rolling 60d rank percentile
    df["dt_pct_rank"] = g["day_trade_ratio"].transform(
        lambda x: x.rolling(60, min_periods=15).rank(pct=True)
    ).fillna(0.5)
    ovh_th = float(cfg.settings["factors"].get("day_trade_overheat_pct", 0.85))
    df["dt_overheat_penalty"] = np.where(df["dt_pct_rank"] > ovh_th, (df["dt_pct_rank"] - ovh_th) / (1.0 - ovh_th), 0.0)

    # V2 Stock-level composite selection score: emphasize 5d/10d institutional accumulation + trend alignment
    # (de-emphasize single-day chase which exhibits T+1 mean reversion in Taiwan!)
    df["stock_chip_score"] = (
        1.4 * df["chip_10d"]
        + 1.0 * df["chip_5d"]
        + 0.45 * df["chip_slope"]
        + 0.12 * df["inst_buy_persist_5d"]
        + 0.35 * df["active_trust_int"]
        + 0.25 * df["ret_20d"]
        + 0.08 * df["above_ma20"]
        + 0.15 * df["sbl_cover_ratio"]
        - 0.30 * df["margin_chg_ratio"].clip(lower=0.0)
        - 0.40 * df["dt_overheat_penalty"]
        + 0.04 * df["major_400_chg_1w"].clip(-3.0, 3.0)
        + 0.15 * df["etf_event_score"]
    )
    # Liquidity eligibility flag
    min_adv = float(cfg.settings["data"].get("min_adv_20d_twd", 3e7))
    min_px = float(cfg.settings["data"].get("min_price_twd", 10.0))
    df["is_liquid"] = (df["adv_20d"] >= min_adv) & (df["close"] >= min_px)

    return df


def _aggregate_theme_features(
    stock_panel: pd.DataFrame,
    membership: pd.DataFrame,
    regime_df: pd.DataFrame,
    theme_etf_df: pd.DataFrame,
    track: str,
    winsor_limits: tuple[float, float],
) -> pd.DataFrame:
    if membership.empty or stock_panel.empty:
        return pd.DataFrame()

    if track == "curated":
        m = membership.copy()
        m["effective_date"] = pd.to_datetime(m["effective_date"]).dt.date
        merged = stock_panel.merge(m, on="stock_id", how="inner")
        # Strictly enforce effective_date <= trade_date to prevent look-ahead bias!
        merged = merged[merged["trade_date"] >= merged["effective_date"]].copy()
    else:
        # Dynamic clusters: join each trading day to the latest cluster snapshot <= trade_date
        c = membership.copy()
        c["cluster_ts"] = pd.to_datetime(c["trade_date"]).astype("datetime64[ns]")
        c_dates = sorted(c["cluster_ts"].unique())
        sp_dates = pd.DataFrame({"trade_ts": pd.Series(sorted(pd.to_datetime(stock_panel["trade_date"]).unique())).astype("datetime64[ns]")})
        c_date_df = pd.DataFrame({"cluster_ts": pd.Series(c_dates).astype("datetime64[ns]")})
        date_map = pd.merge_asof(sp_dates, c_date_df, left_on="trade_ts", right_on="cluster_ts", direction="backward").dropna()
        if date_map.empty:
            return pd.DataFrame()
        date_map["trade_date"] = date_map["trade_ts"].dt.date
        expanded = date_map[["trade_date", "cluster_ts"]].merge(
            c.drop(columns=["trade_date"], errors="ignore").rename(columns={"cluster_id": "theme_id"}),
            on="cluster_ts",
            how="inner",
        )
        expanded["theme_name"] = expanded["theme_id"].astype(str)
        expanded["heavyweight_bias"] = 0.30
        merged = stock_panel.merge(
            expanded[["trade_date", "theme_id", "theme_name", "stock_id", "heavyweight_bias"]],
            on=["trade_date", "stock_id"],
            how="inner",
        )

    # Keep liquid stocks when computing theme chip intensity
    merged = merged[merged["is_liquid"]].copy()
    if merged.empty:
        return pd.DataFrame()

    # Turnover-weighted helpers (blend 5d/10d institutional accumulation + relative strength)
    merged["w_foreign"] = merged["foreign_int"] * merged["turnover_twd"]
    merged["w_active_trust"] = merged["active_trust_int"] * merged["turnover_twd"]
    merged["w_passive_trust"] = merged["passive_trust_int"] * merged["turnover_twd"]
    merged["w_dealer"] = merged["dealer_self_int"] * merged["turnover_twd"]
    merged["w_chip_5d"] = merged["chip_5d"] * merged["turnover_twd"]
    merged["w_chip_10d"] = merged["chip_10d"] * merged["turnover_twd"]
    merged["w_slope"] = merged["chip_slope"] * merged["turnover_twd"]
    merged["inst_pos"] = (merged["chip_5d"] > 0).astype(float)

    agg = merged.groupby(["trade_date", "theme_id", "theme_name"], as_index=False).agg(
        n_stocks=("stock_id", "nunique"),
        tot_turnover=("turnover_twd", "sum"),
        w_foreign=("w_foreign", "sum"),
        w_active_trust=("w_active_trust", "sum"),
        w_passive_trust=("w_passive_trust", "sum"),
        w_dealer=("w_dealer", "sum"),
        w_chip_5d=("w_chip_5d", "sum"),
        w_chip_10d=("w_chip_10d", "sum"),
        w_slope=("w_slope", "sum"),
        chip_breadth=("inst_pos", "mean"),
        persist_5d_avg=("inst_buy_persist_5d", "mean"),
        theme_ret_20d=("ret_20d", "mean"),
        theme_above_ma20=("above_ma20", "mean"),
        margin_chg_avg=("margin_chg_ratio", "mean"),
        sbl_cover_avg=("sbl_cover_ratio", "mean"),
        day_trade_avg=("day_trade_ratio", "mean"),
        dt_overheat_avg=("dt_overheat_penalty", "mean"),
        tdcc_400_chg_avg=("major_400_chg_1w", "mean"),
        etf_event_avg=("etf_event_score", "mean"),
        quarter_dress_avg=("quarter_dress_signal", "mean"),
        heavyweight_bias=("heavyweight_bias", "mean"),
        has_eff_guard=("etf_event_state", lambda s: int((s == "EFFECTIVE_ADD_GUARD").any())),
        has_pre_add=("etf_event_state", lambda s: int((s == "PRE_EFFECTIVE_ADD").any())),
        has_pre_del=("etf_event_state", lambda s: int((s == "PRE_EFFECTIVE_DEL").any())),
    )

    agg = agg[agg["n_stocks"] >= 2].copy()
    if agg.empty:
        return pd.DataFrame()

    denom = agg["tot_turnover"].clip(lower=1e6)
    agg["foreign_intensity"] = agg["w_foreign"] / denom
    agg["active_trust_intensity"] = agg["w_active_trust"] / denom
    agg["passive_trust_intensity"] = agg["w_passive_trust"] / denom
    agg["dealer_intensity"] = agg["w_dealer"] / denom
    agg["chip_5d_intensity"] = agg["w_chip_5d"] / denom
    agg["chip_10d_intensity"] = agg["w_chip_10d"] / denom
    agg["slope_intensity"] = agg["w_slope"] / denom

    # Event label summary
    def _ev_flag(r) -> str:
        flags = []
        if r["has_eff_guard"]:
            flags.append("EFF_REVERSAL_GUARD")
        if r["has_pre_add"]:
            flags.append("PRE_ADD")
        if r["has_pre_del"]:
            flags.append("PRE_DEL")
        return "|".join(flags) if flags else "NONE"

    agg["etf_event_flag"] = agg.apply(_ev_flag, axis=1)

    # Merge thematic ETF flow barometer
    if theme_etf_df is not None and not theme_etf_df.empty:
        agg = agg.merge(theme_etf_df, on=["trade_date", "theme_id"], how="left")
    else:
        agg["thematic_etf_flow_z"] = 0.0
        agg["thematic_etf_prem_z"] = 0.0
    agg["thematic_etf_flow_z"] = agg["thematic_etf_flow_z"].fillna(0.0)
    agg["thematic_etf_prem_z"] = agg["thematic_etf_prem_z"].fillna(0.0)

    # Merge settlement regime
    if regime_df is not None and not regime_df.empty:
        reg_cols = [
            "trade_date",
            "regime",
            "hw_style_tilt",
            "divergence_score",
            "foreign_oi_z",
            "retail_mtx_long_short_ratio",
            "days_to_weekly_expiry",
            "days_to_monthly_expiry",
            "days_to_ftse_expiry",
            "is_weekly_window",
            "is_monthly_window",
            "is_ftse_window",
        ]
        agg = agg.merge(regime_df[reg_cols], on="trade_date", how="left")
    else:
        agg["regime"] = "NEUTRAL"
        agg["hw_style_tilt"] = 0.0
        agg["divergence_score"] = 0.0
        agg["foreign_oi_z"] = 0.0
        agg["retail_mtx_long_short_ratio"] = 0.0
        agg["days_to_weekly_expiry"] = 99
        agg["days_to_monthly_expiry"] = 99
        agg["days_to_ftse_expiry"] = 99
        agg["is_weekly_window"] = False
        agg["is_monthly_window"] = False
        agg["is_ftse_window"] = False

    # Construct raw 4-pillar composites (V2: multi-day persistence + trend confirmation + chip breadth)
    agg["raw_spot_chip"] = (
        0.55 * agg["chip_10d_intensity"]
        + 0.40 * agg["chip_5d_intensity"]
        + 0.25 * agg["slope_intensity"]
        + 0.15 * agg["active_trust_intensity"]
        + 0.05 * (agg["chip_breadth"] - 0.5)
        + 0.04 * (agg["persist_5d_avg"] - 0.5)
        + 0.06 * agg["theme_ret_20d"]
        + 0.03 * (agg["theme_above_ma20"] - 0.5)
        + 0.005 * agg["tdcc_400_chg_avg"].clip(-3.0, 3.0)
    )
    agg["raw_margin_risk"] = (
        -0.45 * agg["margin_chg_avg"]
        + 0.40 * agg["sbl_cover_avg"]
        - 0.35 * agg["dt_overheat_avg"]
    )
    # ETF pillar: active trust boost over passive noise + rebalance event window + quarter-end dress * trust + thematic ETF flow
    trust_q_interaction = agg["quarter_dress_avg"] * np.sign(agg["active_trust_intensity"]) * agg["active_trust_intensity"].abs()
    agg["raw_etf_flow"] = (
        0.40 * agg["etf_event_avg"]
        + 0.30 * (agg["active_trust_intensity"] - 0.35 * agg["passive_trust_intensity"].abs())
        + 0.25 * agg["thematic_etf_flow_z"]
        + 0.15 * agg["thematic_etf_prem_z"]
        + 2.5 * trust_q_interaction
    )
    # Settlement pillar: Heavyweight vs Non-Heavyweight style tilt + spot-futures divergence
    # When hw_style_tilt < 0 (foreign pressing settlement), low-heavyweight themes get boosted and high-hw themes penalized!
    centered_hw = agg["heavyweight_bias"] - 0.40
    agg["raw_settlement_adj"] = agg["hw_style_tilt"] * centered_hw * 3.0 + 0.25 * agg["divergence_score"] * centered_hw

    # Cross-sectional Winsorized Z-scores per trade_date
    for raw_col, z_col in [
        ("raw_spot_chip", "spot_chip_score"),
        ("raw_margin_risk", "margin_risk_score"),
        ("raw_etf_flow", "etf_flow_score"),
        ("raw_settlement_adj", "settlement_adj_score"),
    ]:
        agg[z_col] = agg.groupby("trade_date")[raw_col].transform(lambda s: _winsorize_zscore(s, winsor_limits))

    agg["track"] = track
    return agg


def build_all_features(cfg: AppConfig, wh: Warehouse, save_to_db: bool = True) -> FeatureBundle:
    """Run full causal feature pipeline from DuckDB warehouse tables."""
    prices = wh.query_df("SELECT * FROM daily_prices WHERE is_etf = FALSE")
    inst = wh.query_df("SELECT * FROM daily_institutional")
    margin = wh.query_df("SELECT * FROM daily_margin_short")
    tdcc = wh.query_df("SELECT * FROM weekly_tdcc")
    futures = wh.query_df("SELECT * FROM daily_futures_oi")
    etf_flow = wh.query_df("SELECT * FROM etf_daily_flow")
    rebalance = wh.query_df("SELECT * FROM etf_rebalance_events")
    curated = wh.query_df("SELECT * FROM theme_constituents WHERE track = 'curated'")

    if prices.empty:
        raise ValueError("daily_prices is empty. Run data sync first.")

    trading_dates = sorted(pd.to_datetime(prices["trade_date"]).dt.date.unique().tolist())

    # Aggregate market foreign spot net flow
    mkt_foreign = (
        inst.assign(trade_date=pd.to_datetime(inst["trade_date"]).dt.date)
        .groupby("trade_date", as_index=False)["foreign_net_twd"]
        .sum()
        .rename(columns={"foreign_net_twd": "mkt_foreign_net_twd"})
        if not inst.empty
        else pd.DataFrame()
    )

    regime_df = compute_futures_settlement_regime(futures, mkt_foreign, settings=cfg.settings)
    stock_etf_df, theme_etf_df = compute_etf_features(cfg, inst, etf_flow, rebalance, trading_dates)
    stock_panel = _compute_stock_panel(cfg, prices, inst, margin, tdcc, stock_etf_df)

    # Dynamic rolling correlation clusters (Track 2)
    dc_cfg = cfg.settings["themes"]["dynamic_cluster"]
    if dc_cfg.get("enabled", True):
        dyn_clusters = compute_dynamic_clusters(
            prices_df=prices,
            futures_df=futures,
            lookback_days=int(dc_cfg.get("lookback_days", 60)),
            rebalance_weekday=int(dc_cfg.get("rebalance_weekday", 4)),
            min_corr_threshold=float(dc_cfg.get("min_corr_threshold", 0.45)),
            min_cluster_size=int(dc_cfg.get("min_cluster_size", 4)),
            max_cluster_size=int(dc_cfg.get("max_cluster_size", 20)),
        )
        if save_to_db and not dyn_clusters.empty:
            wh.upsert_df("dynamic_clusters", dyn_clusters)
    else:
        dyn_clusters = pd.DataFrame()

    w_limits = tuple(cfg.settings["factors"].get("winsorize_limits", [0.01, 0.99]))
    curated_feats = _aggregate_theme_features(stock_panel, curated, regime_df, theme_etf_df, "curated", w_limits)
    dynamic_feats = _aggregate_theme_features(stock_panel, dyn_clusters, regime_df, pd.DataFrame(), "dynamic", w_limits)

    theme_features = pd.concat([curated_feats, dynamic_feats], ignore_index=True)
    return FeatureBundle(
        stock_panel=stock_panel,
        theme_features=theme_features,
        regime_df=regime_df,
        dynamic_clusters=dyn_clusters,
    )
