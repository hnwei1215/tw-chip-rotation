from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd


def _third_wednesday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (2 - first.weekday()) % 7
    return first + timedelta(days=offset + 14)


def _next_trading_day_on_or_after(target: date, trading_dates: list[date]) -> date | None:
    for d in trading_dates:
        if d >= target:
            return d
    return None


def build_settlement_calendar(trading_dates: list[date]) -> pd.DataFrame:
    """Compute exact trading-day countdowns to Weekly, Monthly TX, and FTSE Taiwan expiries.

    Handles Taiwan holiday rollovers automatically using the observed trading_dates list:
    - Weekly expiry: Every Wednesday (or next trading day if holiday).
    - Monthly TX expiry: 3rd Wednesday of each month (or next trading day if holiday).
    - FTSE Taiwan expiry: Second-to-last trading day of each month.
    """
    if not trading_dates:
        return pd.DataFrame()

    td_sorted = sorted(set(trading_dates))
    # Extend future business dates (+45 bdays) so the latest live day always has exact next-expiry countdowns
    future_bdays = [d.date() for d in pd.bdate_range(td_sorted[-1] + timedelta(days=1), td_sorted[-1] + timedelta(days=65))]
    ext_dates = sorted(set(td_sorted) | set(future_bdays))
    idx_map = {d: i for i, d in enumerate(ext_dates)}

    # 1. Monthly TX expiry dates (3rd Wednesday rolled forward to next trading day)
    months = sorted({(d.year, d.month) for d in ext_dates})
    monthly_expiries: list[date] = []
    ftse_expiries: list[date] = []
    for y, m in months:
        tw = _third_wednesday(y, m)
        m_exp = _next_trading_day_on_or_after(tw, ext_dates)
        if m_exp is not None:
            monthly_expiries.append(m_exp)
        month_days = [d for d in ext_dates if d.year == y and d.month == m]
        if len(month_days) >= 2:
            ftse_expiries.append(month_days[-2])
        elif len(month_days) == 1:
            ftse_expiries.append(month_days[-1])

    # 2. Weekly expiry dates (every Wednesday rolled forward)
    weekly_expiries_set: set[date] = set()
    cur = ext_dates[0]
    end = ext_dates[-1]
    while cur <= end:
        if cur.weekday() == 2:  # Wednesday
            w_exp = _next_trading_day_on_or_after(cur, ext_dates)
            if w_exp is not None:
                weekly_expiries_set.add(w_exp)
        cur += timedelta(days=1)
    weekly_expiries = sorted(weekly_expiries_set)

    def _countdown(d_idx: int, expiry_list: list[date]) -> int:
        for exp in expiry_list:
            e_idx = idx_map.get(exp)
            if e_idx is not None and e_idx >= d_idx:
                return e_idx - d_idx
        return 99

    rows = []
    for d in td_sorted:
        i = idx_map[d]
        dw = _countdown(i, weekly_expiries)
        dm = _countdown(i, monthly_expiries)
        df = _countdown(i, ftse_expiries)
        rows.append(
            {
                "trade_date": d,
                "days_to_weekly_expiry": dw,
                "days_to_monthly_expiry": dm,
                "days_to_ftse_expiry": df,
                "is_weekly_window": dw <= 2,
                "is_monthly_window": dm <= 5,
                "is_ftse_window": df <= 3,
                "is_monthly_expiry_day": dm == 0,
            }
        )
    return pd.DataFrame(rows)


def compute_futures_settlement_regime(
    futures_df: pd.DataFrame,
    market_foreign_spot_df: pd.DataFrame | None = None,
    settings: dict | None = None,
) -> pd.DataFrame:
    """Compute Foreign Spot-Futures Divergence, Settlement Pressure, Regime Switch, and Style Penalty."""
    if futures_df.empty:
        return pd.DataFrame()

    cfg_set = (settings or {}).get("settlement", {})
    oi_z_bear = float(cfg_set.get("foreign_oi_z_bear", -1.2))
    oi_z_bull = float(cfg_set.get("foreign_oi_z_bull", 0.8))
    hw_penalty_strength = float(cfg_set.get("heavyweight_penalty_strength", 0.35))

    tx = futures_df[futures_df["contract"] == "TX"].copy()
    if tx.empty:
        tx = futures_df.copy()
    tx["trade_date"] = pd.to_datetime(tx["trade_date"]).dt.date
    tx = tx.sort_values("trade_date").drop_duplicates("trade_date").reset_index(drop=True)

    cal = build_settlement_calendar(tx["trade_date"].tolist())
    df = tx.merge(cal, on="trade_date", how="left")

    # Join aggregate foreign spot flow across market
    if market_foreign_spot_df is not None and not market_foreign_spot_df.empty:
        ms = market_foreign_spot_df.copy()
        ms["trade_date"] = pd.to_datetime(ms["trade_date"]).dt.date
        df = df.merge(ms[["trade_date", "mkt_foreign_net_twd"]], on="trade_date", how="left")
        df["mkt_foreign_net_twd"] = df["mkt_foreign_net_twd"].fillna(0.0)
    else:
        df["mkt_foreign_net_twd"] = 0.0

    # Strictly causal rolling statistics (min_periods=20)
    oi_mean = df["foreign_oi_net"].rolling(60, min_periods=15).mean()
    oi_std = df["foreign_oi_net"].rolling(60, min_periods=15).std().replace(0, np.nan)
    df["foreign_oi_z"] = ((df["foreign_oi_net"] - oi_mean) / oi_std).fillna(0.0).clip(-3.5, 3.5)
    df["foreign_oi_chg_3d"] = df["foreign_oi_net"].diff(3).fillna(0.0)
    df["foreign_oi_chg_5d"] = df["foreign_oi_net"].diff(5).fillna(0.0)

    spot_3d = df["mkt_foreign_net_twd"].rolling(3, min_periods=1).sum()
    spot_std = spot_3d.rolling(60, min_periods=15).std().replace(0, np.nan)
    df["foreign_spot_3d_z"] = (spot_3d / spot_std).fillna(0.0).clip(-3.5, 3.5)

    # Guard against isolated zero/missing TAIEX closes before computing moving averages
    df["taiex_close"] = df["taiex_close"].where(df["taiex_close"] > 0, np.nan).ffill().bfill().fillna(0.0)
    # TAIEX 20-day (monthly) & 60-day (quarterly) trend filters to distinguish
    # bull-market foreign hedging arbitrage from genuine bearish breakdown
    df["taiex_ma20"] = df["taiex_close"].rolling(20, min_periods=5).mean()
    df["taiex_ma60"] = df["taiex_close"].rolling(60, min_periods=15).mean()
    df["taiex_ma20_slope"] = df["taiex_ma20"].diff(5).fillna(0.0)
    df["taiex_above_ma20"] = df["taiex_close"] >= df["taiex_ma20"]
    df["taiex_above_ma60"] = df["taiex_close"] >= df["taiex_ma60"]

    # Spot-Futures Divergence Detection
    # 1. Squeeze setup: Foreign aggressively covering futures shorts + buying spot + retail bearish
    df["squeeze_setup"] = (
        (df["foreign_oi_chg_3d"] > 4000.0)
        & (df["foreign_spot_3d_z"] > 0.3)
        & (df["retail_mtx_long_short_ratio"] < -0.1)
    )
    # 2. Settlement pressure / genuine breakdown: must confirm market weakness (below MA20) + foreign spot selling!
    df["settlement_pressure"] = (
        (~df["taiex_above_ma20"])
        & (df["foreign_oi_z"] <= oi_z_bear)
        & (df["is_monthly_window"] | df["is_ftse_window"])
        & (df["foreign_spot_3d_z"] < -0.4)
    )
    # 3. Bearish divergence: Spot slight buying but futures OI plunges sharply while index weakens
    df["spot_fut_bear_div"] = (~df["taiex_above_ma20"]) & (df["foreign_spot_3d_z"] > 0.2) & (df["foreign_oi_chg_3d"] < -6000.0)

    # Regime classification & Heavyweight vs Small-Cap style switch (V2 bull-market arbitrage aware)
    regimes: list[str] = []
    hw_style_adj: list[float] = []
    divergence_score: list[float] = []

    for _, r in df.iterrows():
        oi_z = float(r["foreign_oi_z"])
        spot_z = float(r["foreign_spot_3d_z"])
        above_ma20 = bool(r["taiex_above_ma20"])
        above_ma60 = bool(r["taiex_above_ma60"])
        ma20_down = float(r["taiex_ma20_slope"]) < 0.0
        in_settle = bool(r["is_monthly_window"] or r["is_ftse_window"])
        press = bool(r["settlement_pressure"])
        squeeze = bool(r["squeeze_setup"])
        bear_div = bool(r["spot_fut_bear_div"])

        # True bearish breakdown only when index breaks below both MA20 and (MA60 or downward MA20) with foreign spot outflow
        if (not above_ma20 and not above_ma60 and spot_z < -0.3) or (press and ma20_down) or (not above_ma60 and oi_z <= oi_z_bear and spot_z < -0.5):
            regimes.append("SETTLEMENT_BEAR")
            hw_style_adj.append(-hw_penalty_strength * (1.1 if in_settle else 0.7))
        elif above_ma20 and above_ma60:
            # Structural bull trend: foreign TX short OI is mostly spot-long/ETF hedge arbitrage -> stay RISK_ON!
            regimes.append("RISK_ON")
            hw_style_adj.append(hw_penalty_strength * 0.4 if squeeze else 0.15)
        elif squeeze or (above_ma20 and spot_z > 0.2):
            regimes.append("RISK_ON")
            hw_style_adj.append(0.10)
        else:
            regimes.append("NEUTRAL")
            hw_style_adj.append(-hw_penalty_strength * 0.25 if (in_settle and oi_z < -0.8 and spot_z < -0.3) else 0.0)

        div_s = 0.0
        if squeeze:
            div_s += 1.0
        if press:
            div_s -= 1.0
        if bear_div:
            div_s -= 0.7
        divergence_score.append(div_s)

    df["regime"] = regimes
    df["hw_style_tilt"] = hw_style_adj
    df["divergence_score"] = divergence_score
    return df
