from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def compute_portfolio_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    equity_col: str = "net_equity",
) -> dict[str, float]:
    """Compute standard Taiwan quantitative strategy metrics (CAGR, Sharpe, MDD, Win Rate, Alpha)."""
    if equity_df.empty or len(equity_df) < 2:
        return {}

    eq = equity_df[equity_col].astype(float).to_numpy()
    rets = pd.Series(eq).pct_change().dropna()
    n_days = len(rets)
    years = max(n_days / 252.0, 1e-6)
    total_ret = (eq[-1] / eq[0]) - 1.0
    cagr = (eq[-1] / eq[0]) ** (1.0 / years) - 1.0 if eq[-1] > 0 else -1.0
    ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = float((rets.mean() / rets.std(ddof=1)) * np.sqrt(252.0)) if rets.std(ddof=1) > 0 else 0.0
    downside = rets[rets < 0]
    down_vol = float(downside.std(ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else 0.0
    sortino = float((rets.mean() * 252.0) / down_vol) if down_vol > 0 else 0.0

    cum_max = np.maximum.accumulate(eq)
    dd = (eq / cum_max) - 1.0
    mdd = float(dd.min())

    # Benchmark TAIEX comparison
    bench_cagr = 0.0
    if "taiex_equity" in equity_df.columns:
        beq = equity_df["taiex_equity"].astype(float).to_numpy()
        if beq[0] > 0 and beq[-1] > 0:
            bench_cagr = (beq[-1] / beq[0]) ** (1.0 / years) - 1.0
    alpha_cagr = cagr - bench_cagr

    # Trade-level win rate & payoff ratio
    win_rate = 0.0
    payoff_ratio = 0.0
    profit_factor = 0.0
    avg_hold_days = 0.0
    n_trades = 0
    if trades_df is not None and not trades_df.empty:
        n_trades = len(trades_df)
        pnl_r = trades_df["net_ret"].astype(float)
        wins = pnl_r[pnl_r > 0]
        losses = pnl_r[pnl_r <= 0]
        win_rate = float(len(wins) / n_trades) if n_trades > 0 else 0.0
        avg_win = float(wins.mean()) if not wins.empty else 0.0
        avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
        payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0.0
        gross_profit = float(trades_df.loc[trades_df["net_pnl_twd"] > 0, "net_pnl_twd"].sum())
        gross_loss = abs(float(trades_df.loc[trades_df["net_pnl_twd"] < 0, "net_pnl_twd"].sum()))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0.0
        avg_hold_days = float(trades_df["hold_days"].mean()) if "hold_days" in trades_df.columns else 0.0

    ann_turnover = float(equity_df["daily_turnover"].mean() * 252.0) if "daily_turnover" in equity_df.columns else 0.0

    return {
        "total_return": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "benchmark_cagr": round(bench_cagr, 4),
        "alpha_cagr": round(alpha_cagr, 4),
        "ann_volatility": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(mdd, 4),
        "win_rate": round(win_rate, 4),
        "payoff_ratio": round(payoff_ratio, 3),
        "profit_factor": round(profit_factor, 3),
        "n_trades": int(n_trades),
        "avg_hold_days": round(avg_hold_days, 2),
        "ann_turnover": round(ann_turnover, 2),
    }


def compute_yearly_breakdown(equity_df: pd.DataFrame) -> pd.DataFrame:
    """Yearly net return, benchmark return, alpha, Sharpe, and MDD (highlights 2022 bear vs bull years)."""
    if equity_df.empty:
        return pd.DataFrame()
    df = equity_df.copy()
    df["year"] = pd.to_datetime(df["trade_date"]).dt.year
    rows = []
    for yr, grp in df.groupby("year"):
        if len(grp) < 5:
            continue
        eq = grp["net_equity"].astype(float).to_numpy()
        beq = grp["taiex_equity"].astype(float).to_numpy()
        rets = pd.Series(eq).pct_change().dropna()
        yr_ret = (eq[-1] / eq[0]) - 1.0
        bm_ret = (beq[-1] / beq[0]) - 1.0 if beq[0] > 0 else 0.0
        sharpe = float((rets.mean() / rets.std(ddof=1)) * np.sqrt(252.0)) if rets.std(ddof=1) > 0 else 0.0
        mdd = float(((eq / np.maximum.accumulate(eq)) - 1.0).min())
        rows.append(
            {
                "year": int(yr),
                "strategy_return": round(yr_ret, 4),
                "taiex_return": round(bm_ret, 4),
                "excess_return": round(yr_ret - bm_ret, 4),
                "sharpe": round(sharpe, 3),
                "max_drawdown": round(mdd, 4),
            }
        )
    return pd.DataFrame(rows)


def compute_factor_ic_decay(
    scored_themes: pd.DataFrame,
    stock_panel: pd.DataFrame,
    curated_constituents: pd.DataFrame,
    score_col: str = "final_score",
    horizons: tuple[int, ...] = (1, 3, 5, 10),
) -> pd.DataFrame:
    """Diagnostic T+1 / T+3 / T+5 / T+10 Rank IC, ICIR, and Top-vs-Bottom theme spread."""
    cur = scored_themes[scored_themes["track"] == "curated"].copy()
    if cur.empty or stock_panel.empty:
        return pd.DataFrame()

    sp = stock_panel[["trade_date", "stock_id", "open", "close"]].copy()
    sp["trade_date"] = pd.to_datetime(sp["trade_date"]).dt.date
    sp = sp.sort_values(["stock_id", "trade_date"])
    g = sp.groupby("stock_id")
    sp["next_open"] = g["open"].shift(-1)

    m = curated_constituents[["theme_id", "stock_id", "effective_date"]].copy()
    m["effective_date"] = pd.to_datetime(m["effective_date"]).dt.date

    rows = []
    for h in horizons:
        sp[f"fwd_{h}"] = (g["close"].shift(-h) / sp["next_open"].replace(0, np.nan)) - 1.0
        joined = sp[["trade_date", "stock_id", f"fwd_{h}"]].merge(m, on="stock_id", how="inner")
        joined = joined[joined["trade_date"] >= joined["effective_date"]]
        th_fwd = joined.groupby(["trade_date", "theme_id"], as_index=False)[f"fwd_{h}"].mean()

        merged = cur[["trade_date", "theme_id", score_col]].merge(th_fwd, on=["trade_date", "theme_id"], how="inner").dropna()
        ics, spreads, top_wins = [], [], []
        for _, grp in merged.groupby("trade_date"):
            if len(grp) < 4:
                continue
            ic = grp[score_col].corr(grp[f"fwd_{h}"], method="spearman")
            if not np.isnan(ic):
                ics.append(ic)
            gs = grp.sort_values(score_col, ascending=False)
            top_r = gs.head(3)[f"fwd_{h}"].mean()
            bot_r = gs.tail(3)[f"fwd_{h}"].mean()
            spreads.append(top_r - bot_r)
            top_wins.append(1.0 if top_r > grp[f"fwd_{h}"].mean() else 0.0)
        ic_mean = float(np.mean(ics)) if ics else 0.0
        ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        icir = (ic_mean / ic_std) if ic_std > 0 else 0.0
        rows.append(
            {
                "horizon_days": h,
                "rank_ic": round(ic_mean, 4),
                "icir": round(icir, 3),
                "top3_vs_bot3_spread": round(float(np.mean(spreads)) if spreads else 0.0, 4),
                "top3_beat_mkt_winrate": round(float(np.mean(top_wins)) if top_wins else 0.0, 4),
            }
        )
    return pd.DataFrame(rows)


def compute_settlement_window_tests(
    scored_themes: pd.DataFrame,
    stock_panel: pd.DataFrame,
    curated_constituents: pd.DataFrame,
    regime_df: pd.DataFrame,
) -> pd.DataFrame:
    """Statistical hypothesis testing (Welch t-test) on Weekly, Monthly TX, and FTSE settlement windows.

    Tests whether non-heavyweight themes outperform heavyweight themes when foreign futures OI is deeply short
    inside each settlement window.
    """
    if scored_themes.empty or stock_panel.empty or regime_df.empty:
        return pd.DataFrame()

    sp = stock_panel[["trade_date", "stock_id", "open", "close"]].copy()
    sp["trade_date"] = pd.to_datetime(sp["trade_date"]).dt.date
    sp = sp.sort_values(["stock_id", "trade_date"])
    g = sp.groupby("stock_id")
    sp["next_ret"] = (g["close"].shift(-1) / g["open"].shift(-1).replace(0, np.nan)) - 1.0

    m = curated_constituents[["theme_id", "stock_id", "effective_date", "heavyweight_bias"]].copy()
    m["effective_date"] = pd.to_datetime(m["effective_date"]).dt.date
    j = sp.merge(m, on="stock_id", how="inner")
    j = j[j["trade_date"] >= j["effective_date"]]
    daily_hw = j.groupby(["trade_date", "theme_id", "heavyweight_bias"], as_index=False)["next_ret"].mean()

    # Daily Small/OTC minus Heavyweight spread
    hw_hi = daily_hw[daily_hw["heavyweight_bias"] >= 0.55].groupby("trade_date")["next_ret"].mean()
    hw_lo = daily_hw[daily_hw["heavyweight_bias"] <= 0.25].groupby("trade_date")["next_ret"].mean()
    spread = (hw_lo - hw_hi).dropna().rename("otc_minus_hw_next_ret").reset_index()

    reg = regime_df.copy()
    reg["trade_date"] = pd.to_datetime(reg["trade_date"]).dt.date
    df = spread.merge(reg, on="trade_date", how="inner")

    rows = []
    for label, col in [
        ("每週三週選結算 (T-2~T0)", "is_weekly_window"),
        ("每月第三週三台指期月結算 (T-5~T0)", "is_monthly_window"),
        ("月底富台指結算 (T-3~T0)", "is_ftse_window"),
    ]:
        # Condition on foreign futures OI net short (foreign_oi_z < -0.8)
        in_win = df.loc[df[col] & (df["foreign_oi_z"] < -0.8), "otc_minus_hw_next_ret"]
        out_win = df.loc[~df[col], "otc_minus_hw_next_ret"]
        if len(in_win) >= 10 and len(out_win) >= 10:
            t_stat, p_val = stats.ttest_ind(in_win, out_win, equal_var=False)
            rows.append(
                {
                    "settlement_window": label,
                    "n_days_in_window_bear_oi": int(len(in_win)),
                    "mean_otc_minus_hw_bps": round(float(in_win.mean() * 10000), 2),
                    "baseline_non_window_bps": round(float(out_win.mean() * 10000), 2),
                    "t_statistic": round(float(t_stat), 3),
                    "p_value": round(float(p_val), 4),
                    "significant_5pct": bool(p_val < 0.05),
                }
            )
    return pd.DataFrame(rows)
