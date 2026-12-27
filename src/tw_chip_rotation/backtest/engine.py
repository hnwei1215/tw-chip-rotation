from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import numpy as np
import pandas as pd

from ..config import AppConfig
from ..models.baseline import score_baseline_themes
from .metrics import compute_portfolio_metrics, compute_yearly_breakdown


@dataclass
class BacktestConfig:
    score_col: str = "final_score"
    track: str = "curated"
    enable_gap_filter: bool = True
    max_gap_up_pct: float = 0.03
    max_gap_down_short_pct: float = -0.03
    enable_long_short: bool = True
    enable_regime_switch: bool = True
    enable_dual_exit: bool = True
    entry_top_themes: int = 3
    stocks_per_theme: int = 2
    short_bottom_themes: int = 2
    short_stocks_per_theme: int = 2
    exit_theme_rank_pct: float = 0.50
    min_hold_days: int = 2
    stock_stop_loss_pct: float = -0.06
    atr_trailing_mult: float = 2.0
    max_stock_weight: float = 0.15
    initial_capital: float = 10_000_000.0
    broker_fee_rate: float = 0.001425
    fee_discount: float = 0.60
    stock_tax_rate: float = 0.003
    slippage_bps: float = 15.0

    @classmethod
    def from_app_config(cls, cfg: AppConfig) -> "BacktestConfig":
        ex = cfg.settings["execution"]
        st = cfg.settings["strategy"]
        return cls(
            max_gap_up_pct=float(st.get("max_gap_up_pct", 0.03)),
            max_gap_down_short_pct=float(st.get("max_gap_down_short_pct", -0.03)),
            entry_top_themes=int(st.get("entry_top_themes", 3)),
            stocks_per_theme=int(st.get("stocks_per_theme", 2)),
            short_bottom_themes=int(st.get("short_bottom_themes", 2)),
            short_stocks_per_theme=int(st.get("short_stocks_per_theme", 2)),
            exit_theme_rank_pct=float(st.get("exit_theme_rank_pct", 0.50)),
            min_hold_days=int(st.get("min_hold_days", 2)),
            stock_stop_loss_pct=float(st.get("stock_stop_loss_pct", -0.06)),
            atr_trailing_mult=float(st.get("atr_trailing_mult", 2.0)),
            max_stock_weight=float(st.get("max_stock_weight", 0.15)),
            initial_capital=float(ex.get("initial_capital_twd", 10_000_000.0)),
            broker_fee_rate=float(ex.get("broker_fee_rate", 0.001425)),
            fee_discount=float(ex.get("fee_discount", 0.60)),
            stock_tax_rate=float(ex.get("stock_tax_rate", 0.003)),
            slippage_bps=float(ex.get("slippage_bps", 15.0)),
        )


@dataclass
class _Position:
    stock_id: str
    theme_id: str
    side: int  # +1 long, -1 short
    shares: float
    entry_date: date
    entry_price: float
    peak_price: float
    trough_price: float
    hold_days: int = 0
    pending_exit_reason: str | None = None


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics_net: dict[str, float]
    metrics_gross: dict[str, float]
    theme_ew_metrics: dict[str, float]
    yearly_breakdown: pd.DataFrame
    skipped_gap_entries: int = 0
    deferred_limit_exits: int = 0
    open_positions: list[dict] = field(default_factory=list)


def run_backtest(
    cfg: AppConfig,
    scored_themes: pd.DataFrame,
    stock_panel: pd.DataFrame,
    curated_constituents: pd.DataFrame,
    regime_df: pd.DataFrame,
    bt_cfg: BacktestConfig | None = None,
) -> BacktestResult:
    """Run causal next-day open dynamic backtest with Gap Filter, Dual Exit, and Long/Short Balance."""
    bcfg = bt_cfg or BacktestConfig.from_app_config(cfg)
    reg_alloc = cfg.settings["strategy"].get(
        "regime_allocations",
        {
            "RISK_ON": {"long_exposure": 1.0, "hedge_exposure": 0.0},
            "NEUTRAL": {"long_exposure": 0.75, "hedge_exposure": 0.15},
            "SETTLEMENT_BEAR": {"long_exposure": 0.45, "hedge_exposure": 0.40},
        },
    )

    th = scored_themes[scored_themes["track"] == bcfg.track].copy()
    th["trade_date"] = pd.to_datetime(th["trade_date"]).dt.date
    sp = stock_panel.copy()
    sp["trade_date"] = pd.to_datetime(sp["trade_date"]).dt.date
    reg = regime_df.copy()
    reg["trade_date"] = pd.to_datetime(reg["trade_date"]).dt.date
    reg_map = reg.set_index("trade_date").to_dict("index")

    # Build theme -> stocks map with effective dates
    m = curated_constituents.copy()
    m["effective_date"] = pd.to_datetime(m["effective_date"]).dt.date
    theme_stock_list: dict[str, list[tuple[str, date]]] = {}
    for _, r in m.iterrows():
        theme_stock_list.setdefault(str(r["theme_id"]), []).append((str(r["stock_id"]), r["effective_date"]))

    # Fast daily lookup dicts
    sp_by_date: dict[date, dict[str, dict]] = {}
    for d, grp in sp.groupby("trade_date"):
        sp_by_date[d] = grp.set_index("stock_id").to_dict("index")

    th_by_date: dict[date, pd.DataFrame] = {
        d: grp.sort_values(bcfg.score_col, ascending=False) for d, grp in th.groupby("trade_date")
    }
    dates = sorted(set(sp_by_date.keys()) & set(th_by_date.keys()))

    # Transaction cost rates
    slip = bcfg.slippage_bps / 10000.0
    buy_cost_rate = bcfg.broker_fee_rate * bcfg.fee_discount + slip
    sell_cost_rate = bcfg.broker_fee_rate * bcfg.fee_discount + bcfg.stock_tax_rate + slip

    net_equity = bcfg.initial_capital
    gross_equity = bcfg.initial_capital
    theme_ew_equity = bcfg.initial_capital
    positions: dict[str, _Position] = {}

    pending_entries: list[tuple[str, str, int, float]] = []  # (stock_id, theme_id, side, target_notional)
    pending_hedge_tx_weight = 0.0
    active_hedge_tx_weight = 0.0
    prev_top_theme_stocks: list[str] = []

    skipped_gap = 0
    deferred_limit = 0
    trades_log: list[dict] = []
    curve_rows: list[dict] = []

    taiex_base = None
    prev_taiex = None

    for idx, d in enumerate(dates):
        day_px = sp_by_date[d]
        day_th = th_by_date[d]
        reg_row = reg_map.get(d, {})
        taiex_c = float(reg_row.get("taiex_close", 0.0))
        if taiex_base is None and taiex_c > 0:
            taiex_base = taiex_c

        # ---- 1. MORNING OPEN EXECUTION (acting strictly on yesterday's close signals) ----
        day_traded_notional = 0.0
        day_cost_twd = 0.0

        # 1a. Execute pending exits at today's open
        for sid in list(positions.keys()):
            pos = positions[sid]
            if pos.pending_exit_reason is None:
                continue
            bar = day_px.get(sid)
            if bar is None:
                continue
            # Respect Taiwan limit-down (long) / limit-up (short) execution lockups
            if pos.side == 1 and bool(bar.get("is_limit_down", False)):
                deferred_limit += 1
                continue
            if pos.side == -1 and bool(bar.get("is_limit_up", False)):
                deferred_limit += 1
                continue

            exit_px = float(bar["open"])
            notional_exit = abs(pos.shares) * exit_px
            notional_entry = abs(pos.shares) * pos.entry_price
            gross_pnl = pos.side * (exit_px - pos.entry_price) * abs(pos.shares)
            # Entry cost was already charged on entry; charge exit cost now
            exit_cost = notional_exit * (sell_cost_rate if pos.side == 1 else buy_cost_rate)
            entry_cost_est = notional_entry * (buy_cost_rate if pos.side == 1 else sell_cost_rate)
            net_pnl = gross_pnl - exit_cost - entry_cost_est

            # Mark open-to-prev_close gap contribution into equity before closing
            prev_c = float(bar.get("prev_close", pos.entry_price))
            gap_pnl = pos.side * (exit_px - prev_c) * abs(pos.shares)
            gross_equity += gap_pnl
            net_equity += gap_pnl - exit_cost
            day_cost_twd += exit_cost
            day_traded_notional += notional_exit

            trades_log.append(
                {
                    "stock_id": sid,
                    "theme_id": pos.theme_id,
                    "side": "LONG" if pos.side == 1 else "SHORT",
                    "entry_date": pos.entry_date,
                    "exit_date": d,
                    "hold_days": pos.hold_days,
                    "entry_price": round(pos.entry_price, 2),
                    "exit_price": round(exit_px, 2),
                    "gross_ret": round(gross_pnl / max(notional_entry, 1.0), 5),
                    "net_ret": round(net_pnl / max(notional_entry, 1.0), 5),
                    "net_pnl_twd": round(net_pnl, 2),
                    "exit_reason": pos.pending_exit_reason,
                }
            )
            del positions[sid]

        # 1b. Execute pending entries at today's open (with Gap Filter!)
        for sid, tid, side, target_notional in pending_entries:
            if sid in positions:
                continue
            bar = day_px.get(sid)
            if bar is None:
                continue
            open_px = float(bar["open"])
            prev_c = float(bar.get("prev_close", open_px))
            if open_px <= 0 or prev_c <= 0:
                continue
            gap_pct = (open_px / prev_c) - 1.0

            if side == 1:
                if bool(bar.get("is_limit_up", False)):
                    skipped_gap += 1
                    continue
                if bcfg.enable_gap_filter and gap_pct > bcfg.max_gap_up_pct:
                    skipped_gap += 1
                    continue
            else:
                if bool(bar.get("is_limit_down", False)):
                    skipped_gap += 1
                    continue
                if bcfg.enable_gap_filter and gap_pct < bcfg.max_gap_down_short_pct:
                    skipped_gap += 1
                    continue

            shares = target_notional / open_px
            entry_cost = target_notional * (buy_cost_rate if side == 1 else sell_cost_rate)
            net_equity -= entry_cost
            day_cost_twd += entry_cost
            day_traded_notional += target_notional
            positions[sid] = _Position(
                stock_id=sid,
                theme_id=tid,
                side=side,
                shares=shares,
                entry_date=d,
                entry_price=open_px,
                peak_price=open_px,
                trough_price=open_px,
                hold_days=0,
            )
        pending_entries = []

        # Activate TX futures hedge weight decided yesterday
        hedge_chg = abs(pending_hedge_tx_weight - active_hedge_tx_weight)
        if hedge_chg > 0:
            # Very low futures transaction cost (~3 bps)
            net_equity -= net_equity * hedge_chg * 0.0003
        active_hedge_tx_weight = pending_hedge_tx_weight

        # ---- 2. MARK-TO-MARKET AT TODAY'S CLOSE ----
        for sid, pos in positions.items():
            bar = day_px.get(sid)
            if bar is None:
                continue
            c_px = float(bar["close"])
            if pos.entry_date == d:
                ref_px = pos.entry_price
            else:
                ref_px = float(bar.get("prev_close", c_px))
            pnl = pos.side * (c_px - ref_px) * abs(pos.shares)
            gross_equity += pnl
            net_equity += pnl
            pos.peak_price = max(pos.peak_price, float(bar["high"]))
            pos.trough_price = min(pos.trough_price, float(bar["low"]))
            pos.hold_days += 1

        # TX futures short hedge mark-to-market (pure market beta protection in SETTLEMENT_BEAR/NEUTRAL)
        if active_hedge_tx_weight > 0 and prev_taiex and prev_taiex > 0 and taiex_c > 0:
            taiex_ret = (taiex_c / prev_taiex) - 1.0
            hedge_pnl = -active_hedge_tx_weight * net_equity * taiex_ret
            gross_equity += hedge_pnl
            net_equity += hedge_pnl

        # Parallel Theme Equal-Weight Basket benchmark (yesterday's top themes, equal-weight open->close/close->close)
        if prev_top_theme_stocks:
            ew_rets = []
            for sid in prev_top_theme_stocks:
                bar = day_px.get(sid)
                if bar and float(bar.get("prev_close", 0)) > 0:
                    ew_rets.append((float(bar["close"]) / float(bar["prev_close"])) - 1.0)
            if ew_rets:
                theme_ew_equity *= (1.0 + float(np.mean(ew_rets)) - 0.0004)

        prev_taiex = taiex_c if taiex_c > 0 else prev_taiex

        # Compute exposure snapshots
        long_notional = sum(
            pos.shares * float(day_px.get(sid, {}).get("close", pos.entry_price))
            for sid, pos in positions.items()
            if pos.side == 1
        )
        short_notional = sum(
            pos.shares * float(day_px.get(sid, {}).get("close", pos.entry_price))
            for sid, pos in positions.items()
            if pos.side == -1
        )
        taiex_eq = bcfg.initial_capital * (taiex_c / taiex_base) if (taiex_base and taiex_c > 0) else bcfg.initial_capital
        regime_name = str(reg_row.get("regime", "NEUTRAL")) if bcfg.enable_regime_switch else "RISK_ON"

        curve_rows.append(
            {
                "trade_date": d,
                "net_equity": net_equity,
                "gross_equity": gross_equity,
                "theme_ew_equity": theme_ew_equity,
                "taiex_equity": taiex_eq,
                "long_exposure": long_notional / max(net_equity, 1.0),
                "short_stock_exposure": short_notional / max(net_equity, 1.0),
                "tx_hedge_exposure": active_hedge_tx_weight,
                "daily_turnover": day_traded_notional / max(net_equity, 1.0),
                "regime": regime_name,
                "n_positions": len(positions),
            }
        )

        # ---- 3. POST-MARKET SIGNAL EVALUATION (queues orders for TOMORROW's open) ----
        th_rank_pct_map = dict(zip(day_th["theme_id"], day_th["theme_rank_pct"]))

        # 3a. Evaluate Dynamic Dual Exit on open positions
        for sid, pos in positions.items():
            bar = day_px.get(sid)
            if bar is None:
                continue
            c_px = float(bar["close"])
            atr = float(bar.get("atr", c_px * 0.025))
            ret_since_entry = pos.side * ((c_px / pos.entry_price) - 1.0)
            t_rank_pct = th_rank_pct_map.get(pos.theme_id, 1.0)
            etf_state = str(bar.get("etf_event_state", "NONE"))

            reason = None
            if bcfg.enable_dual_exit:
                if ret_since_entry <= bcfg.stock_stop_loss_pct:
                    reason = "FIXED_STOP_LOSS"
                elif (
                    pos.side == 1
                    and (pos.hold_days >= 3 or pos.peak_price >= pos.entry_price * 1.04)
                    and c_px <= (pos.peak_price - bcfg.atr_trailing_mult * atr)
                ):
                    reason = "ATR_TRAILING_STOP"
                elif (
                    pos.side == -1
                    and (pos.hold_days >= 3 or pos.trough_price <= pos.entry_price * 0.96)
                    and c_px >= (pos.trough_price + bcfg.atr_trailing_mult * atr)
                ):
                    reason = "ATR_TRAILING_STOP"
                elif pos.side == 1 and etf_state == "EFFECTIVE_ADD_GUARD":
                    reason = "ETF_EFFECTIVE_REVERSAL_GUARD"
                elif pos.hold_days >= bcfg.min_hold_days:
                    if pos.side == 1 and t_rank_pct > bcfg.exit_theme_rank_pct:
                        reason = "CHIP_THEME_REVERSAL"
                    elif pos.side == -1 and t_rank_pct < (1.0 - bcfg.exit_theme_rank_pct):
                        reason = "CHIP_THEME_REVERSAL"
            else:
                # Fixed 5-day hold baseline comparison when dual exit is disabled
                if pos.hold_days >= 5:
                    reason = "FIXED_HORIZON_5D"

            if reason is not None:
                pos.pending_exit_reason = reason

        # 3b. Determine target exposures from Regime Switch
        alloc = reg_alloc.get(regime_name, {"long_exposure": 0.85, "hedge_exposure": 0.10})
        target_long_exp = float(alloc["long_exposure"]) if bcfg.enable_regime_switch else 1.0
        target_hedge_exp = float(alloc["hedge_exposure"]) if bcfg.enable_long_short else 0.0

        # Split hedge exposure: 55% TX futures beta hedge + 45% weakest-theme stock shorts
        pending_hedge_tx_weight = target_hedge_exp * 0.55 if bcfg.enable_long_short else 0.0
        target_short_stock_exp = target_hedge_exp * 0.45 if bcfg.enable_long_short else 0.0

        # 3c. Select top themes & top K stocks inside each theme for tomorrow's long core
        top_themes = day_th.head(bcfg.entry_top_themes)["theme_id"].tolist()
        ew_basket: set[str] = set()
        desired_longs: list[tuple[str, str]] = []

        for tid in top_themes:
            cands = []
            for sid, eff in theme_stock_list.get(str(tid), []):
                if d < eff:
                    continue
                bar = day_px.get(sid)
                if not bar or not bool(bar.get("is_liquid", False)):
                    continue
                ew_basket.add(sid)
                # Do not initiate new long right on ETF effective-date reversal guard
                if str(bar.get("etf_event_state", "NONE")) == "EFFECTIVE_ADD_GUARD":
                    continue
                cands.append((sid, float(bar.get("stock_chip_score", 0.0))))
            cands.sort(key=lambda x: -x[1])
            picked = 0
            for sid, _ in cands:
                if any(s == sid for s, _ in desired_longs):
                    continue
                desired_longs.append((sid, str(tid)))
                picked += 1
                if picked >= bcfg.stocks_per_theme:
                    break
        prev_top_theme_stocks = sorted(ew_basket)

        # Size remaining long capacity
        kept_long_notional = sum(
            pos.shares * float(day_px.get(sid, {}).get("close", pos.entry_price))
            for sid, pos in positions.items()
            if pos.side == 1 and pos.pending_exit_reason is None
        )
        avail_long_notional = max(target_long_exp * net_equity - kept_long_notional, 0.0)
        new_long_cands = [(s, t) for s, t in desired_longs if s not in positions]
        if new_long_cands and avail_long_notional > net_equity * 0.05:
            per_slot = min(avail_long_notional / len(new_long_cands), bcfg.max_stock_weight * net_equity)
            for sid, tid in new_long_cands:
                pending_entries.append((sid, tid, 1, per_slot))

        # 3d. Select weakest themes for short-stock balance layer
        if target_short_stock_exp > 0.04:
            bot_themes = day_th.tail(bcfg.short_bottom_themes)["theme_id"].tolist()
            desired_shorts: list[tuple[str, str]] = []
            for tid in bot_themes:
                cands = []
                for sid, eff in theme_stock_list.get(str(tid), []):
                    if d < eff:
                        continue
                    bar = day_px.get(sid)
                    if not bar or not bool(bar.get("is_liquid", False)):
                        continue
                    cands.append((sid, float(bar.get("stock_chip_score", 0.0))))
                cands.sort(key=lambda x: x[1])  # Lowest chip score first
                picked = 0
                for sid, _ in cands:
                    if sid in positions or any(s == sid for s, _ in desired_longs) or any(s == sid for s, _ in desired_shorts):
                        continue
                    desired_shorts.append((sid, str(tid)))
                    picked += 1
                    if picked >= bcfg.short_stocks_per_theme:
                        break
            kept_short_notional = sum(
                pos.shares * float(day_px.get(sid, {}).get("close", pos.entry_price))
                for sid, pos in positions.items()
                if pos.side == -1 and pos.pending_exit_reason is None
            )
            avail_short = max(target_short_stock_exp * net_equity - kept_short_notional, 0.0)
            if desired_shorts and avail_short > net_equity * 0.03:
                per_slot = min(avail_short / len(desired_shorts), bcfg.max_stock_weight * net_equity * 0.7)
                for sid, tid in desired_shorts:
                    pending_entries.append((sid, tid, -1, per_slot))

    equity_df = pd.DataFrame(curve_rows)
    trades_df = pd.DataFrame(trades_log)
    metrics_net = compute_portfolio_metrics(equity_df, trades_df, equity_col="net_equity")
    metrics_gross = compute_portfolio_metrics(equity_df, trades_df, equity_col="gross_equity")
    theme_ew_metrics = compute_portfolio_metrics(equity_df, pd.DataFrame(), equity_col="theme_ew_equity")
    yearly = compute_yearly_breakdown(equity_df)

    open_pos_list = [
        {
            "stock_id": pos.stock_id,
            "theme_id": pos.theme_id,
            "side": "LONG" if pos.side == 1 else "SHORT",
            "entry_date": pos.entry_date,
            "entry_price": round(pos.entry_price, 2),
            "hold_days": pos.hold_days,
            "pending_exit_reason": pos.pending_exit_reason or "HOLD",
        }
        for pos in positions.values()
    ]

    return BacktestResult(
        equity_curve=equity_df,
        trades=trades_df,
        metrics_net=metrics_net,
        metrics_gross=metrics_gross,
        theme_ew_metrics=theme_ew_metrics,
        yearly_breakdown=yearly,
        skipped_gap_entries=skipped_gap,
        deferred_limit_exits=deferred_limit,
        open_positions=open_pos_list,
    )


def run_ablation_study(
    cfg: AppConfig,
    raw_theme_features: pd.DataFrame,
    stock_panel: pd.DataFrame,
    curated_constituents: pd.DataFrame,
    regime_df: pd.DataFrame,
) -> pd.DataFrame:
    """Systematically turn modules on one-by-one to measure true marginal value of every design pillar."""
    weights = cfg.settings["factors"]["baseline_weights"]
    base_bt = BacktestConfig.from_app_config(cfg)

    variants = [
        ("1. 純現貨三大法人 (無濾網/純多頭)", False, False, False, False, False, False),
        ("2. + 融資/借券/當沖/集保風險濾網", True, False, False, False, False, False),
        ("3. + ETF 主被動拆解與換股防反轉", True, True, False, False, False, False),
        ("4. + 外資期現貨與結算日風格/避險", True, True, True, True, True, False),
        ("5. 完整版 (+ 隔日跳空濾網 Gap Filter)", True, True, True, True, True, True),
    ]

    rows = []
    for name, use_m, use_etf, use_set, en_ls, en_reg, en_gap in variants:
        scored = score_baseline_themes(
            raw_theme_features,
            weights=weights,
            use_margin_risk=use_m,
            use_etf_flow=use_etf,
            use_settlement_regime=use_set,
        )
        v_cfg = BacktestConfig(**{**base_bt.__dict__})
        v_cfg.enable_long_short = en_ls
        v_cfg.enable_regime_switch = en_reg
        v_cfg.enable_gap_filter = en_gap
        res = run_backtest(cfg, scored, stock_panel, curated_constituents, regime_df, bt_cfg=v_cfg)
        m = res.metrics_net
        rows.append(
            {
                "variant": name,
                "cagr": m.get("cagr", 0.0),
                "alpha_cagr": m.get("alpha_cagr", 0.0),
                "sharpe": m.get("sharpe", 0.0),
                "max_drawdown": m.get("max_drawdown", 0.0),
                "win_rate": m.get("win_rate", 0.0),
                "profit_factor": m.get("profit_factor", 0.0),
                "skipped_gaps": res.skipped_gap_entries,
            }
        )
    return pd.DataFrame(rows)
