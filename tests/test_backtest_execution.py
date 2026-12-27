from __future__ import annotations

from datetime import date
import pandas as pd

from tw_chip_rotation.backtest.engine import BacktestConfig, run_backtest
from tw_chip_rotation.config import load_config


def test_gap_filter_skips_overheated_open_and_stop_loss_triggers() -> None:
    """Verify Gap Filter rejects >3% gap-up open and fixed stop-loss closes losing trades cleanly."""
    cfg = load_config()
    dates = [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7), date(2025, 1, 8)]

    # Stock A gaps +5% on Day 2 -> must be skipped by 3% Gap Filter
    # Stock B opens flat (+0.5%) on Day 2 -> entered at 100.5, then drops to 92 (-8.5%) on Day 3 -> stop-loss exits Day 4 open
    stock_rows = [
        # Day 1 (Signal day)
        {"trade_date": dates[0], "stock_id": "AAA", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "prev_close": 100.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 2.0, "atr": 2.0, "etf_event_state": "NONE"},
        {"trade_date": dates[0], "stock_id": "BBB", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "prev_close": 100.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 1.5, "atr": 2.0, "etf_event_state": "NONE"},
        # Day 2 (Entry execution day)
        {"trade_date": dates[1], "stock_id": "AAA", "open": 105.0, "high": 106.0, "low": 101.0, "close": 101.0, "prev_close": 100.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 0.5, "atr": 2.0, "etf_event_state": "NONE"},
        {"trade_date": dates[1], "stock_id": "BBB", "open": 100.5, "high": 101.0, "low": 99.5, "close": 100.0, "prev_close": 100.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 1.5, "atr": 2.0, "etf_event_state": "NONE"},
        # Day 3 (BBB drops -8% -> triggers -6% fixed stop-loss for Day 4 open exit)
        {"trade_date": dates[2], "stock_id": "AAA", "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.0, "prev_close": 101.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 0.2, "atr": 2.0, "etf_event_state": "NONE"},
        {"trade_date": dates[2], "stock_id": "BBB", "open": 99.0, "high": 99.5, "low": 91.5, "close": 92.0, "prev_close": 100.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 1.0, "atr": 2.0, "etf_event_state": "NONE"},
        # Day 4 (Exit execution day)
        {"trade_date": dates[3], "stock_id": "AAA", "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.0, "prev_close": 101.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 0.2, "atr": 2.0, "etf_event_state": "NONE"},
        {"trade_date": dates[3], "stock_id": "BBB", "open": 92.0, "high": 93.0, "low": 91.0, "close": 92.5, "prev_close": 92.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": -1.0, "atr": 2.0, "etf_event_state": "NONE"},
        # Day 5
        {"trade_date": dates[4], "stock_id": "AAA", "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.0, "prev_close": 101.0, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": 0.2, "atr": 2.0, "etf_event_state": "NONE"},
        {"trade_date": dates[4], "stock_id": "BBB", "open": 92.5, "high": 93.0, "low": 91.0, "close": 92.0, "prev_close": 92.5, "is_limit_up": False, "is_limit_down": False, "is_liquid": True, "stock_chip_score": -1.0, "atr": 2.0, "etf_event_state": "NONE"},
    ]
    sp = pd.DataFrame(stock_rows)

    scored = pd.DataFrame(
        [
            {"trade_date": d, "theme_id": "t1", "theme_name": "T1", "track": "curated", "final_score": 85.0, "theme_rank": 1, "theme_rank_pct": 0.1}
            for d in dates
        ]
    )
    curated = pd.DataFrame(
        [
            {"theme_id": "t1", "theme_name": "T1", "stock_id": "AAA", "effective_date": date(2021, 1, 1), "heavyweight_bias": 0.2, "track": "curated"},
            {"theme_id": "t1", "theme_name": "T1", "stock_id": "BBB", "effective_date": date(2021, 1, 1), "heavyweight_bias": 0.2, "track": "curated"},
        ]
    )
    regime = pd.DataFrame([{"trade_date": d, "regime": "RISK_ON", "taiex_close": 20000.0} for d in dates])

    bcfg = BacktestConfig(
        enable_gap_filter=True,
        max_gap_up_pct=0.03,
        enable_long_short=False,
        enable_regime_switch=False,
        entry_top_themes=1,
        stocks_per_theme=2,
        stock_stop_loss_pct=-0.06,
    )
    res = run_backtest(cfg, scored, sp, curated, regime, bt_cfg=bcfg)

    assert res.skipped_gap_entries >= 1, "AAA +5% gap-up entry should have been skipped!"
    assert not res.trades.empty, "BBB should have entered and exited via stop-loss"
    bbb_trade = res.trades[res.trades["stock_id"] == "BBB"].iloc[0]
    assert bbb_trade["exit_reason"] == "FIXED_STOP_LOSS"
    assert bbb_trade["net_ret"] < bbb_trade["gross_ret"], "Transaction costs must reduce net return below gross return"
