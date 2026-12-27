from __future__ import annotations

from datetime import date
import pandas as pd

from tw_chip_rotation.config import load_config
from tw_chip_rotation.features.etf_flows import compute_etf_features


def test_active_vs_passive_trust_decomposition_and_rebalance_guard() -> None:
    """Verify Active_IT = Total_IT - Passive_IT and Effective-Day Reversal Guard state transitions."""
    cfg = load_config()
    dates = [d.date() for d in pd.bdate_range("2024-05-27", "2024-06-14")]

    # Stock 2303 has approx weight 0.088 in 00919; if 00919 has 1,000,000,000 TWD net inflow -> passive = 88M TWD
    inst_df = pd.DataFrame(
        [
            {"trade_date": d, "stock_id": "2303", "trust_net_twd": 100_000_000.0}
            for d in dates
        ]
    )
    etf_flow_df = pd.DataFrame(
        [
            {
                "trade_date": d,
                "etf_id": "00919",
                "nav": 25.0,
                "market_price": 25.1,
                "premium_discount_pct": 0.004,
                "shares_outstanding": 1e9,
                "shares_delta": 4e7,
                "net_inflow_twd": 1_000_000_000.0,
            }
            for d in dates
        ]
    )
    rebal_df = pd.DataFrame(
        [
            {
                "etf_id": "00919",
                "announce_date": date(2024, 5, 31),
                "effective_date": date(2024, 6, 3),
                "stock_id": "2303",
                "action": "ADD",
                "transition_days": 5,
            }
        ]
    )

    stock_etf, _ = compute_etf_features(cfg, inst_df, etf_flow_df, rebal_df, dates)
    s_map = stock_etf.set_index("trade_date")

    # Active vs Passive math check
    row_pre = s_map.loc[date(2024, 5, 31)]
    assert abs(row_pre["passive_trust_twd"] - 88_000_000.0) < 1e-3
    assert abs(row_pre["active_trust_twd"] - 12_000_000.0) < 1e-3
    assert row_pre["etf_event_state"] == "PRE_EFFECTIVE_ADD"
    assert row_pre["etf_event_score"] > 0

    # Effective date (2024-06-03) must trigger reversal guard!
    row_eff = s_map.loc[date(2024, 6, 3)]
    assert row_eff["etf_event_state"] == "EFFECTIVE_ADD_GUARD"
    assert row_eff["etf_event_score"] < 0
