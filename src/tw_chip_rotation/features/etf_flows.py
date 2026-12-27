from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd

from ..config import AppConfig


def compute_etf_features(
    cfg: AppConfig,
    inst_df: pd.DataFrame,
    etf_flow_df: pd.DataFrame,
    rebalance_df: pd.DataFrame,
    trading_dates: list[date],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute stock-level Active vs. Passive Investment Trust decomposition, Rebalance Event State Machine,
    Quarter-end Window Dressing flags, and Theme-level Thematic ETF Barometer.

    Returns:
        stock_etf_df: (trade_date, stock_id, passive_trust_twd, active_trust_twd, etf_event_state, etf_event_score, is_q_window_dress)
        theme_etf_df: (trade_date, theme_id, thematic_etf_flow_z, thematic_etf_prem_z)
    """
    td_sorted = sorted(set(trading_dates))
    td_idx = {d: i for i, d in enumerate(td_sorted)}

    # 1. Quarter-end / Year-end window dressing & quarter-start unwind flags
    q_flags = {}
    months = sorted({(d.year, d.month) for d in td_sorted})
    for y, m in months:
        mdays = [d for d in td_sorted if d.year == y and d.month == m]
        if m in (3, 6, 9, 12):
            for d in mdays[-10:]:
                q_flags[d] = 1.0   # 投信季底作帳期
        elif m in (1, 4, 7, 10):
            for d in mdays[:5]:
                q_flags[d] = -0.6  # 季初結帳期

    # 2. Passive trust flow estimation from major passive ETFs:
    #    (a) Daily creation/redemption flow: net_inflow_twd * approx_weight
    #    (b) Rebalance transition-window weight-change flow: AUM * delta_w / transition_days
    major_weights: dict[str, dict[str, float]] = {}
    for e in cfg.etf_universe.get("major_passive_etfs", []):
        major_weights[str(e["etf_id"])] = {str(k): float(v) for k, v in e.get("approx_weights", {}).items()}

    passive_records: dict[tuple[date, str], float] = {}
    etf_aum_map: dict[str, float] = {}
    if not etf_flow_df.empty:
        ef = etf_flow_df.copy()
        ef["trade_date"] = pd.to_datetime(ef["trade_date"]).dt.date
        for _, r in ef.iterrows():
            eid = str(r["etf_id"])
            if eid not in major_weights:
                continue
            inflow = float(r.get("net_inflow_twd", 0.0))
            sh_out = float(r.get("shares_outstanding", 0.0))
            nav_v = float(r.get("nav", 0.0))
            if sh_out > 0 and nav_v > 0:
                etf_aum_map[eid] = sh_out * nav_v
            d = r["trade_date"]
            for sid, w in major_weights[eid].items():
                key = (d, sid)
                passive_records[key] = passive_records.get(key, 0.0) + inflow * w

    # 3. Rebalance Event State Machine per (trade_date, stock_id) + Rebalance passive flow estimate
    event_state_map: dict[tuple[date, str], tuple[str, float]] = {}
    if rebalance_df is not None and not rebalance_df.empty:
        reb = rebalance_df.copy()
        reb["announce_date"] = pd.to_datetime(reb["announce_date"]).dt.date
        reb["effective_date"] = pd.to_datetime(reb["effective_date"]).dt.date
        for _, r in reb.iterrows():
            eid = str(r["etf_id"])
            sid = str(r["stock_id"])
            ann = r["announce_date"]
            eff = r["effective_date"]
            action = str(r["action"]).upper()
            tdays = max(int(r.get("transition_days", 5)), 1)
            est_aum = etf_aum_map.get(eid, 2.5e11)  # ~250B TWD fallback AUM for major TW high-div ETFs
            est_w = major_weights.get(eid, {}).get(sid, 0.025)
            daily_rebal_twd = (est_aum * est_w / tdays) * (1.0 if action == "ADD" else -1.0)

            # Map effective date to trading day index
            eff_td = next((d for d in td_sorted if d >= eff), None)
            if eff_td is None:
                continue
            eff_i = td_idx[eff_td]
            for i, d in enumerate(td_sorted):
                if d < ann:
                    continue
                diff_td = i - eff_i
                # Transition window passive rebalancing flow: [effective_date .. effective_date + transition_days - 1]
                if 0 <= diff_td < tdays:
                    passive_records[(d, sid)] = passive_records.get((d, sid), 0.0) + daily_rebal_twd
                if action == "ADD":
                    if d < eff_td:
                        event_state_map[(d, sid)] = ("PRE_EFFECTIVE_ADD", 1.2)
                    elif 0 <= diff_td <= 2:
                        # Effective day reversal / profit-taking guard!
                        event_state_map[(d, sid)] = ("EFFECTIVE_ADD_GUARD", -1.1)
                    elif 3 <= diff_td <= 5:
                        event_state_map[(d, sid)] = ("POST_EFFECTIVE_ADD", -0.3)
                elif action == "DEL":
                    if d <= eff_td:
                        event_state_map[(d, sid)] = ("PRE_EFFECTIVE_DEL", -1.2)
                    elif 1 <= diff_td <= 5:
                        event_state_map[(d, sid)] = ("POST_EFFECTIVE_DEL_REBOUND", 0.4)

    # Build stock-level ETF decomposition dataframe
    stock_df = inst_df[["trade_date", "stock_id", "trust_net_twd"]].copy()
    stock_df["trade_date"] = pd.to_datetime(stock_df["trade_date"]).dt.date
    stock_df["passive_trust_twd"] = [
        passive_records.get((d, str(s)), 0.0) for d, s in zip(stock_df["trade_date"], stock_df["stock_id"])
    ]
    stock_df["active_trust_twd"] = stock_df["trust_net_twd"] - stock_df["passive_trust_twd"]

    states, scores = [], []
    for d, s in zip(stock_df["trade_date"], stock_df["stock_id"]):
        st, sc = event_state_map.get((d, str(s)), ("NONE", 0.0))
        states.append(st)
        scores.append(sc)
    stock_df["etf_event_state"] = states
    stock_df["etf_event_score"] = scores
    stock_df["quarter_dress_signal"] = [q_flags.get(d, 0.0) for d in stock_df["trade_date"]]

    # 4. Thematic ETF Barometer mapped onto themes
    theme_rows = []
    thematic_map: dict[str, list[str]] = {}
    for e in cfg.etf_universe.get("thematic_etfs", []):
        thematic_map[str(e["etf_id"])] = [str(t) for t in e.get("mapped_themes", [])]

    if not etf_flow_df.empty and thematic_map:
        ef = etf_flow_df[etf_flow_df["etf_id"].isin(thematic_map.keys())].copy()
        if not ef.empty:
            ef["trade_date"] = pd.to_datetime(ef["trade_date"]).dt.date
            ef = ef.sort_values(["etf_id", "trade_date"])
            # 5-day rolling net inflow & premium z-score per ETF
            def _z(s: pd.Series) -> pd.Series:
                mu = s.rolling(60, min_periods=10).mean()
                sd = s.rolling(60, min_periods=10).std().replace(0, np.nan)
                return ((s - mu) / sd).fillna(0.0).clip(-3.0, 3.0)

            ef["inflow_5d"] = ef.groupby("etf_id")["net_inflow_twd"].transform(lambda x: x.rolling(5, min_periods=1).sum())
            ef["flow_z"] = ef.groupby("etf_id")["inflow_5d"].transform(_z)
            ef["prem_z"] = ef.groupby("etf_id")["premium_discount_pct"].transform(_z)

            expanded = []
            for _, r in ef.iterrows():
                for tid in thematic_map.get(str(r["etf_id"]), []):
                    expanded.append(
                        {
                            "trade_date": r["trade_date"],
                            "theme_id": tid,
                            "thematic_etf_flow_z": float(r["flow_z"]),
                            "thematic_etf_prem_z": float(r["prem_z"]),
                        }
                    )
            if expanded:
                theme_etf_df = (
                    pd.DataFrame(expanded)
                    .groupby(["trade_date", "theme_id"], as_index=False)
                    .mean()
                )
            else:
                theme_etf_df = pd.DataFrame(columns=["trade_date", "theme_id", "thematic_etf_flow_z", "thematic_etf_prem_z"])
        else:
            theme_etf_df = pd.DataFrame(columns=["trade_date", "theme_id", "thematic_etf_flow_z", "thematic_etf_prem_z"])
    else:
        theme_etf_df = pd.DataFrame(columns=["trade_date", "theme_id", "thematic_etf_flow_z", "thematic_etf_prem_z"])

    return stock_df, theme_etf_df
