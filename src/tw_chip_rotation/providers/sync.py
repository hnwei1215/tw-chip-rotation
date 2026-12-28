from __future__ import annotations

from datetime import date, datetime, timedelta
import pandas as pd

from ..config import AppConfig
from ..storage.warehouse import Warehouse
from .etf_site import ETFFlowProvider
from .finmind import FinMindProvider
from .synthetic import SyntheticTWMarketProvider
from .taifex import TAIFEXProvider
from .tdcc import TDCCProvider
from .tpex import TPEXProvider
from .twse import TWSEProvider


def clear_market_tables(wh: Warehouse) -> None:
    """Clear market data tables when switching between synthetic and live data modes."""
    for tbl in [
        "daily_prices",
        "daily_institutional",
        "daily_margin_short",
        "weekly_tdcc",
        "daily_futures_oi",
        "etf_daily_flow",
        "dynamic_clusters",
        "daily_theme_features",
    ]:
        wh.conn.execute(f"DELETE FROM {tbl}")


def load_static_configs_to_warehouse(cfg: AppConfig, wh: Warehouse, snapshot_date: date) -> dict[str, int]:
    """Load curated theme constituents, ETF rebalance events, and baseline ETF holdings into DuckDB."""
    theme_rows = []
    for t in cfg.themes_curated:
        eff = pd.to_datetime(t.get("effective_date", "2021-01-01")).date()
        for sid in t.get("stocks", []):
            theme_rows.append(
                {
                    "theme_id": str(t["theme_id"]),
                    "theme_name": str(t["name"]),
                    "stock_id": str(sid),
                    "effective_date": eff,
                    "heavyweight_bias": float(t.get("heavyweight_bias", 0.3)),
                    "track": "curated",
                }
            )
    n_themes = wh.upsert_df("theme_constituents", pd.DataFrame(theme_rows))

    etf_prov = ETFFlowProvider()
    reb_df = etf_prov.build_rebalance_events_df(cfg)
    n_reb = wh.upsert_df("etf_rebalance_events", reb_df)

    hold_df = etf_prov.build_config_holdings_df(cfg, snapshot_date)
    n_hold = wh.upsert_df("etf_holdings_snapshot", hold_df)

    return {"theme_constituents": n_themes, "etf_rebalance_events": n_reb, "etf_holdings_snapshot": n_hold}


def sync_warehouse(
    cfg: AppConfig,
    wh: Warehouse,
    mode: str = "synthetic",
    start_date: date | None = None,
    end_date: date | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Synchronize market data into DuckDB using the selected provider mode."""
    if mode == "live":
        e_date = end_date or date.today()
        if start_date is not None:
            s_date = start_date
        else:
            # Incremental lookback: if warehouse already has recent live/finmind data, only sync last 5 calendar days
            prev_mode_chk = wh.get_metadata("data_mode", "")
            last_row = wh.conn.execute("SELECT MAX(trade_date) FROM daily_prices").fetchone()
            last_d = last_row[0] if last_row else None
            if prev_mode_chk in ("official_live", "finmind_live") and last_d is not None and (e_date - last_d).days <= 7:
                s_date = e_date - timedelta(days=5)
            else:
                s_date = e_date - timedelta(days=20)
    else:
        s_date = start_date or pd.to_datetime(cfg.settings["data"]["start_date"]).date()
        e_date = end_date or pd.to_datetime(cfg.settings["data"]["end_date"]).date()
    stocks = cfg.all_tracked_stocks()
    etfs = cfg.all_tracked_etfs()

    prev_mode = wh.get_metadata("data_mode", "")
    if (prev_mode == "synthetic" and mode != "synthetic") or (prev_mode != "synthetic" and prev_mode != "" and mode == "synthetic"):
        clear_market_tables(wh)

    counts = load_static_configs_to_warehouse(cfg, wh, snapshot_date=e_date)

    if mode == "synthetic":
        prov = SyntheticTWMarketProvider(cfg, seed=seed)
        counts["daily_prices"] = wh.upsert_df("daily_prices", prov.fetch_prices(s_date, e_date, stocks))
        counts["daily_institutional"] = wh.upsert_df("daily_institutional", prov.fetch_institutional(s_date, e_date, stocks))
        counts["daily_margin_short"] = wh.upsert_df("daily_margin_short", prov.fetch_margin_short(s_date, e_date, stocks))
        counts["weekly_tdcc"] = wh.upsert_df("weekly_tdcc", prov.fetch_tdcc(s_date, e_date, stocks))
        counts["daily_futures_oi"] = wh.upsert_df("daily_futures_oi", prov.fetch_futures_oi(s_date, e_date))
        counts["etf_daily_flow"] = wh.upsert_df("etf_daily_flow", prov.fetch_etf_flows(s_date, e_date, etfs))
        wh.set_metadata("data_mode", "synthetic")
    elif mode == "finmind":
        prov = FinMindProvider()
        # Priority 1 (3 calls): TAIEX + TX/MTX Foreign Futures OI
        taiex_map = prov.fetch_taiex_index(s_date, e_date)
        fut_df = prov.fetch_futures_oi(s_date, e_date, taiex_map=taiex_map)
        counts["daily_futures_oi"] = wh.upsert_df("daily_futures_oi", fut_df)

        # Priority 2: Tracked stock prices + ETF proxy flows
        px = prov.fetch_prices(s_date, e_date, stocks)
        counts["daily_prices"] = wh.upsert_df("daily_prices", px)

        etf_df = prov.fetch_etf_flows(s_date, e_date, etfs)
        counts["etf_daily_flow"] = wh.upsert_df("etf_daily_flow", etf_df)

        # Priority 3: Institutional buy/sell (merge close price to compute exact TWD flow)
        inst = prov.fetch_institutional(s_date, e_date, stocks)
        if not px.empty and not inst.empty:
            px_key = px[["trade_date", "stock_id", "close"]]
            inst = inst.merge(px_key, on=["trade_date", "stock_id"], how="left")
            inst["close"] = inst["close"].fillna(0.0)
            inst["foreign_net_twd"] = inst["foreign_net_shares"] * inst["close"]
            inst["trust_net_twd"] = inst["trust_net_shares"] * inst["close"]
            inst["dealer_self_net_twd"] = inst["dealer_self_net_shares"] * inst["close"]
            inst["dealer_hedge_net_twd"] = inst["dealer_hedge_net_shares"] * inst["close"]
            inst["total_inst_net_twd"] = (
                inst["foreign_net_twd"] + inst["trust_net_twd"] + inst["dealer_self_net_twd"] + inst["dealer_hedge_net_twd"]
            )
            inst = inst.drop(columns=["close"])
        counts["daily_institutional"] = wh.upsert_df("daily_institutional", inst)

        # Priority 4: Margin/Short (skip day_trade extra call on free tier unless token is set)
        if not prov.rate_limited:
            mg = prov.fetch_margin_short(s_date, e_date, stocks, include_day_trade=bool(prov.token))
            counts["daily_margin_short"] = wh.upsert_df("daily_margin_short", mg)
        else:
            counts["daily_margin_short"] = 0

        # Priority 5: TDCC (paid FinMind token -> historical; free tier -> latest official TDCC)
        if prov.token and not prov.rate_limited:
            counts["weekly_tdcc"] = wh.upsert_df("weekly_tdcc", prov.fetch_tdcc(s_date, e_date, stocks))
        else:
            try:
                td_df = TDCCProvider().fetch_latest_tdcc()
                if not td_df.empty:
                    td_df = td_df[td_df["stock_id"].isin(set(stocks))]
                counts["weekly_tdcc"] = wh.upsert_df("weekly_tdcc", td_df)
            except Exception:
                counts["weekly_tdcc"] = 0

        counts["finmind_requests_used"] = prov.request_count
        counts["finmind_rate_limited"] = int(prov.rate_limited)
        wh.set_metadata("data_mode", "finmind_live")
    elif mode == "live":
        twse = TWSEProvider()
        tpex = TPEXProvider()
        taifex = TAIFEXProvider()
        tdcc = TDCCProvider()
        etf_prov = ETFFlowProvider()

        px_frames, inst_frames, margin_frames = [], [], []
        taiex_map: dict[date, float] = {}
        tracked_set = set(stocks) | set(etfs)
        latest_trading_day: date | None = None

        for d in twse.iter_dates(s_date, e_date):
            try:
                tw_px, taiex_c = twse.fetch_daily_prices_and_taiex(d)
            except Exception as e:
                print(f"[warn] TWSE prices failed for {d}: {e}")
                continue
            if tw_px.empty:
                continue  # Holiday or non-trading day
            latest_trading_day = d
            if taiex_c > 0:
                taiex_map[d] = taiex_c
            try:
                otc_px = tpex.fetch_daily_prices(d)
            except Exception as e:
                print(f"[warn] TPEX prices failed for {d}: {e}")
                otc_px = pd.DataFrame()
            day_px = pd.concat([tw_px, otc_px], ignore_index=True)
            day_px_tracked = day_px[day_px["stock_id"].isin(tracked_set)].copy()
            px_map = dict(zip(day_px["stock_id"], day_px["close"]))
            px_frames.append(day_px_tracked if not day_px_tracked.empty else day_px)

            try:
                tw_inst = twse.fetch_daily_institutional(d, px_map)
            except Exception as e:
                print(f"[warn] TWSE inst failed for {d}: {e}")
                tw_inst = pd.DataFrame()
            try:
                otc_inst = tpex.fetch_daily_institutional(d, px_map)
            except Exception as e:
                print(f"[warn] TPEX inst failed for {d}: {e}")
                otc_inst = pd.DataFrame()
            day_inst = pd.concat([tw_inst, otc_inst], ignore_index=True)
            if not day_inst.empty:
                inst_frames.append(day_inst[day_inst["stock_id"].isin(tracked_set)])

            try:
                day_margin = twse.fetch_daily_margin_short(d)
                if not day_margin.empty:
                    margin_frames.append(day_margin[day_margin["stock_id"].isin(tracked_set)])
            except Exception as e:
                print(f"[warn] TWSE margin failed for {d}: {e}")

        # Futures OI: fetch latest TAIFEX OpenAPI + historical FinMind TX OI (with 90d TAIEX)
        fut_frames = []
        try:
            fm = FinMindProvider(min_interval_sec=0.4)
            fm_taiex = fm.fetch_taiex_index(s_date - timedelta(days=95), e_date)
            merged_taiex = {**fm_taiex, **taiex_map}  # TWSE live overrides latest days when available
            fm_fut = fm.fetch_futures_oi(s_date - timedelta(days=90), e_date, taiex_map=merged_taiex)
            if not fm_fut.empty:
                fut_frames.append(fm_fut)
            taiex_map = merged_taiex
        except Exception as e:
            print(f"[warn] FinMind futures backfill skipped: {e}")
        try:
            latest_taifex = taifex.fetch_latest_futures_oi(taiex_map=taiex_map)
            if not latest_taifex.empty:
                fut_frames.append(latest_taifex)
        except Exception as e:
            print(f"[warn] TAIFEX OpenAPI skipped: {e}")

        # Ensure every trading day with taiex_map has at least a TX row so regime_df aligns cleanly
        fut_df = pd.concat(fut_frames, ignore_index=True) if fut_frames else pd.DataFrame()
        if not fut_df.empty:
            fut_df = fut_df.drop_duplicates(subset=["trade_date", "contract"], keep="last").sort_values(["contract", "trade_date"])
            fut_df["foreign_oi_chg"] = fut_df.groupby("contract")["foreign_oi_net"].diff().fillna(0.0)
            for td, txc in taiex_map.items():
                if txc > 0:
                    fut_df.loc[(fut_df["trade_date"] == td) & (fut_df["taiex_close"] <= 0), "taiex_close"] = txc
                    fut_df.loc[(fut_df["trade_date"] == td) & (fut_df["tx_close"] <= 0), "tx_close"] = txc
        elif taiex_map:
            fut_df = pd.DataFrame(
                [
                    {
                        "trade_date": td,
                        "contract": "TX",
                        "foreign_oi_net": 0.0,
                        "foreign_oi_chg": 0.0,
                        "trust_oi_net": 0.0,
                        "dealer_oi_net": 0.0,
                        "top10_net_oi": 0.0,
                        "retail_mtx_long_short_ratio": 0.0,
                        "taiex_close": txc,
                        "tx_close": txc,
                        "basis": 0.0,
                        "source": "twse_taiex",
                    }
                    for td, txc in sorted(taiex_map.items())
                ]
            )

        try:
            tdcc_df = tdcc.fetch_latest_tdcc()
            if not tdcc_df.empty:
                tdcc_df = tdcc_df[tdcc_df["stock_id"].isin(tracked_set)]
        except Exception as e:
            print(f"[warn] TDCC open data unreachable (common from overseas cloud runners): {e}")
            tdcc_df = pd.DataFrame()

        etf_date = latest_trading_day or e_date
        try:
            etf_df = etf_prov.fetch_twse_live_etf_nav(etf_date, etfs)
        except Exception as e:
            print(f"[warn] TWSE live ETF NAV skipped: {e}")
            etf_df = pd.DataFrame()

        counts["daily_prices"] = wh.upsert_df("daily_prices", pd.concat(px_frames, ignore_index=True) if px_frames else pd.DataFrame())
        counts["daily_institutional"] = wh.upsert_df("daily_institutional", pd.concat(inst_frames, ignore_index=True) if inst_frames else pd.DataFrame())
        counts["daily_margin_short"] = wh.upsert_df("daily_margin_short", pd.concat(margin_frames, ignore_index=True) if margin_frames else pd.DataFrame())
        counts["daily_futures_oi"] = wh.upsert_df("daily_futures_oi", fut_df)
        counts["weekly_tdcc"] = wh.upsert_df("weekly_tdcc", tdcc_df)
        counts["etf_daily_flow"] = wh.upsert_df("etf_daily_flow", etf_df)
        wh.set_metadata("data_mode", "official_live")
    else:
        raise ValueError(f"Unsupported sync mode: {mode}")

    wh.set_metadata("last_sync_ts", datetime.now().isoformat(timespec="seconds"))
    wh.set_metadata("sync_end_date", e_date.isoformat())
    return counts
