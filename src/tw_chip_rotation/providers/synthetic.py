from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd

from ..config import AppConfig
from .base import MarketDataProvider
from .tdcc import TDCCProvider


class SyntheticTWMarketProvider(MarketDataProvider):
    """Statistically calibrated 2021-2026 Taiwan market simulator for offline testing & ablation validation.

    Models realistic Taiwan market dynamics:
    - Macro regimes: 2021 bull, 2022 bear, 2023-2026 AI & high-dividend ETF cycle
    - Theme-level capital rotation waves with institutional chip persistence (3-12 days)
    - Foreign spot-futures monthly/weekly/FTSE settlement pressure on heavyweight vs. OTC themes
    - ETF passive subscription flows, rebalance window buying pressure, and effective-date reversal
    - Retail margin chasing, day-trade overheating, and next-day gap-up trap mechanics
    """

    name = "synthetic_tw"

    def __init__(self, cfg: AppConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = seed
        self._cache: dict[str, pd.DataFrame] | None = None

    @staticmethod
    def _trading_dates(start_date: date, end_date: date) -> list[date]:
        days = pd.bdate_range(start_date, end_date)
        return [d.date() for d in days]

    @staticmethod
    def _third_wednesday(year: int, month: int) -> date:
        first = date(year, month, 1)
        offset = (2 - first.weekday()) % 7
        return first + timedelta(days=offset + 14)

    def _simulate_all(self, start_date: date, end_date: date) -> dict[str, pd.DataFrame]:
        if self._cache is not None:
            return self._cache

        rng = np.random.default_rng(self.seed)
        dates = self._trading_dates(start_date, end_date)
        n_days = len(dates)

        themes = self.cfg.themes_curated
        stocks = self.cfg.all_tracked_stocks()
        etfs = self.cfg.all_tracked_etfs()
        n_stocks = len(stocks)
        stock_idx = {s: i for i, s in enumerate(stocks)}

        # Map stock -> themes and heavyweight score
        stock_themes: dict[str, list[str]] = {s: [] for s in stocks}
        stock_hw = np.full(n_stocks, 0.25)
        theme_ids = [t["theme_id"] for t in themes]
        for t in themes:
            tid = t["theme_id"]
            hw = float(t.get("heavyweight_bias", 0.3))
            for s in t.get("stocks", []):
                if s in stock_themes:
                    stock_themes[s].append(tid)
                    stock_hw[stock_idx[s]] = max(stock_hw[stock_idx[s]], hw)

        # 1. Macro market regime & TAIEX + Foreign Futures OI
        mkt_ret = np.zeros(n_days)
        foreign_oi = np.zeros(n_days)
        retail_mtx = np.zeros(n_days)
        taiex = np.zeros(n_days)
        taiex_level = 14900.0
        oi_level = -15000.0

        # Theme latent momentum factor (AR(1) rotation waves)
        theme_latent = np.zeros((n_days, len(theme_ids)))
        for j in range(len(theme_ids)):
            phi = 0.88
            eps = rng.normal(0, 0.35, n_days)
            for t in range(1, n_days):
                theme_latent[t, j] = phi * theme_latent[t - 1, j] + eps[t]

        # Precompute settlement flags
        is_monthly_window = np.zeros(n_days, dtype=bool)
        for i, d in enumerate(dates):
            tw = self._third_wednesday(d.year, d.month)
            delta = (tw - d).days
            if 0 <= delta <= 7:
                is_monthly_window[i] = True

        # Generate macro returns & foreign futures OI
        for i, d in enumerate(dates):
            yr = d.year
            if yr == 2021:
                drift, vol = 0.0007, 0.011
                oi_target = -22000.0
            elif yr == 2022:
                drift, vol = -0.0009, 0.014
                oi_target = -32000.0
            elif yr == 2023:
                drift, vol = 0.0008, 0.0095
                oi_target = -5000.0
            else:
                drift, vol = 0.00075, 0.0115
                oi_target = -26000.0 if yr >= 2024 else -10000.0

            # Periodic foreign futures pressure cycles
            cycle = 14000.0 * np.sin(2 * np.pi * i / 45.0)
            oi_level = 0.86 * oi_level + 0.14 * (oi_target + cycle) + rng.normal(0, 3200.0)
            foreign_oi[i] = oi_level

            # Settlement pressure when foreign OI is deeply short
            settle_drag = -0.0022 if (is_monthly_window[i] and oi_level < -30000.0) else 0.0
            mkt_ret[i] = drift + settle_drag + rng.normal(0, vol)
            taiex_level *= (1.0 + mkt_ret[i])
            taiex[i] = taiex_level
            # Retail MTX is negatively correlated with market trend & foreign OI
            retail_mtx[i] = np.clip(-0.45 * (mkt_ret[i] / 0.01) - 0.15 * (oi_level / 30000.0) + rng.normal(0, 0.15), -0.8, 0.8)

        # Build ETF rebalance event lookup: (date, stock_id) -> effect
        rebal_effect: dict[tuple[date, str], tuple[float, bool]] = {}
        for ev in self.cfg.etf_rebalance_events:
            ann = pd.to_datetime(ev["announce_date"]).date()
            eff = pd.to_datetime(ev["effective_date"]).date()
            for sid in ev.get("additions", []):
                for d in dates:
                    if ann <= d < eff:
                        rebal_effect[(d, str(sid))] = (1.0, False)
                    elif d == eff or (0 < (d - eff).days <= 4):
                        rebal_effect[(d, str(sid))] = (-0.65, True)
            for sid in ev.get("deletions", []):
                for d in dates:
                    if ann <= d <= eff:
                        rebal_effect[(d, str(sid))] = (-0.9, False)

        # 2. Simulate ETF daily flows
        etf_rows = []
        etf_passive_stock_flow = np.zeros((n_days, n_stocks))
        major_etfs = {str(e["etf_id"]): e for e in self.cfg.etf_universe.get("major_passive_etfs", [])}
        thematic_etfs = {str(e["etf_id"]): e for e in self.cfg.etf_universe.get("thematic_etfs", [])}
        theme_id_to_col = {tid: idx for idx, tid in enumerate(theme_ids)}

        for etf_id in etfs:
            nav = float(rng.uniform(15.0, 140.0))
            shares = float(rng.uniform(3e8, 4e9))
            for i, d in enumerate(dates):
                # Thematic ETFs co-move with their mapped themes
                mapped_sig = 0.0
                if etf_id in thematic_etfs:
                    m_cols = [theme_id_to_col[m] for m in thematic_etfs[etf_id].get("mapped_themes", []) if m in theme_id_to_col]
                    if m_cols:
                        mapped_sig = float(np.mean(theme_latent[i, m_cols]))
                nav *= (1.0 + mkt_ret[i] + 0.002 * mapped_sig + rng.normal(0, 0.004))
                prem = float(np.clip(0.003 * mapped_sig + rng.normal(0, 0.0025), -0.015, 0.02))
                sh_delta = shares * (0.0012 * mapped_sig + rng.normal(0.0004, 0.0045))
                shares = max(shares + sh_delta, 1e7)
                inflow = sh_delta * nav
                etf_rows.append(
                    {
                        "trade_date": d,
                        "etf_id": etf_id,
                        "nav": nav,
                        "market_price": nav * (1.0 + prem),
                        "premium_discount_pct": prem,
                        "shares_outstanding": shares,
                        "shares_delta": sh_delta,
                        "net_inflow_twd": inflow,
                        "source": self.name,
                    }
                )
                if etf_id in major_etfs:
                    for sid, w in major_etfs[etf_id].get("approx_weights", {}).items():
                        if sid in stock_idx:
                            etf_passive_stock_flow[i, stock_idx[sid]] += inflow * float(w)

        # 3. Simulate stock prices, institutional chips, margin/short, day-trade, TDCC
        price_rows = []
        inst_rows = []
        margin_rows = []
        tdcc_rows = []

        # Base prices & turnover scale per stock
        base_px = rng.uniform(35.0, 550.0, n_stocks)
        base_turnover = rng.uniform(1.2e8, 3.5e9, n_stocks)
        if "2330" in stock_idx:
            base_px[stock_idx["2330"]] = 600.0
            base_turnover[stock_idx["2330"]] = 2.5e10

        # Precompute stock active chip signal so day t chips genuinely forecast day t+1..t+4 drift
        # while next-day gap-up traps occur on day-trade overheated names!
        closes = np.zeros((n_days, n_stocks))
        closes[0] = base_px
        active_chip_signal = np.zeros((n_days, n_stocks))
        day_trade_overheat = np.zeros((n_days, n_stocks))

        for s_i, sid in enumerate(stocks):
            t_cols = [theme_id_to_col[tid] for tid in stock_themes[sid] if tid in theme_id_to_col]
            hw = stock_hw[s_i]
            px = base_px[s_i]
            m_bal = base_turnover[s_i] / px * 1.8
            s_bal = m_bal * 0.08
            sbl_bal = m_bal * 0.12
            major_400 = float(rng.uniform(45.0, 78.0))
            major_1000 = major_400 * float(rng.uniform(0.65, 0.85))
            retail_10 = float(rng.uniform(8.0, 24.0))

            for i, d in enumerate(dates):
                t_sig = float(np.mean(theme_latent[i, t_cols])) if t_cols else 0.0
                # Foreign settlement drag hits heavyweight stocks harder; non-heavyweight OTC themes get rotation inflow
                settle_style = 0.0
                if is_monthly_window[i] and foreign_oi[i] < -28000.0:
                    settle_style = -0.9 * hw + 0.55 * (1.0 - hw)
                elif is_monthly_window[i] and foreign_oi[i] > -8000.0:
                    settle_style = 0.45 * hw

                reb_dir, is_eff_rev = rebal_effect.get((d, sid), (0.0, False))

                # Yesterday's chip signal drives today's intraday/close continuation
                prev_sig = active_chip_signal[i - 1, s_i] if i > 0 else 0.0
                prev_ovh = day_trade_overheat[i - 1, s_i] if i > 0 else 0.0

                # Open gap: overheated or hyped stocks gap up sharply (>3%) and then fade intraday!
                gap_ret = 0.0045 * prev_sig + 0.018 * max(prev_ovh - 0.5, 0.0) + rng.normal(0.0, 0.007)
                gap_ret = float(np.clip(gap_ret, -0.095, 0.095))
                intraday_fade = -0.016 * max(gap_ret - 0.03, 0.0) / 0.02 - 0.008 * max(prev_ovh - 0.5, 0.0)
                alpha_ret = (
                    0.0042 * prev_sig
                    + 0.0030 * settle_style
                    + 0.0065 * reb_dir
                    + intraday_fade
                    + rng.normal(0.0, 0.016)
                )
                total_ret = float(np.clip(mkt_ret[i] * (0.7 + 0.6 * hw) + alpha_ret, -0.099, 0.099))
                prev_close = px
                open_px = round(max(prev_close * (1.0 + gap_ret), 1.0), 2)
                close_px = round(max(prev_close * (1.0 + total_ret), 1.0), 2)
                high_px = round(max(open_px, close_px) * (1.0 + abs(rng.normal(0.008, 0.006))), 2)
                low_px = round(min(open_px, close_px) * (1.0 - abs(rng.normal(0.008, 0.006))), 2)
                high_px = min(high_px, round(prev_close * 1.10, 2))
                low_px = max(low_px, round(prev_close * 0.90, 2))
                px = close_px
                closes[i, s_i] = px

                vol_mult = float(np.exp(np.clip(0.35 * abs(t_sig) + rng.normal(0, 0.35), -1.0, 1.8)))
                turnover = base_turnover[s_i] * vol_mult
                volume = turnover / max(close_px, 1.0)

                # Today's institutional chips (reflect latent theme momentum + settlement + ETF passive + active)
                sig_today = 0.65 * t_sig + 0.35 * settle_style + 0.5 * (reb_dir if not is_eff_rev else -0.4) + rng.normal(0, 0.4)
                active_chip_signal[i, s_i] = sig_today

                foreign_twd = turnover * float(np.clip(0.045 * sig_today + rng.normal(0, 0.03), -0.35, 0.35))
                active_trust_twd = turnover * float(np.clip(0.025 * sig_today + rng.normal(0, 0.015), -0.20, 0.20))
                passive_trust_twd = float(etf_passive_stock_flow[i, s_i])
                if reb_dir > 0:
                    passive_trust_twd += turnover * 0.06
                elif reb_dir < 0 and not is_eff_rev:
                    passive_trust_twd -= turnover * 0.06
                total_trust_twd = active_trust_twd + passive_trust_twd
                dealer_self_twd = turnover * float(np.clip(0.012 * sig_today + rng.normal(0, 0.012), -0.10, 0.10))
                dealer_hedge_twd = turnover * float(rng.normal(0, 0.008))

                # Margin / SBL / Day-trading
                dt_ratio = float(np.clip(0.26 + 0.12 * max(total_ret / 0.03, 0.0) + rng.normal(0, 0.09), 0.04, 0.78))
                day_trade_overheat[i, s_i] = 1.0 if dt_ratio > 0.52 else 0.0
                m_chg = volume * float(np.clip(-0.02 * sig_today + 0.03 * (total_ret > 0.02) + rng.normal(0, 0.02), -0.15, 0.15))
                m_bal = max(m_bal + m_chg, 0.0)
                s_chg = volume * float(np.clip(0.004 * (total_ret > 0.03) + rng.normal(0, 0.004), -0.05, 0.05))
                s_bal = max(s_bal + s_chg, 0.0)
                sbl_chg = volume * float(np.clip(-0.008 * sig_today + rng.normal(0, 0.006), -0.06, 0.06))
                sbl_bal = max(sbl_bal + sbl_chg, 0.0)

                price_rows.append(
                    {
                        "trade_date": d,
                        "stock_id": sid,
                        "market": "TPEX" if hw < 0.2 else "TWSE",
                        "open": open_px,
                        "high": high_px,
                        "low": low_px,
                        "close": close_px,
                        "prev_close": prev_close,
                        "volume": volume,
                        "turnover_twd": turnover,
                        "is_limit_up": bool(total_ret >= 0.095 and close_px >= high_px * 0.999),
                        "is_limit_down": bool(total_ret <= -0.095 and close_px <= low_px * 1.001),
                        "market_cap_twd": base_turnover[s_i] * 80.0,
                        "is_etf": False,
                        "source": self.name,
                    }
                )
                inst_rows.append(
                    {
                        "trade_date": d,
                        "stock_id": sid,
                        "foreign_net_shares": foreign_twd / close_px,
                        "foreign_net_twd": foreign_twd,
                        "trust_net_shares": total_trust_twd / close_px,
                        "trust_net_twd": total_trust_twd,
                        "dealer_self_net_shares": dealer_self_twd / close_px,
                        "dealer_self_net_twd": dealer_self_twd,
                        "dealer_hedge_net_shares": dealer_hedge_twd / close_px,
                        "dealer_hedge_net_twd": dealer_hedge_twd,
                        "total_inst_net_twd": foreign_twd + total_trust_twd + dealer_self_twd + dealer_hedge_twd,
                        "source": self.name,
                    }
                )
                margin_rows.append(
                    {
                        "trade_date": d,
                        "stock_id": sid,
                        "margin_buy_shares": max(m_chg, 0.0) + volume * 0.04,
                        "margin_sell_shares": max(-m_chg, 0.0) + volume * 0.04,
                        "margin_balance_shares": m_bal,
                        "margin_net_chg_shares": m_chg,
                        "short_balance_shares": s_bal,
                        "short_net_chg_shares": s_chg,
                        "sbl_short_balance_shares": sbl_bal,
                        "sbl_short_chg_shares": sbl_chg,
                        "day_trade_shares": volume * dt_ratio,
                        "day_trade_ratio": dt_ratio,
                        "source": self.name,
                    }
                )

                # Weekly Friday TDCC snapshot (strictly available next Monday!)
                if d.weekday() == 4:
                    major_400 = float(np.clip(major_400 + 0.25 * sig_today + rng.normal(0, 0.2), 20.0, 92.0))
                    major_1000 = float(np.clip(major_1000 + 0.18 * sig_today + rng.normal(0, 0.15), 10.0, major_400))
                    retail_10 = float(np.clip(retail_10 - 0.15 * sig_today + rng.normal(0, 0.15), 3.0, 45.0))
                    tdcc_rows.append(
                        {
                            "as_of_date": d,
                            "available_date": TDCCProvider.next_monday(d),
                            "stock_id": sid,
                            "major_400_pct": major_400,
                            "major_1000_pct": major_1000,
                            "retail_10_pct": retail_10,
                            "total_shareholders": int(rng.integers(15000, 450000)),
                            "source": self.name,
                        }
                    )

        # Futures OI dataframe (TX)
        fut_rows = []
        for i, d in enumerate(dates):
            chg = foreign_oi[i] - foreign_oi[i - 1] if i > 0 else 0.0
            basis = float(rng.normal(5.0, 28.0) - (25.0 if foreign_oi[i] < -32000 else 0.0))
            fut_rows.append(
                {
                    "trade_date": d,
                    "contract": "TX",
                    "foreign_oi_net": float(foreign_oi[i]),
                    "foreign_oi_chg": float(chg),
                    "trust_oi_net": float(18000.0 + rng.normal(0, 2500.0)),
                    "dealer_oi_net": float(rng.normal(-2000.0, 3000.0)),
                    "top10_net_oi": float(0.65 * foreign_oi[i] + rng.normal(0, 3500.0)),
                    "retail_mtx_long_short_ratio": float(retail_mtx[i]),
                    "taiex_close": float(taiex[i]),
                    "tx_close": float(taiex[i] + basis),
                    "basis": basis,
                    "source": self.name,
                }
            )

        self._cache = {
            "prices": pd.DataFrame(price_rows),
            "institutional": pd.DataFrame(inst_rows),
            "margin_short": pd.DataFrame(margin_rows),
            "tdcc": pd.DataFrame(tdcc_rows),
            "futures_oi": pd.DataFrame(fut_rows),
            "etf_flows": pd.DataFrame(etf_rows),
        }
        return self._cache

    def fetch_prices(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        df = self._simulate_all(start_date, end_date)["prices"]
        return df[df["stock_id"].isin(stock_ids)].copy() if stock_ids else df.copy()

    def fetch_institutional(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        df = self._simulate_all(start_date, end_date)["institutional"]
        return df[df["stock_id"].isin(stock_ids)].copy() if stock_ids else df.copy()

    def fetch_margin_short(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        df = self._simulate_all(start_date, end_date)["margin_short"]
        return df[df["stock_id"].isin(stock_ids)].copy() if stock_ids else df.copy()

    def fetch_tdcc(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        df = self._simulate_all(start_date, end_date)["tdcc"]
        return df[df["stock_id"].isin(stock_ids)].copy() if stock_ids else df.copy()

    def fetch_futures_oi(self, start_date: date, end_date: date) -> pd.DataFrame:
        return self._simulate_all(start_date, end_date)["futures_oi"].copy()

    def fetch_etf_flows(self, start_date: date, end_date: date, etf_ids: list[str] | None = None) -> pd.DataFrame:
        df = self._simulate_all(start_date, end_date)["etf_flows"]
        return df[df["etf_id"].isin(etf_ids)].copy() if etf_ids else df.copy()
