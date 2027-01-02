from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
import threading
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tw_chip_rotation.backtest.engine import BacktestConfig, run_ablation_study, run_backtest
from tw_chip_rotation.backtest.metrics import compute_factor_ic_decay, compute_settlement_window_tests
from tw_chip_rotation.config import load_config
from tw_chip_rotation.features.pipeline import build_all_features
from tw_chip_rotation.models.baseline import score_baseline_themes
from tw_chip_rotation.models.ml_ranker import run_walk_forward_ml
from tw_chip_rotation.providers.sync import load_static_configs_to_warehouse, sync_warehouse
from tw_chip_rotation.storage.warehouse import Warehouse
from tw_chip_rotation.themes.dynamic_cluster import detect_emerging_clusters

st.set_page_config(page_title="台股題材籌碼輪動與結算策略看板", layout="wide")

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        white-space: nowrap;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.90rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


_DB_LOCK = threading.Lock()


@st.cache_data(ttl=300)
def load_pipeline_bundle(root_str: str, cache_key: float):
    _ = cache_key
    cfg = load_config(root_str)
    # On Streamlit Community Cloud, warehouse.duckdb is not tracked in git (only data/parquet/*.parquet is).
    # Load directly into an in-memory DuckDB whenever Parquet is the authoritative source (no local DB or
    # Parquet is newer than DB), avoiding cross-thread file locks, stale WALs, and partial disk bootstraps.
    pq_files = list(cfg.parquet_dir.glob("*.parquet")) if cfg.parquet_dir.exists() else []
    newest_pq = max((p.stat().st_mtime for p in pq_files), default=0.0)
    use_memory_db = False
    with _DB_LOCK:
        if newest_pq > 0:
            if not cfg.db_path.exists():
                use_memory_db = True
            elif newest_pq > cfg.db_path.stat().st_mtime + 2.0:
                cfg.db_path.unlink(missing_ok=True)
                Path(f"{cfg.db_path}.wal").unlink(missing_ok=True)
                use_memory_db = True
        db_target: Path | str = ":memory:" if use_memory_db else cfg.db_path
        with Warehouse(db_target, cfg.parquet_dir) as wh:
            counts = wh.table_counts()
            if counts.get("daily_prices", 0) == 0:
                sync_warehouse(cfg, wh, mode="synthetic")
            elif counts.get("theme_constituents", 0) == 0 or counts.get("etf_rebalance_events", 0) == 0:
                load_static_configs_to_warehouse(cfg, wh, snapshot_date=date.today())
            data_mode = wh.get_metadata("data_mode", "unknown") or "unknown"
            last_sync = wh.get_metadata("last_sync_ts", "N/A") or "N/A"
            bundle = build_all_features(cfg, wh, save_to_db=False)
            curated = wh.query_df("SELECT * FROM theme_constituents WHERE track = 'curated'")
            etf_flow = wh.query_df("SELECT * FROM etf_daily_flow")
            rebal_events = wh.query_df("SELECT * FROM etf_rebalance_events")
    return cfg, data_mode, last_sync, bundle, curated, etf_flow, rebal_events


def main() -> None:
    st.title("台股題材籌碼趨勢・外資期現貨結算・ETF換股輪動系統")

    db_file = ROOT / "data" / "warehouse.duckdb"
    pq_dir = ROOT / "data" / "parquet"
    db_mtime = db_file.stat().st_mtime if db_file.exists() else 0.0
    pq_mtime = max((p.stat().st_mtime for p in pq_dir.glob("*.parquet")), default=0.0) if pq_dir.exists() else 0.0
    cache_key = max(db_mtime, pq_mtime)
    cfg, data_mode, last_sync, bundle, curated, etf_flow, rebal_events = load_pipeline_bundle(str(ROOT), cache_key)

    st.sidebar.header("全域設定與回測參數")
    st.sidebar.info(f"資料模式：`{data_mode}`\n\n最後更新：`{last_sync}`")

    use_margin = st.sidebar.checkbox("啟用融資/借券/當沖/集保濾網", value=True)
    use_etf = st.sidebar.checkbox("啟用 ETF 主被動拆解與換股模組", value=True)
    use_settle = st.sidebar.checkbox("啟用外資期現貨與結算風格切換", value=True)
    en_gap = st.sidebar.checkbox("啟用隔日跳空濾網 (Gap Filter)", value=True)
    en_ls = st.sidebar.checkbox("啟用多空平衡 (期貨/弱勢題材避險)", value=True)
    max_gap_pct = st.sidebar.slider("隔日跳空上限 (%)", 1.0, 6.0, 2.0, 0.5) / 100.0
    stop_loss_pct = -st.sidebar.slider("固定單筆停損 (%)", 4.0, 15.0, 10.0, 0.5) / 100.0
    atr_mult = st.sidebar.slider("ATR 移動停利倍數", 1.5, 4.5, 3.8, 0.2)

    scored = score_baseline_themes(
        bundle.theme_features,
        weights=cfg.settings["factors"]["baseline_weights"],
        use_margin_risk=use_margin,
        use_etf_flow=use_etf,
        use_settlement_regime=use_settle,
    )
    cur_scored = scored[scored["track"] == "curated"].copy()
    cur_scored["trade_date"] = pd.to_datetime(cur_scored["trade_date"]).dt.date
    latest_date = max(cur_scored["trade_date"])

    reg = bundle.regime_df.copy()
    if reg.empty or "trade_date" not in reg.columns:
        reg = pd.DataFrame(
            [
                {
                    "trade_date": latest_date,
                    "regime": "NEUTRAL",
                    "foreign_oi_net": 0.0,
                    "foreign_oi_chg_3d": 0.0,
                    "retail_mtx_long_short_ratio": 0.0,
                    "foreign_oi_z": 0.0,
                    "days_to_monthly_expiry": 99,
                    "days_to_weekly_expiry": 99,
                    "days_to_ftse_expiry": 99,
                    "taiex_close": 0.0,
                }
            ]
        )
        st.warning("期貨未平倉資料暫時為空，大盤結算雷達已切換為中性預設值。")
    else:
        reg["trade_date"] = pd.to_datetime(reg["trade_date"]).dt.date
        reg = reg.sort_values("trade_date")
    reg_upto = reg[reg["trade_date"] <= latest_date]
    latest_reg = reg_upto.iloc[-1] if not reg_upto.empty else reg.iloc[-1]

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. 盤後總覽與結算雷達",
            "2. 題材籌碼熱力圖與動態發現",
            "3. ETF 換股與作帳追蹤",
            "4. 明日操作清單 (含跳空上限)",
            "5. 歷史回測與驗證實驗室",
        ]
    )

    with tab1:
        st.subheader(f"大盤籌碼狀態與外資期現貨結算雷達 — {latest_date}")
        alloc = cfg.settings["strategy"]["regime_allocations"].get(
            str(latest_reg["regime"]), {"long_exposure": 0.75, "hedge_exposure": 0.15}
        )
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.metric("大盤狀態 (Regime)", str(latest_reg["regime"]))
        r1c2.metric("建議多方總曝險", f"{alloc['long_exposure']*100:.0f}%")
        r1c3.metric("建議空方／期貨避險", f"{alloc['hedge_exposure']*100:.0f}%")

        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.metric(
            "外資台指期淨未平倉",
            f"{latest_reg['foreign_oi_net']:,.0f} 口",
            f"3日變動 {latest_reg['foreign_oi_chg_3d']:+,.0f} 口",
        )
        r2c2.metric(
            "散戶小台多空比",
            f"{latest_reg['retail_mtx_long_short_ratio']:+.2f}",
            f"期貨 60日 Z-score {latest_reg['foreign_oi_z']:+.2f}",
        )
        r2c3.metric(
            "三結算日倒數",
            f"月結算 T-{int(latest_reg['days_to_monthly_expiry'])}",
            f"週選 T-{int(latest_reg['days_to_weekly_expiry'])} ｜ 富台指 T-{int(latest_reg['days_to_ftse_expiry'])}",
        )

        recent_reg = reg.tail(180)
        fig_oi = go.Figure()
        fig_oi.add_trace(go.Bar(x=recent_reg["trade_date"], y=recent_reg["foreign_oi_net"], name="外資台指期淨未平倉"))
        fig_oi.add_trace(
            go.Scatter(x=recent_reg["trade_date"], y=recent_reg["taiex_close"], name="加權指數", yaxis="y2", line=dict(color="#f59e0b", width=2))
        )
        fig_oi.update_layout(
            title="近 180 交易日：外資台指期未平倉口數 vs. 加權指數",
            yaxis=dict(title="未平倉口數"),
            yaxis2=dict(title="加權指數", overlaying="y", side="right"),
            height=420,
        )
        st.plotly_chart(fig_oi, use_container_width=True)

    with tab2:
        st.subheader(f"各題材籌碼綜合評分與近 10 日趨勢 — {latest_date}")
        st.caption("台股配色說明：🔴 深紅（≥ 65 分）＝ 籌碼強勢主流 ｜ 🟡 淡黃（≈ 50 分）＝ 市場平均中性 ｜ 🟢 深綠（≤ 35 分）＝ 籌碼弱勢退潮（列順序已依最新交易日分數由高至低排列）")
        recent_dates = sorted(cur_scored["trade_date"].unique())[-10:]
        day_th = cur_scored[cur_scored["trade_date"] == latest_date].sort_values("final_score", ascending=False)
        ordered_themes = day_th["theme_name"].tolist()

        heat_df = cur_scored[cur_scored["trade_date"].isin(recent_dates)].pivot(
            index="theme_name", columns="trade_date", values="final_score"
        )
        heat_df = heat_df.reindex([t for t in ordered_themes if t in heat_df.index])
        heat_df.columns = [d.strftime("%m/%d") for d in heat_df.columns]

        fig_heat = px.imshow(
            heat_df,
            color_continuous_scale="RdYlGn_r",
            zmin=15,
            zmax=85,
            text_auto=".0f",
            aspect="auto",
            labels=dict(x="交易日", y="題材名稱", color="勝率評分"),
            title="近 10 日題材隔日勝率評分熱力圖（台股紅強綠弱，0-100 分）",
        )
        fig_heat.update_traces(textfont=dict(size=12))
        fig_heat.update_layout(height=520, xaxis_type="category")
        st.plotly_chart(fig_heat, use_container_width=True)

        disp_th = day_th[
            [
                "theme_rank",
                "theme_name",
                "final_score",
                "spot_chip_score",
                "margin_risk_score",
                "etf_flow_score",
                "settlement_adj_score",
                "chip_breadth",
                "day_trade_avg",
                "etf_event_flag",
            ]
        ].copy()
        disp_th["final_score"] = disp_th["final_score"].round(1)
        for c in ["spot_chip_score", "margin_risk_score", "etf_flow_score", "settlement_adj_score"]:
            disp_th[c] = disp_th[c].round(2)
        disp_th["chip_breadth"] = (disp_th["chip_breadth"] * 100).round(1)
        disp_th["day_trade_avg"] = (disp_th["day_trade_avg"] * 100).round(1)
        disp_th.columns = [
            "名次",
            "題材名稱",
            "綜合評分",
            "現貨籌碼Z",
            "散戶風險Z",
            "ETF動能Z",
            "結算調整Z",
            "籌碼廣度(%)",
            "均當沖比(%)",
            "ETF事件",
        ]
        st.dataframe(disp_th, hide_index=True, use_container_width=True)

        st.markdown("### 動態聚類引擎：自動偵測共動／新興族群")
        if not bundle.dynamic_clusters.empty:
            dc = bundle.dynamic_clusters.copy()
            dc["trade_date"] = pd.to_datetime(dc["trade_date"]).dt.date
            latest_dc_d = max(dc["trade_date"])
            em_df = detect_emerging_clusters(dc[dc["trade_date"] == latest_dc_d], curated)
            st.dataframe(em_df, use_container_width=True)
        else:
            st.info("尚無動態聚類結果。")

    with tab3:
        st.subheader("投信籌碼主動 vs. 被動拆解 & ETF 換股事件雷達")
        st.caption(
            "解讀重點：紅柱（主動投信）＝ 投信總買賣超扣除大型 ETF 申贖與換股過渡期被動估算後之淨值；"
            "藍柱（大型 ETF 被動估算）＝ 涵蓋 0050/0056/00878/00919/00929/00940 當日實際申贖（單位數變動×權重）＋ 換股過渡期調權估算。"
            "因單日爆量個股達數十億、日常申贖約數千萬，圖表下方另附精確數值比對表方便逐檔核對。"
        )
        sp_latest = bundle.stock_panel[pd.to_datetime(bundle.stock_panel["trade_date"]).dt.date == latest_date].copy()
        sp_top = (
            sp_latest.reindex(sp_latest["trust_net_twd"].abs().sort_values(ascending=False).index)
            .head(15)
            .sort_values("trust_net_twd", ascending=False)
            .copy()
        )
        sp_top["company_name"] = sp_top["stock_id"].astype(str).map(cfg.stock_name)
        sp_top["stock_label"] = sp_top.apply(
            lambda r: f"{r['stock_id']}<br>{r['company_name']}" if r["company_name"] else str(r["stock_id"]),
            axis=1,
        )

        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Bar(
                x=sp_top["stock_label"],
                y=(sp_top["active_trust_twd"] / 1e6).round(1),
                name="主動投信淨買超 (百萬)",
                marker_color="#ef4444",
                text=(sp_top["active_trust_twd"] / 1e6).round(0).astype(int),
                textposition="outside",
            )
        )
        fig_tr.add_trace(
            go.Bar(
                x=sp_top["stock_label"],
                y=(sp_top["passive_trust_twd"] / 1e6).round(1),
                name="大型 ETF 被動估算 (百萬)",
                marker_color="#38bdf8",
                text=(sp_top["passive_trust_twd"] / 1e6).round(1),
                textposition="outside",
            )
        )
        fig_tr.update_layout(
            barmode="group",
            xaxis_type="category",
            xaxis_title="股票代號 / 公司名稱（依投信總買賣超由高至低排序）",
            yaxis_title="淨買賣超金額（百萬元新台幣）",
            title=f"{latest_date} 投信買賣超前 15 檔：主動 vs. 被動拆解",
            height=460,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tr, use_container_width=True)

        # Direct numeric audit table for passive vs active comparison
        audit_df = pd.DataFrame(
            {
                "股票代號": sp_top["stock_id"].astype(str),
                "公司名稱": sp_top["company_name"],
                "投信總買賣超(百萬)": (sp_top["trust_net_twd"] / 1e6).round(2),
                "主動投信估算(百萬)": (sp_top["active_trust_twd"] / 1e6).round(2),
                "大型ETF被動估算(百萬)": (sp_top["passive_trust_twd"] / 1e6).round(2),
                "被動占比(%)": (
                    (sp_top["passive_trust_twd"].abs() / sp_top["trust_net_twd"].abs().clip(lower=1.0)) * 100.0
                ).round(1),
                "ETF換股狀態": sp_top["etf_event_state"],
            }
        )
        with st.expander("展開檢視：前 15 檔投信主動 vs. 大型 ETF 被動估算精確數值比對表", expanded=True):
            st.dataframe(audit_df, hide_index=True, use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### 主題型 ETF 近 5 日資金淨流入與最新折溢價")
            th_etfs = {str(e["etf_id"]): str(e["name"]) for e in cfg.etf_universe.get("thematic_etfs", [])}
            if not etf_flow.empty:
                ef = etf_flow[etf_flow["etf_id"].isin(th_etfs.keys())].copy()
                ef["trade_date"] = pd.to_datetime(ef["trade_date"]).dt.date
                ef_recent = ef[ef["trade_date"].isin(sorted(ef["trade_date"].unique())[-5:])].sort_values("trade_date")
                ef_sum = ef_recent.groupby("etf_id", as_index=False).agg(
                    net_inflow_5d_m=("net_inflow_twd", lambda x: round(x.sum() / 1e6, 2)),
                    latest_prem_pct=("premium_discount_pct", lambda x: round(x.iloc[-1] * 100, 2)),
                )
                ef_sum["ETF名稱"] = ef_sum["etf_id"].map(th_etfs)
                ef_sum = ef_sum[["etf_id", "ETF名稱", "net_inflow_5d_m", "latest_prem_pct"]].sort_values("net_inflow_5d_m", ascending=False)
                ef_sum.columns = ["ETF代號", "ETF名稱", "近5日淨流入(百萬)", "最新折溢價(%)"]
                st.dataframe(ef_sum, hide_index=True, use_container_width=True)
        with c_right:
            st.markdown("#### 近期 ETF 換股審核事件表")
            if not rebal_events.empty:
                reb_disp = rebal_events.sort_values("effective_date", ascending=False).head(15).copy()
                reb_disp["公司名稱"] = reb_disp["stock_id"].astype(str).map(cfg.stock_name)
                reb_disp["announce_date"] = pd.to_datetime(reb_disp["announce_date"]).dt.strftime("%Y-%m-%d")
                reb_disp["effective_date"] = pd.to_datetime(reb_disp["effective_date"]).dt.strftime("%Y-%m-%d")
                reb_disp["action"] = reb_disp["action"].map({"ADD": "🟢 納入 (ADD)", "DEL": "🔴 剔除 (DEL)"}).fillna(reb_disp["action"])
                reb_disp = reb_disp[["etf_id", "announce_date", "effective_date", "stock_id", "公司名稱", "action", "transition_days"]]
                reb_disp.columns = ["ETF代號", "公告日", "生效日", "股票代號", "公司名稱", "調整動作", "過渡天數"]
                st.dataframe(reb_disp, hide_index=True, use_container_width=True)

    with tab4:
        st.subheader(f"明日開盤多空觀察清單（含 +{max_gap_pct*100:.1f}% 跳空上限防呆）")
        day_th = cur_scored[cur_scored["trade_date"] == latest_date].sort_values("final_score", ascending=False)
        sp_latest = bundle.stock_panel[pd.to_datetime(bundle.stock_panel["trade_date"]).dt.date == latest_date].copy()
        m = curated.copy()
        m["effective_date"] = pd.to_datetime(m["effective_date"]).dt.date
        m = m[m["effective_date"] <= latest_date]

        long_list = []
        for _, tr in day_th.head(3).iterrows():
            sids = m.loc[m["theme_id"] == tr["theme_id"], "stock_id"].astype(str).tolist()
            sub = sp_latest[(sp_latest["stock_id"].isin(sids)) & (sp_latest["is_liquid"])].sort_values("stock_chip_score", ascending=False)
            for _, sr in sub.head(2).iterrows():
                px_c = float(sr["close"])
                long_list.append(
                    {
                        "強勢題材": tr["theme_name"],
                        "股票代號": sr["stock_id"],
                        "公司名稱": cfg.stock_name(str(sr["stock_id"])),
                        "今日收盤": round(px_c, 2),
                        "明日跳空拒追上限": round(px_c * (1.0 + max_gap_pct), 2),
                        "初始硬停損價": round(px_c * (1.0 + stop_loss_pct), 2),
                        "個股籌碼分": round(float(sr["stock_chip_score"]), 3),
                        "外資買超(百萬)": round(float(sr["foreign_net_twd"]) / 1e6, 1),
                        "主動投信(百萬)": round(float(sr["active_trust_twd"]) / 1e6, 1),
                        "當沖比(%)": round(float(sr["day_trade_ratio"]) * 100, 1),
                        "ETF事件": sr["etf_event_state"],
                    }
                )
        st.markdown("#### 多方強勢題材切入清單")
        st.dataframe(pd.DataFrame(long_list), hide_index=True, use_container_width=True)

        short_list = []
        for _, tr in day_th.tail(2).iterrows():
            sids = m.loc[m["theme_id"] == tr["theme_id"], "stock_id"].astype(str).tolist()
            sub = sp_latest[(sp_latest["stock_id"].isin(sids)) & (sp_latest["is_liquid"])].sort_values("stock_chip_score", ascending=True)
            for _, sr in sub.head(2).iterrows():
                short_list.append(
                    {
                        "弱勢題材": tr["theme_name"],
                        "股票代號": sr["stock_id"],
                        "公司名稱": cfg.stock_name(str(sr["stock_id"])),
                        "今日收盤": round(float(sr["close"]), 2),
                        "個股籌碼分": round(float(sr["stock_chip_score"]), 3),
                        "外資買超(百萬)": round(float(sr["foreign_net_twd"]) / 1e6, 1),
                        "融資變化(張)": round(float(sr["margin_net_chg_shares"]) / 1000.0, 0),
                        "ETF事件": sr["etf_event_state"],
                    }
                )
        st.markdown("#### 弱勢題材避開／空方避險清單")
        st.dataframe(pd.DataFrame(short_list), hide_index=True, use_container_width=True)

    with tab5:
        first_date = min(cur_scored["trade_date"])
        st.subheader(f"{first_date} ～ {latest_date} 歷史動態回測與統計檢定實驗室（共 {cur_scored['trade_date'].nunique()} 交易日）")
        bcfg = BacktestConfig.from_app_config(cfg)
        bcfg.enable_gap_filter = en_gap
        bcfg.max_gap_up_pct = max_gap_pct
        bcfg.enable_long_short = en_ls
        bcfg.enable_regime_switch = use_settle
        bcfg.stock_stop_loss_pct = stop_loss_pct
        bcfg.atr_trailing_mult = atr_mult

        res = run_backtest(cfg, scored, bundle.stock_panel, curated, bundle.regime_df, bt_cfg=bcfg)
        mn = res.metrics_net
        m1, m2, m3 = st.columns(3)
        m1.metric("稅後年化報酬 (Net CAGR)", f"{mn.get('cagr', 0)*100:.2f}%", f"相對大盤 Alpha {mn.get('alpha_cagr', 0)*100:+.2f}%")
        m2.metric("淨夏普值 (Sharpe)", f"{mn.get('sharpe', 0):.2f}", f"獲利因子 {mn.get('profit_factor', 0):.2f}")
        m3.metric("最大回撤 (MDD)", f"{mn.get('max_drawdown', 0)*100:.2f}%")

        m4, m5, m6 = st.columns(3)
        m4.metric("交易勝率", f"{mn.get('win_rate', 0)*100:.1f}%", f"總交易 {mn.get('n_trades', 0)} 筆")
        m5.metric("跳空拒追攔截次數", f"{res.skipped_gap_entries} 次")
        m6.metric("強勢題材等權年化", f"{res.theme_ew_metrics.get('cagr', 0)*100:.2f}%", f"Sharpe {res.theme_ew_metrics.get('sharpe', 0):.2f}")

        eq = res.equity_curve
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=eq["trade_date"], y=eq["net_equity"], name="策略稅後淨值 (Net)", line=dict(width=2.5)))
        fig_eq.add_trace(go.Scatter(x=eq["trade_date"], y=eq["gross_equity"], name="策略稅前淨值 (Gross)", line=dict(dash="dot")))
        fig_eq.add_trace(go.Scatter(x=eq["trade_date"], y=eq["theme_ew_equity"], name="強勢題材等權籃子"))
        fig_eq.add_trace(go.Scatter(x=eq["trade_date"], y=eq["taiex_equity"], name="加權指數基準 (TAIEX)", line=dict(color="#94a3b8")))
        fig_eq.update_layout(
            title=f"策略淨值 vs. 題材等權籃子 vs. 加權指數（{first_date} ～ {latest_date}）",
            xaxis=dict(title="交易日期", dtick="M3", tickformat="%Y-%m"),
            yaxis_title="資產淨值 (TWD)",
            hovermode="x unified",
            height=450,
        )
        st.plotly_chart(fig_eq, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 分年度績效表現（檢驗 2022 熊市與多頭年）")
            st.dataframe(res.yearly_breakdown, use_container_width=True)
            st.markdown("#### 多期因子預測力診斷 (T+1 / T+3 / T+5 / T+10 Rank IC)")
            st.dataframe(compute_factor_ic_decay(scored, bundle.stock_panel, curated), use_container_width=True)
        with col_b:
            st.markdown("#### 三種結算窗口統計顯著性檢定（中小型題材 − 權值題材）")
            st.dataframe(compute_settlement_window_tests(scored, bundle.stock_panel, curated, bundle.regime_df), use_container_width=True)
            if st.button("執行消融實驗 (Ablation Study) ＋ Walk-Forward ML 比對"):
                with st.spinner("正在執行 5 組消融回測與 Walk-Forward ML 樣本外比對..."):
                    ab_df = run_ablation_study(cfg, bundle.theme_features, bundle.stock_panel, curated, bundle.regime_df)
                    ml_res = run_walk_forward_ml(cfg, scored, bundle.stock_panel, curated)
                st.markdown("##### 消融實驗對照表")
                st.dataframe(ab_df, use_container_width=True)
                st.success(
                    f"Walk-Forward 樣本外 Rank IC ({ml_res.oos_dates_count} 日) — "
                    f"Baseline: {ml_res.oos_ic_baseline:.4f} | LightGBM: {ml_res.oos_ic_lgbm:.4f} | Ridge: {ml_res.oos_ic_ridge:.4f}"
                )


if __name__ == "__main__":
    main()
