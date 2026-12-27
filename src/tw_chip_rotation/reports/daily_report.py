from __future__ import annotations

from datetime import date
from pathlib import Path
import pandas as pd

from ..config import AppConfig
from ..themes.dynamic_cluster import detect_emerging_clusters


def generate_daily_reports(
    cfg: AppConfig,
    scored_themes: pd.DataFrame,
    stock_panel: pd.DataFrame,
    curated_constituents: pd.DataFrame,
    regime_df: pd.DataFrame,
    dynamic_clusters: pd.DataFrame,
    data_mode: str = "synthetic",
    as_of_date: date | None = None,
) -> tuple[Path, Path]:
    """Generate standalone post-market Markdown & interactive HTML daily decision reports."""
    cur = scored_themes[scored_themes["track"] == "curated"].copy()
    cur["trade_date"] = pd.to_datetime(cur["trade_date"]).dt.date
    target_date = as_of_date or max(cur["trade_date"])

    day_th = cur[cur["trade_date"] == target_date].sort_values("final_score", ascending=False).copy()
    sp = stock_panel.copy()
    sp["trade_date"] = pd.to_datetime(sp["trade_date"]).dt.date
    day_sp = sp[sp["trade_date"] == target_date].copy()

    reg = regime_df.copy()
    reg["trade_date"] = pd.to_datetime(reg["trade_date"]).dt.date
    reg_row = reg[reg["trade_date"] == target_date].iloc[-1] if not reg[reg["trade_date"] == target_date].empty else None

    st_cfg = cfg.settings["strategy"]
    max_gap = float(st_cfg.get("max_gap_up_pct", 0.03))
    top_n = int(st_cfg.get("entry_top_themes", 3))
    stocks_k = int(st_cfg.get("stocks_per_theme", 2))

    # Build tomorrow's actionable Long Watchlist with Gap-Filter price ceiling
    m = curated_constituents.copy()
    m["effective_date"] = pd.to_datetime(m["effective_date"]).dt.date
    m = m[m["effective_date"] <= target_date]

    long_rows = []
    for _, tr in day_th.head(top_n).iterrows():
        tid = str(tr["theme_id"])
        tname = str(tr["theme_name"])
        sids = m.loc[m["theme_id"] == tid, "stock_id"].astype(str).tolist()
        sub = day_sp[(day_sp["stock_id"].isin(sids)) & (day_sp["is_liquid"])].sort_values("stock_chip_score", ascending=False)
        for _, sr in sub.head(stocks_k).iterrows():
            c_px = float(sr["close"])
            gap_cap = round(c_px * (1.0 + max_gap), 2)
            stop_px = round(c_px * (1.0 + float(st_cfg.get("stock_stop_loss_pct", -0.06))), 2)
            long_rows.append(
                {
                    "題材": tname,
                    "代號": str(sr["stock_id"]),
                    "公司名稱": cfg.stock_name(str(sr["stock_id"])),
                    "今日收盤": round(c_px, 2),
                    f"明日跳空上限 (+{max_gap*100:.1f}%)": gap_cap,
                    "初始硬停損價": stop_px,
                    "個股籌碼分": round(float(sr["stock_chip_score"]), 3),
                    "外資買超(百萬)": round(float(sr["foreign_net_twd"]) / 1e6, 1),
                    "主動投信(百萬)": round(float(sr["active_trust_twd"]) / 1e6, 1),
                    "當沖比(%)": round(float(sr["day_trade_ratio"]) * 100, 1),
                    "ETF事件": str(sr["etf_event_state"]),
                }
            )
    long_df = pd.DataFrame(long_rows)

    # Weakest themes (Short / Avoid candidates)
    short_rows = []
    for _, tr in day_th.tail(2).iterrows():
        tid = str(tr["theme_id"])
        tname = str(tr["theme_name"])
        sids = m.loc[m["theme_id"] == tid, "stock_id"].astype(str).tolist()
        sub = day_sp[(day_sp["stock_id"].isin(sids)) & (day_sp["is_liquid"])].sort_values("stock_chip_score", ascending=True)
        for _, sr in sub.head(2).iterrows():
            c_px = float(sr["close"])
            short_rows.append(
                {
                    "弱勢題材": tname,
                    "代號": str(sr["stock_id"]),
                    "公司名稱": cfg.stock_name(str(sr["stock_id"])),
                    "今日收盤": round(c_px, 2),
                    "個股籌碼分": round(float(sr["stock_chip_score"]), 3),
                    "外資買超(百萬)": round(float(sr["foreign_net_twd"]) / 1e6, 1),
                    "融資變化(張)": round(float(sr["margin_net_chg_shares"]) / 1000.0, 0),
                    "ETF事件": str(sr["etf_event_state"]),
                }
            )
    short_df = pd.DataFrame(short_rows)

    # Emerging dynamic clusters
    emerging_df = pd.DataFrame()
    if dynamic_clusters is not None and not dynamic_clusters.empty:
        dc = dynamic_clusters.copy()
        dc["trade_date"] = pd.to_datetime(dc["trade_date"]).dt.date
        latest_dc_date = max(d for d in dc["trade_date"].unique() if d <= target_date)
        emerging_df = detect_emerging_clusters(dc[dc["trade_date"] == latest_dc_date], curated_constituents)

    # Regime summary
    regime_name = str(reg_row["regime"]) if reg_row is not None else "NEUTRAL"
    alloc = st_cfg.get("regime_allocations", {}).get(regime_name, {"long_exposure": 0.75, "hedge_exposure": 0.15})

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = cfg.reports_dir / f"daily_{target_date.isoformat()}.md"
    html_path = cfg.reports_dir / f"daily_{target_date.isoformat()}.html"

    def _df_to_md(df: pd.DataFrame) -> str:
        if df.empty:
            return "_（今日無符合條件資料）_"
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    theme_tbl = day_th[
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
    theme_tbl.columns = ["名次", "題材名稱", "綜合評分", "現貨籌碼Z", "散戶風險Z", "ETF動能Z", "結算調整Z", "籌碼廣度", "均當沖比", "ETF事件"]
    for c in ["綜合評分", "現貨籌碼Z", "散戶風險Z", "ETF動能Z", "結算調整Z"]:
        theme_tbl[c] = theme_tbl[c].round(2)
    theme_tbl["籌碼廣度"] = (theme_tbl["籌碼廣度"] * 100).round(1).astype(str) + "%"
    theme_tbl["均當沖比"] = (theme_tbl["均當沖比"] * 100).round(1).astype(str) + "%"

    md_lines = [
        f"# 台股盤後題材籌碼輪動決策報告 — {target_date.isoformat()}",
        "",
        f"> **資料模式**：`{data_mode}` ｜ **大盤狀態（Regime）**：`{regime_name}` ｜ **建議多方總曝險**：`{alloc['long_exposure']*100:.0f}%` ｜ **建議空方／台指期避險**：`{alloc['hedge_exposure']*100:.0f}%`",
        "",
        "## 1. 外資期現貨與三結算日雷達",
    ]
    if reg_row is not None:
        md_lines.extend(
            [
                f"- **外資台指期淨未平倉**：`{reg_row['foreign_oi_net']:,.0f}` 口（3日變動 `{reg_row['foreign_oi_chg_3d']:+,.0f}` 口，60日 Z-score `{reg_row['foreign_oi_z']:+.2f}`）",
                f"- **散戶小台多空比**：`{reg_row['retail_mtx_long_short_ratio']:+.2f}` ｜ **期現貨背離分數**：`{reg_row['divergence_score']:+.2f}`",
                f"- **結算日倒數**：週選 `T-{int(reg_row['days_to_weekly_expiry'])}` ｜ 台指期月結算 `T-{int(reg_row['days_to_monthly_expiry'])}` ｜ 富台指 `T-{int(reg_row['days_to_ftse_expiry'])}`",
                f"- **風格切換建議**：`{'結算偏空壓盤警戒：降權值、轉中小型/OTC題材' if reg_row['hw_style_tilt'] < -0.15 else '正常／順勢格局'}`",
            ]
        )

    md_lines.extend(
        [
            "",
            "## 2. 隔日多方強勢題材操作清單（含跳空上限防呆）",
            f"若隔日開盤價高於「跳空上限（`+{max_gap*100:.1f}%`）」或漲停鎖死，依規則**放棄追高**避免替隔日沖抬轎：",
            "",
            _df_to_md(long_df),
            "",
            "## 3. 弱勢題材避開／空方平衡候選",
            "",
            _df_to_md(short_df),
            "",
            "## 4. 全題材籌碼趨勢綜合排行",
            "",
            _df_to_md(theme_tbl),
            "",
            "## 5. 動態聚類引擎偵測之新興／共動族群",
            "",
            _df_to_md(emerging_df.head(6)) if not emerging_df.empty else "_（尚無動態聚類結果）_",
            "",
        ]
    )
    md_text = "\n".join(md_lines)
    md_path.write_text(md_text, encoding="utf-8")

    # Standalone clean HTML report
    html_text = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<title>台股盤後題材籌碼輪動報告 {target_date.isoformat()}</title>
<style>
  body {{ font-family: "Segoe UI", "Microsoft JhengHei", sans-serif; background: #0f172a; color: #e2e8f0; margin: 28px auto; max-width: 1180px; line-height: 1.6; }}
  h1, h2 {{ color: #38bdf8; border-bottom: 1px solid #334155; padding-bottom: 6px; }}
  .banner {{ background: #1e293b; border-left: 4px solid #38bdf8; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0 24px 0; font-size: 14px; background: #1e293b; }}
  th, td {{ border: 1px solid #334155; padding: 8px 10px; text-align: left; }}
  th {{ background: #0f172a; color: #7dd3fc; }}
  tr:nth-child(even) {{ background: #172033; }}
  code {{ background: #334155; padding: 2px 6px; border-radius: 4px; color: #f8fafc; }}
</style>
</head>
<body>
<h1>台股盤後題材籌碼輪動決策報告 — {target_date.isoformat()}</h1>
<div class="banner">
  <strong>資料模式：</strong><code>{data_mode}</code> &nbsp;|&nbsp;
  <strong>大盤狀態：</strong><code>{regime_name}</code> &nbsp;|&nbsp;
  <strong>建議多方曝險：</strong><code>{alloc['long_exposure']*100:.0f}%</code> &nbsp;|&nbsp;
  <strong>建議空方/期貨避險：</strong><code>{alloc['hedge_exposure']*100:.0f}%</code>
</div>
<h2>1. 隔日多方強勢題材操作清單（含跳空上限防呆）</h2>
{long_df.to_html(index=False) if not long_df.empty else '<p>無符合條件個股</p>'}
<h2>2. 弱勢題材避開／空方平衡候選</h2>
{short_df.to_html(index=False) if not short_df.empty else '<p>無符合條件個股</p>'}
<h2>3. 全題材籌碼趨勢綜合排行</h2>
{theme_tbl.to_html(index=False)}
<h2>4. 動態聚類偵測之新興／共動族群</h2>
{emerging_df.head(6).to_html(index=False) if not emerging_df.empty else '<p>尚無動態聚類結果</p>'}
</body>
</html>
"""
    html_path.write_text(html_text, encoding="utf-8")

    # Also emit mobile-friendly reports/index.html listing recent reports (great for GitHub Pages / mobile viewing)
    html_files = sorted(
        [p.name for p in cfg.reports_dir.glob("daily_*.html")],
        reverse=True,
    )
    items_html = "\n".join(
        f'<li><a href="{fname}">{fname.replace("daily_", "").replace(".html", "")} 盤後題材籌碼決策報告</a></li>'
        for fname in html_files[:30]
    )
    latest_link = html_files[0] if html_files else html_path.name
    index_html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>台股題材籌碼輪動 — 每日盤後報告總覽</title>
<style>
  body {{ font-family: "Segoe UI", "Microsoft JhengHei", sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px auto; max-width: 760px; padding: 0 16px; line-height: 1.7; }}
  h1 {{ color: #38bdf8; font-size: 1.5rem; }}
  .btn {{ display: inline-block; background: #0284c7; color: #fff; text-decoration: none; padding: 12px 20px; border-radius: 8px; font-weight: 600; margin: 12px 0 24px 0; }}
  ul {{ list-style: none; padding: 0; }}
  li {{ background: #1e293b; margin: 8px 0; padding: 12px 16px; border-radius: 8px; border: 1px solid #334155; }}
  a {{ color: #7dd3fc; text-decoration: none; }}
</style>
</head>
<body>
<h1>台股題材籌碼輪動・每日盤後決策報告</h1>
<p>最新更新交易日：<strong>{target_date.isoformat()}</strong>（資料模式：<code>{data_mode}</code>）</p>
<a class="btn" href="{latest_link}">開啟最新盤後報告 ({target_date.isoformat()}) →</a>
<h2>歷史盤後報告（近 30 筆）</h2>
<ul>
{items_html}
</ul>
</body>
</html>
"""
    (cfg.reports_dir / "index.html").write_text(index_html, encoding="utf-8")
    return md_path, html_path
