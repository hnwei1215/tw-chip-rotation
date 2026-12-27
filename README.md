# 台股題材籌碼趨勢・外資期現貨結算・ETF換股輪動系統 (`tw-chip-rotation`)

整合歷史量化回測驗證引擎（2021–2026）與每日盤後互動決策看板／自動化報告的台股題材籌碼系統。

## 核心模組
1. **雙軌題材引擎**：顯性概念股庫（`config/themes_curated.yaml`，支援多標籤與生效起始日防前視偏差）＋ 60 日滾動超額報酬相關性聚類（自動偵測未命名新興資金聚集族群）。
2. **四大籌碼與事件因子**：
   - 現貨三大法人籌碼強度、3日/10日趨勢斜率、題材廣度與集保 400/1000 張大戶週變化。
   - 融資散戶背離、借券賣出回補與當沖過熱扣分。
   - 外資期現貨未平倉與三結算日（週選／台指期月結算／富台指）Regime Switch、權值 vs. 中小型風格切換與期現貨背離偵測。
   - 投信主動 vs. 被動買盤拆解、ETF 換股視窗與生效日防反轉警戒、季底作帳與主題 ETF 資金溫度計。
3. **雙軌評分與動態多空回測**：Track A（可解釋多因子 Baseline）對照 Track B（Walk-Forward LightGBM＋Ridge 樣本外比對）；結合強勢題材選股多方核心 ＋ 動態台指期／弱勢題材空方避險、隔日跳空濾網（Gap Filter）與籌碼反轉／ATR 移動停利／固定停損雙重出場。

## 快速上手（Windows PowerShell）

```powershell
# 1. 使用離線校準資料跑完整 2021-2026 回測、消融實驗與盤後報告
.\.venv\Scripts\python.exe -m tw_chip_rotation.cli run-all --mode synthetic

# 2. 切換至真實台股公開資料（每日盤後 TWSE/TPEX/TAIFEX/TDCC/ETF）
.\.venv\Scripts\python.exe -m tw_chip_rotation.cli run-all --mode live

# 3. 使用 FinMind API 回補歷史資料（可選設環境變數 $env:FINMIND_TOKEN="..."）
.\.venv\Scripts\python.exe -m tw_chip_rotation.cli sync --mode finmind --start-date 2021-01-04 --end-date 2026-12-25
.\.venv\Scripts\python.exe -m tw_chip_rotation.cli run-all

# 4. 啟動 Streamlit 5 分頁互動儀表板
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py

# 5. 執行自動化測試套件
.\.venv\Scripts\pytest.exe -v
```
