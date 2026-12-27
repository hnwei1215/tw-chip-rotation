# 啟動 Streamlit 5 分頁看板並開放同區網（同 Wi-Fi）手機連線
param(
    [string]$ProjectRoot = "C:\Users\user\.gemini\antigravity\scratch\tw-chip-rotation",
    [int]$Port = 8501
)

Set-Location $ProjectRoot
$IP = (ipconfig | Select-String "IPv4" | Select-Object -First 1).ToString().Split(":")[-1].Trim()
Write-Host "Starting Streamlit Dashboard on LAN..."
Write-Host "  PC URL    : http://127.0.0.1:$Port"
Write-Host "  Phone URL : http://${IP}:$Port  (Same Wi-Fi)"
& (Join-Path $ProjectRoot ".venv\Scripts\streamlit.exe") run app/streamlit_app.py --server.port $Port --server.address 0.0.0.0 --server.headless true
