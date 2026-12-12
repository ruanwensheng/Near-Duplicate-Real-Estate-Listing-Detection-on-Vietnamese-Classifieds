@echo off
rem Chạy các bước sau crawl để dashboard có dữ liệu mới hằng ngày.
rem Input : data/snapshots (crawl.py), labels/ (đã chốt)
rem Process: normalize -> extract -> build_index (chỉ tính embedding tin mới) -> score_all -> cluster -> dashboard_data
rem Output : data/*.parquet, models/, reports/dash_*.csv; log ở logs\pipeline.log; dừng ngay ở bước lỗi đầu tiên

setlocal enabledelayedexpansion
cd /d E:\DM_2026.1
call C:\Users\Ruanw\anaconda3\Scripts\activate.bat wm
set PYTHONUTF8=1
set HF_HOME=E:\hf_cache
if not exist logs mkdir logs

for %%s in (dedup\normalize extract\extract dedup\build_index dedup\score_all dedup\cluster dedup\dashboard_data) do (
    echo [!date! !time!] %%s >> logs\pipeline.log
    python -X utf8 src\%%s.py >> logs\pipeline.log 2>&1
    if errorlevel 1 (
        echo [!date! !time!] LOI o buoc %%s >> logs\pipeline.log
        exit /b 1
    )
)
echo [!date! !time!] xong >> logs\pipeline.log