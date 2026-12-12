"""
So sánh 3 phương pháp văn bản (và baseline Jaccard) trên dev.

Input  : data/pair_features.parquet (features.py)
Process: Mỗi phương pháp dùng riêng điểm số của nó: chọn ngưỡng F1 cao nhất trên dev,
         tính P, R, F1 (CI 95%), AP trên dev
Output : stdout + reports/methods_dev.csv

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\compare_methods.py
"""
import sys

import pandas as pd

sys.path.insert(0, "src/dedup")
from evaluate import best_threshold, evaluate  # noqa: E402

METHODS = ["jaccard_word", "minhash", "tfidf", "embedding"]


# ---------- Input ----------
def load_dev() -> pd.DataFrame:
    f = pd.read_parquet("data/pair_features.parquet")
    return f[f.split == "dev"]


# ---------- Process ----------
def compare(dev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        t = best_threshold(dev.label, dev[m])
        rows.append({"method": m, "threshold": t, **evaluate(dev.label, dev[m] >= t, dev[m])})
    return pd.DataFrame(rows).round(3)


# ---------- Output ----------
def main():
    table = compare(load_dev())
    table.to_csv("reports/methods_dev.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()