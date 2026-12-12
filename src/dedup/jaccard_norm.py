"""
Đo hiệu quả chuẩn hoá: Jaccard trên văn bản gốc vs đã chuẩn hoá vs đã bỏ template vs bỏ dấu.

Input  : labels/pairs.csv, labels/split.csv, labels/candidates.csv (Jaccard gốc),
         data/normalized.parquet (từ normalize.py)
Process: 1. Jaccard trên word bigram (cùng cách với make_pairs.py) cho text_all, text, text_ascii
         2. Với mỗi phiên bản: chọn ngưỡng trên dev, đánh giá trên dev
Output : stdout + reports/jaccard_norm_dev.csv: ngưỡng, P, R, F1 (CI 95%), AP cho 4 phiên bản

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\jaccard_norm.py
"""
import re
import sys

import pandas as pd

sys.path.insert(0, "src/dedup")
from evaluate import best_threshold, evaluate  # noqa: E402


# ---------- Input ----------
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = (pd.read_csv("labels/pairs.csv").drop_duplicates("pair_id", keep="last")
             .merge(pd.read_csv("labels/split.csv"), on="pair_id")
             .merge(pd.read_csv("labels/candidates.csv")[["pair_id", "jaccard"]], on="pair_id"))
    norm = pd.read_parquet("data/normalized.parquet").set_index("list_id")
    return pairs[pairs.label != -1].reset_index(drop=True), norm


# ---------- Process ----------
def shingles(text: str) -> set:
    words = re.findall(r"\w+", text or "")
    return {" ".join(words[i:i + 2]) for i in range(len(words) - 1)} or set(words)


def jaccard(a: str, b: str) -> float:
    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


# ---------- Output ----------
def main():
    pairs, norm = load()
    scores = {"raw (candidates.csv)": pairs.jaccard}
    for col in ["text_all", "text", "text_ascii"]:
        a, b = norm[col].reindex(pairs.id_a), norm[col].reindex(pairs.id_b)
        scores[f"normalized: {col}"] = pd.Series([jaccard(x, y) for x, y in zip(a, b)])

    dev = pairs.split == "dev"
    rows = []
    for name, s in scores.items():
        t = best_threshold(pairs.label[dev], s[dev])
        rows.append({"version": name, "threshold": t,
                     **evaluate(pairs.label[dev], s[dev] >= t, s[dev])})
    table = pd.DataFrame(rows).round(3)
    table.to_csv("reports/jaccard_norm_dev.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()