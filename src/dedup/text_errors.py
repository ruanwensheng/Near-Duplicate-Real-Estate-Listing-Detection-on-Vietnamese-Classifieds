"""
Vì sao chỉ dùng văn bản thì kết quả thấp: phân tích lỗi của Jaccard (văn bản đã chuẩn hoá) trên dev.

Input  : data/pair_features.parquet + labels/pairs.csv (qua classifier.load)
         data/snapshots/*/*.parquet: trường tầng, tòa, mã căn do người đăng điền (qua extract.load_listings)
Process: 1. Ngưỡng Jaccard cho F1 cao nhất trên dev (như compare_methods.py) -> TP, FP, FN, TN
         2. Với mỗi nhóm: Jaccard trung bình, trung vị số ngày giữa 2 lần đăng, và tỷ lệ cặp có từng đặc điểm:
            cùng tài khoản, cùng giá (lệch <= 1%), giá lệch > 5%, cùng diện tích, diện tích lệch > 1%
         3. Tầng, tòa, mã căn tính theo 2 nguồn, để Phần 6 không dùng kết quả của IE:
            - "field": chỉ trường người đăng điền (chưa qua IE)
            - "IE"   : sau IE (trường điền + trích từ mô tả + khoảng tầng), như pair_features
            Mỗi nguồn: tỷ lệ có tầng để so, tầng mâu thuẫn, có tòa để so, có mã căn để so
         4. Hai luật đơn giản, theo từng nguồn:
            - Luật 1: giá lệch > 5%, hoặc diện tích lệch > 1%, hoặc tầng / tòa / mã căn mâu thuẫn -> không trùng
              sửa được bao nhiêu FP, làm hỏng bao nhiêu TP
            - Luật 2: cùng giá và cùng diện tích -> trùng
              sửa được bao nhiêu FN, làm hỏng bao nhiêu TN
Output : stdout + reports/text_errors_dev.csv (các cặp FP, FN kèm đặc trưng, để lấy ví dụ)

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\text_errors.py
"""
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["src/dedup", "src/label", "src/extract"]
from classifier import load                            # noqa: E402
from evaluate import best_threshold                    # noqa: E402
from extract import FIELDS, canonical, load_listings   # noqa: E402
from features import tri                               # noqa: E402

SCORE, SAME, FAR = "jaccard_word", 0.01, 0.05
GROUPS = ["TP", "FP", "FN", "TN"]


# ---------- Input ----------
def dev_predictions() -> tuple[pd.DataFrame, float]:
    d = load().query("split == 'dev'").reset_index(drop=True)
    t = best_threshold(d.label, d[SCORE])
    pred = (d[SCORE] >= t).astype(int)
    d["outcome"] = np.select([(pred == 1) & (d.label == 1), (pred == 1) & (d.label == 0),
                              (pred == 0) & (d.label == 1)], ["TP", "FP", "FN"], "TN")
    return d, t


def field_only(d: pd.DataFrame) -> pd.DataFrame:
    """So tầng, tòa, mã căn chỉ bằng trường người đăng điền: +1 khớp, -1 mâu thuẫn, 0 thiếu."""
    lst = load_listings().set_index("list_id")
    def val(i, f):
        v = lst[FIELDS[f]].get(i)
        return {canonical(f, v)} if pd.notna(v) and str(v).strip() else set()
    return pd.DataFrame({f: [tri(val(a, f), val(b, f)) for a, b in zip(d.id_a, d.id_b)] for f in FIELDS})


# ---------- Process ----------
def traits(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "same account": d.same_seller == 1,
        "same price": d.price_gap <= SAME,
        "price differs > 5%": d.price_gap > FAR,
        "same size": d.size_gap <= SAME,
        "size differs > 1%": d.size_gap > SAME,
    })


def field_traits(f: pd.DataFrame, band: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "floor comparable": (f.floor != 0) | (band != 0),
        "floor conflict": f.floor == -1,
        "block comparable": f.block != 0,
        "unit number comparable": f.unit != 0,
    })


def fixable(d: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Luật 1 (bác bỏ): lệch giá > 5% / lệch diện tích > 1% / mâu thuẫn tầng, tòa, mã căn -> không trùng.
    Luật 2 (cứu): cùng giá và cùng diện tích -> trùng.
    Mỗi luật: số lỗi sửa được (FP / FN) và số dự đoán đúng bị làm hỏng (TP / TN)."""
    reject = (d.price_gap > FAR) | (d.size_gap > SAME) | (f[["floor", "block", "unit"]] == -1).any(axis=1)
    accept = (d.price_gap <= SAME) & (d.size_gap <= SAME)
    count = lambda g, m: f"{(m & (d.outcome == g)).sum()} / {(d.outcome == g).sum()}"
    return pd.DataFrame({"errors fixed": [count("FP", reject), count("FN", accept)],
                         "correct pairs broken": [count("TP", reject), count("TN", accept)]},
                        index=["rule 1: reject on FP side", "rule 2: accept on FN side"])


def by_group(t: pd.DataFrame, d: pd.DataFrame) -> str:
    return (100 * t.groupby(d.outcome).mean().T[GROUPS]).round(0).astype(int).to_string()


# ---------- Output ----------
def main():
    d, t = dev_predictions()
    g = d.groupby("outcome")
    print(f"Ngưỡng Jaccard: {t:.3f}")
    print(pd.DataFrame({"pairs": g.size(), "mean Jaccard": g[SCORE].mean().round(2),
                        "median days apart": g.days_gap.median().round(0)}).reindex(GROUPS).to_string(), "\n")
    print("Tỷ lệ cặp có đặc điểm (%), theo nhóm:")
    print(by_group(traits(d), d), "\n")

    sources = {"field": (field_only(d), pd.Series(0, index=d.index)),
               "IE": (d[["floor", "block", "unit"]], d.floor_band)}
    for name, (f, band) in sources.items():
        print(f"Tầng, tòa, mã căn theo nguồn '{name}' (%):")
        print(by_group(field_traits(f, band), d))
        print("Lỗi sửa được và dự đoán đúng bị làm hỏng:")
        print(fixable(d, f).to_string(), "\n")

    err = d[d.outcome.isin(["FP", "FN"])].sort_values(["outcome", SCORE], ascending=[True, False])
    err[["outcome", "pair_id", "id_a", "id_b", SCORE, "price_gap", "size_gap", "same_seller",
         "days_gap", "floor", "block", "unit"]].round(3).to_csv("reports/text_errors_dev.csv", index=False)


if __name__ == "__main__":
    main()