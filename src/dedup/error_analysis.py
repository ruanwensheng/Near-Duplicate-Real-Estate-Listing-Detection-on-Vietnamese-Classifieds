"""
Phân tích lỗi của model chính trên dev.

Input  : data/pair_features.parquet, labels/pairs.csv; model + bộ đặc trưng chính lấy từ classifier.py
Process: 1. Xác suất out-of-fold của model chính (XGB-small, text + attr), ngưỡng F1 cao nhất trên dev
         2. Chia cặp thành TP, FP (báo nhầm), FN (bỏ sót), TN
         3. Với mỗi nhóm, tính tỷ lệ cặp có từng đặc điểm: cùng giá, cùng diện tích, cùng người đăng,
            chữ giống (J >= 0.5), chữ khác (J < 0.3), có thông tin tầng so được, giá lệch > 5%
         4. "Không phân biệt được bằng dữ liệu hiện có" = cùng giá + cùng diện tích + chữ giống
Output : stdout: số cặp mỗi nhóm + bảng tỷ lệ đặc điểm theo nhóm
         reports/errors_dev.csv: danh sách cặp FP, FN kèm xác suất và đặc trưng chính, để mở xem lại

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\error_analysis.py
"""
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["src/dedup", "src/label"]
from classifier import FEATURE_SETS, load, models, oof_proba  # noqa: E402
from evaluate import best_threshold                            # noqa: E402
from split import components                                   # noqa: E402

MODEL, FEATURES = "XGB-small", "text + attr"
SAME, FAR = 0.01, 0.05                     # chênh <= 1% coi là bằng nhau; > 5% coi là lệch nhiều


# ---------- Input ----------
def predict_dev() -> pd.DataFrame:
    data = load()
    dev = data[data.split == "dev"].reset_index(drop=True)
    cols = FEATURE_SETS[FEATURES]
    p = oof_proba(models()[MODEL], dev[cols].astype(float), dev.label, components(dev))
    t = best_threshold(dev.label, p)
    return dev.assign(prob=p, pred=(p >= t).astype(int))


# ---------- Process ----------
def outcome(d: pd.DataFrame) -> pd.Series:
    return np.select([(d.pred == 1) & (d.label == 1), (d.pred == 1) & (d.label == 0),
                      (d.pred == 0) & (d.label == 1)], ["TP", "FP", "FN"], "TN")


def traits(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "same price": d.price_gap <= SAME,
        "same size": d.size_gap <= SAME,
        "same seller": d.same_seller == 1,
        "text similar (J >= 0.5)": d.jaccard_word >= 0.5,
        "text different (J < 0.3)": d.jaccard_word < 0.3,
        "floor comparable": (d.floor != 0) | (d.floor_band != 0),
        "price far (> 5%)": d.price_gap > FAR,
        "indistinguishable": (d.price_gap <= SAME) & (d.size_gap <= SAME) & (d.jaccard_word >= 0.5),
    })


# ---------- Output ----------
def main():
    d = predict_dev()
    d["outcome"] = outcome(d)
    table = traits(d).groupby(d.outcome).mean().T[["FP", "TN", "FN", "TP"]]
    print(d.outcome.value_counts().reindex(["TP", "FP", "FN", "TN"]).to_string(), "\n")
    print("Tỷ lệ cặp có đặc điểm (%), theo nhóm:")
    print((100 * table).round(0).astype(int).to_string())

    err = d[d.outcome.isin(["FP", "FN"])].sort_values(["outcome", "prob"], ascending=[True, False])
    err[["outcome", "pair_id", "id_a", "id_b", "prob", "jaccard_word", "embedding",
         "price_gap", "size_gap", "same_seller", "floor", "floor_band"]].round(3) \
        .to_csv("reports/errors_dev.csv", index=False)


if __name__ == "__main__":
    main()