"""
Classifier kết hợp đặc trưng văn bản + thuộc tính, kèm ablation.

Input  : data/pair_features.parquet (features.py), labels/pairs.csv (id tin -> nhóm liên thông)
Process: 1. 4 bộ đặc trưng: text | text + thuộc tính | text + thuộc tính + IE | compact
            (IE = tầng, tòa, mã căn, khoảng tầng trích từ văn bản;
             compact = jaccard_word, embedding, price_gap, size_gap)
         2. 3 model: Logistic Regression (điền thiếu bằng trung vị + cờ thiếu, chuẩn hoá thang đo),
            XGBoost (cây sâu 3) và XGB-small (cây sâu 2, điều chuẩn mạnh hơn để chặn overfit)
         3. Trên dev: cross-validation 5 fold, chia fold theo thành phần liên thông
            -> xác suất out-of-fold -> ngưỡng F1 cao nhất -> P, R, F1 (CI 95%), AP
         4. --split test (chỉ chạy 1 lần): train trên toàn bộ dev, dùng ngưỡng của bước 3, đánh giá test
Output : stdout + reports/classifier_<split>.csv
         reports/classifier_importance.csv: hệ số LR và độ quan trọng XGB (bộ đặc trưng đầy đủ, train trên dev)

Chạy (từ thư mục gốc):
    python -X utf8 src\\dedup\\classifier.py                 (dev)
    python -X utf8 src\\dedup\\classifier.py --split test    (chỉ 1 lần, khi báo cáo kết quả cuối)
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path[:0] = ["src/dedup", "src/label"]
from evaluate import best_threshold, evaluate  # noqa: E402
from split import components                   # noqa: E402

SEED, N_FOLD = 42, 5
TEXT = ["jaccard_word", "minhash", "tfidf", "embedding"]
ATTR = ["price_gap", "size_gap", "rooms", "project", "same_seller", "days_gap"]
IE = ["floor", "block", "unit", "floor_band"]
COMPACT = ["jaccard_word", "embedding", "price_gap", "size_gap"]   # 4 đặc trưng mạnh nhất, ít overfit
FEATURE_SETS = {"text": TEXT, "text + attr": TEXT + ATTR, "text + attr + IE": TEXT + ATTR + IE,
                "compact": COMPACT}


# ---------- Input ----------
def load() -> pd.DataFrame:
    ids = pd.read_csv("labels/pairs.csv").drop_duplicates("pair_id", keep="last")[["pair_id", "id_a", "id_b"]]
    return pd.read_parquet("data/pair_features.parquet").merge(ids, on="pair_id")


# ---------- Process ----------
def models() -> dict:
    return {
        "LR": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                            LogisticRegression(max_iter=1000)),
        "XGB": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=SEED),
        "XGB-small": XGBClassifier(n_estimators=200, max_depth=2, min_child_weight=5, reg_lambda=5,
                                   learning_rate=0.05, subsample=0.8, eval_metric="logloss",
                                   random_state=SEED),             # cây nông hơn, chặn overfit
    }


def oof_proba(model, X, y, groups) -> np.ndarray:
    """Xác suất out-of-fold: mỗi cặp được dự đoán bởi model chưa thấy nhóm liên thông của nó."""
    p = np.zeros(len(y))
    for tr, te in GroupKFold(N_FOLD).split(X, y, groups):
        p[te] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
    return p


def importance(dev: pd.DataFrame) -> pd.DataFrame:
    cols = FEATURE_SETS["text + attr + IE"]
    X, y = dev[cols].astype(float), dev.label
    lr, xgb = models()["LR"].fit(X, y), models()["XGB"].fit(X, y)
    names = lr[0].get_feature_names_out(cols)
    coef = pd.Series(lr[-1].coef_[0], index=names).reindex(cols)
    return pd.DataFrame({"LR_coef": coef, "XGB_importance": xgb.feature_importances_}, index=cols).round(3)


# ---------- Output ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    args = ap.parse_args()

    data = load()
    dev = data[data.split == "dev"].reset_index(drop=True)
    ev = data[data.split == args.split].reset_index(drop=True)
    groups = components(dev)

    t = best_threshold(dev.label, dev.jaccard_word)                       # baseline để so
    rows = [{"model": "baseline", "features": "jaccard_word", "threshold": t,
             **evaluate(ev.label, ev.jaccard_word >= t, ev.jaccard_word)}]
    for fname, cols in FEATURE_SETS.items():
        X, Xe = dev[cols].astype(float), ev[cols].astype(float)
        for mname, model in models().items():
            p = oof_proba(model, X, dev.label, groups)
            t = best_threshold(dev.label, p)
            if args.split == "test":
                p = clone(model).fit(X, dev.label).predict_proba(Xe)[:, 1]
            rows.append({"model": mname, "features": fname, "threshold": t,
                         **evaluate(ev.label, p >= t, p)})

    table = pd.DataFrame(rows).round(3)
    table.to_csv(f"reports/classifier_{args.split}.csv", index=False)
    print(table.to_string(index=False))
    if args.split == "dev":
        imp = importance(dev)
        imp.to_csv("reports/classifier_importance.csv")
        print(f"\n{imp.to_string()}")


if __name__ == "__main__":
    main()