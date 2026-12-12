"""
Chấm điểm mọi cặp ứng viên trên toàn bộ tin bằng model chính.

Input  : data/snapshots/*/*.parquet, data/normalized.parquet (normalize.py),
         data/pair_features.parquet + labels/pairs.csv (để train model, qua classifier.py)
Process: 1. Sinh cặp ứng viên trên toàn bộ tin bằng đúng hàm blocking của make_pairs.py
            (cùng khu vực, quận, số phòng ngủ; diện tích lệch <= 3 m²; giá lệch <= 15%)
         2. Tính đặc trưng bằng đúng hàm của features.py
         3. Model chính (XGB-small, text + attr): ngưỡng lấy từ out-of-fold trên dev như classifier.py,
            rồi train lại trên toàn bộ dev và chấm xác suất cho mọi cặp ứng viên
Output : data/all_pair_features.parquet: đặc trưng mọi cặp (lưu lại, lần chạy sau đọc lại, không tính embedding lại)
         data/scored_pairs.parquet: id_a, id_b, các đặc trưng, proba, dup (1 nếu proba >= ngưỡng)

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\score_all.py
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.base import clone

sys.path[:0] = ["src/dedup", "src/extract", "src/label"]
from classifier import FEATURE_SETS, load, models, oof_proba  # noqa: E402
from evaluate import best_threshold                            # noqa: E402
from features import attr_features, text_features              # noqa: E402
from make_pairs import blocked_pairs                           # noqa: E402
from split import components                                   # noqa: E402

MODEL, FEATURES = "XGB-small", "text + attr"
FEATS, OUT = Path("data/all_pair_features.parquet"), "data/scored_pairs.parquet"


# ---------- Input ----------
def load_listings() -> pd.DataFrame:
    return duckdb.connect().sql("""
        SELECT * EXCLUDE (rn) FROM (
            SELECT list_id, region_v2, area_v2, subject, body, price, size, rooms, projectid,
                   pty_project_name, floornumber, block, unitnumber, seller_hash, orig_list_time,
                   row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true))
        WHERE rn = 1 AND size > 0 AND price > 0
    """).df().set_index("list_id")


# ---------- Process ----------
def candidates(attrs: pd.DataFrame) -> pd.DataFrame:
    df = attrs.reset_index().assign(rooms=attrs.rooms.fillna(-1).to_numpy())   # như make_pairs
    return blocked_pairs(df).reset_index(drop=True)


def features() -> pd.DataFrame:
    if FEATS.exists():
        return pd.read_parquet(FEATS)
    attrs = load_listings()
    norm = pd.read_parquet("data/normalized.parquet").set_index("list_id")
    pairs = candidates(attrs)
    out = pd.concat([pairs, text_features(pairs, norm), attr_features(pairs, attrs)], axis=1)
    feat = out.columns[2:]
    out[feat] = out[feat].apply(pd.to_numeric, errors="coerce").astype(float)   # pd.NA -> NaN
    out.to_parquet(FEATS, index=False)
    return out


def train():
    dev = load().query("split == 'dev'").reset_index(drop=True)
    cols, model = FEATURE_SETS[FEATURES], models()[MODEL]
    X, y = dev[cols].astype(float), dev.label
    t = best_threshold(y, oof_proba(model, X, y, components(dev)))
    return clone(model).fit(X, y), t, cols


# ---------- Output ----------
def main():
    out = features()
    model, t, cols = train()
    out["proba"] = model.predict_proba(out[cols])[:, 1]
    out["dup"] = (out.proba >= t).astype(int)
    out.to_parquet(OUT, index=False)

    hit = out[out.dup == 1]
    n = len(set(out.id_a) | set(out.id_b))
    print(f"{n} tin có ứng viên -> {len(out)} cặp ứng viên -> {len(hit)} cặp trùng "
          f"(ngưỡng {t:.3f}), liên quan {len(set(hit.id_a) | set(hit.id_b))} tin -> {OUT}")


if __name__ == "__main__":
    main()