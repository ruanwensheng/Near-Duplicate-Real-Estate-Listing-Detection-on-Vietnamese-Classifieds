"""
Chấm điểm mọi cặp ứng viên trên toàn bộ tin bằng index đã lưu (chạy sau build_index.py).

Input  : data/snapshots/*/*.parquet, data/normalized.parquet (normalize.py),
         models/dedup_index.joblib + data/embeddings.parquet (build_index.py)
Process: 1. Sinh cặp ứng viên trên toàn bộ tin bằng đúng hàm blocking của make_pairs.py
            (cùng khu vực, quận, số phòng ngủ; diện tích lệch <= 3 m²; giá lệch <= 15%)
         2. Đặc trưng như features.py: Jaccard, MinHash, TF-IDF (vectorizer đã lưu),
            embedding (đọc từ embeddings.parquet, không tính lại) + thuộc tính (attr_features)
         3. Chấm bằng model đã lưu; dup = 1 nếu proba >= ngưỡng
Output : data/scored_pairs.parquet: id_a, id_b, các đặc trưng, proba, dup

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\score_all.py
"""
import sys

import duckdb
import joblib
import pandas as pd

sys.path[:0] = ["src/dedup", "src/extract", "src/label"]
from features import attr_features, minhash  # noqa: E402
from jaccard_norm import jaccard             # noqa: E402
from make_pairs import blocked_pairs         # noqa: E402

INDEX, EMB, OUT = "models/dedup_index.joblib", "data/embeddings.parquet", "data/scored_pairs.parquet"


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


def text_features(pairs: pd.DataFrame, norm: pd.DataFrame, tfidf, emb: dict) -> pd.DataFrame:
    ids = sorted(set(pairs.id_a) | set(pairs.id_b))
    asc = norm.text_ascii.reindex(ids).fillna("")
    tv, sig = dict(zip(ids, tfidf.transform(asc))), minhash(asc)
    a, b = pairs.id_a, pairs.id_b
    return pd.DataFrame({
        "jaccard_word": [jaccard(asc[x], asc[y]) for x, y in zip(a, b)],
        "minhash": [(sig[x] == sig[y]).mean() for x, y in zip(a, b)],
        "tfidf": [tv[x].multiply(tv[y]).sum() for x, y in zip(a, b)],
        "embedding": [float(emb[x] @ emb[y]) for x, y in zip(a, b)],
    })


# ---------- Output ----------
def main():
    idx = joblib.load(INDEX)
    attrs = load_listings()
    norm = pd.read_parquet("data/normalized.parquet").set_index("list_id")
    e = pd.read_parquet(EMB)
    pairs = candidates(attrs)
    out = pd.concat([pairs, text_features(pairs, norm, idx["tfidf"], dict(zip(e.list_id, e.emb))),
                     attr_features(pairs, attrs)], axis=1)
    feat = out.columns[2:]
    out[feat] = out[feat].apply(pd.to_numeric, errors="coerce").astype(float)   # pd.NA -> NaN

    out["proba"] = idx["model"].predict_proba(out[idx["cols"]])[:, 1]
    out["dup"] = (out.proba >= idx["threshold"]).astype(int)
    out.to_parquet(OUT, index=False)

    hit = out[out.dup == 1]
    n = len(set(out.id_a) | set(out.id_b))
    print(f"{n} tin có ứng viên -> {len(out)} cặp ứng viên -> {len(hit)} cặp trùng "
          f"(ngưỡng {idx['threshold']:.3f}), liên quan {len(set(hit.id_a) | set(hit.id_b))} tin -> {OUT}")


if __name__ == "__main__":
    main()