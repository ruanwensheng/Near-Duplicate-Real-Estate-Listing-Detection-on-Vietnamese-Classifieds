"""
Tính đặc trưng cho từng cặp đã gán nhãn.

Input  : labels/pairs.csv, labels/split.csv, data/normalized.parquet (normalize.py),
         data/snapshots/*/*.parquet, model intfloat/multilingual-e5-base
Process: Văn bản (3 phương pháp, cùng thang 0-1):
           jaccard_word : Jaccard word bigram trên text_ascii (baseline)
           minhash      : MinHash 128 hàm băm trên char 5-gram của text_ascii (ước lượng Jaccard)
           tfidf        : cosine TF-IDF char 3-5 gram; IDF học trên toàn bộ tin (không dùng nhãn)
           embedding    : cosine embedding e5 trên text (có dấu)
         Thuộc tính:
           price_gap, size_gap : |a - b| / max(a, b)
           rooms, project, floor, block, unit : +1 khớp / -1 mâu thuẫn / 0 thiếu
           floor_band : so khoảng tầng (thấp/trung/cao với nhau; 3x với 3x hoặc tầng 30-39),
                        +1 khớp / -1 mâu thuẫn / 0 không so được
           same_seller : 1 / 0;  days_gap : số ngày giữa 2 lần đăng đầu tiên
Output : data/pair_features.parquet: pair_id, split, label + các đặc trưng trên

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\features.py
"""
import re
import sys
import zlib

import duckdb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path[:0] = ["src/dedup", "src/extract"]
from extract import extract            # noqa: E402
from jaccard_norm import jaccard       # noqa: E402

N_HASH, PRIME, SEED = 128, 2_147_483_647, 42
MODEL = "intfloat/multilingual-e5-base"


# ---------- Input ----------
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pairs = (pd.read_csv("labels/pairs.csv").drop_duplicates("pair_id", keep="last")
             .merge(pd.read_csv("labels/split.csv"), on="pair_id"))
    pairs = pairs[pairs.label != -1].reset_index(drop=True)
    norm = pd.read_parquet("data/normalized.parquet").set_index("list_id")
    con = duckdb.connect()
    con.register("ids", pd.DataFrame({"list_id": list(set(pairs.id_a) | set(pairs.id_b))}))
    attrs = con.sql("""
        SELECT list_id, subject, body, price, size, rooms, projectid, pty_project_name,
               floornumber, block, unitnumber, seller_hash, orig_list_time FROM (
            SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true)
            WHERE list_id IN (SELECT list_id FROM ids))
        WHERE rn = 1
    """).df().set_index("list_id")
    return pairs, norm, attrs


# ---------- Process: văn bản ----------
def minhash(texts: pd.Series) -> dict:
    rng = np.random.default_rng(SEED)
    a, b = rng.integers(1, PRIME, N_HASH), rng.integers(0, PRIME, N_HASH)
    sigs = {}
    for i, t in texts.items():
        t = re.sub(r"\s+", " ", t or "")
        h = np.array([zlib.crc32(t[k:k + 5].encode()) % PRIME for k in range(max(len(t) - 4, 1))])
        sigs[i] = ((a[:, None] * h[None, :] + b[:, None]) % PRIME).min(axis=1)
    return sigs


def text_features(pairs, norm) -> pd.DataFrame:
    ids = sorted(set(pairs.id_a) | set(pairs.id_b))
    asc, txt = norm.text_ascii.reindex(ids).fillna(""), norm.text.reindex(ids).fillna("")

    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    tfidf.fit(norm.text_ascii.fillna(""))
    tv = dict(zip(ids, tfidf.transform(asc)))

    emb = SentenceTransformer(MODEL).encode(["query: " + t for t in txt], batch_size=32,
                                            normalize_embeddings=True, show_progress_bar=True)
    ev = dict(zip(ids, emb))
    sig = minhash(asc)

    return pd.DataFrame({
        "jaccard_word": [jaccard(asc[x], asc[y]) for x, y in zip(pairs.id_a, pairs.id_b)],
        "minhash": [(sig[x] == sig[y]).mean() for x, y in zip(pairs.id_a, pairs.id_b)],
        "tfidf": [tv[x].multiply(tv[y]).sum() for x, y in zip(pairs.id_a, pairs.id_b)],
        "embedding": [float(ev[x] @ ev[y]) for x, y in zip(pairs.id_a, pairs.id_b)],
    })


# ---------- Process: thuộc tính ----------
def gap(x, y) -> float:
    return abs(x - y) / max(x, y) if pd.notna(x) and pd.notna(y) and max(x, y) > 0 else np.nan


def tri(x, y) -> int:
    """+1 khớp, -1 mâu thuẫn, 0 thiếu. x, y là giá trị đơn hoặc tập."""
    x = x if isinstance(x, set) else ({x} if pd.notna(x) else set())
    y = y if isinstance(y, set) else ({y} if pd.notna(y) else set())
    return 0 if not x or not y else (1 if x & y else -1)


def band_tri(ea: dict, eb: dict) -> int:
    """So khoảng tầng. Thấp/trung/cao không so với số tầng vì không biết tòa cao bao nhiêu."""
    def parts(e):
        qual = {b for b in e["band"] if not b.endswith("x")}
        dec = {int(b[0]) for b in e["band"] if b.endswith("x")}
        return qual, dec, {int(f) // 10 for f in e["floor"]}
    qa, da, fa = parts(ea)
    qb, db, fb = parts(eb)
    votes = []
    if qa and qb:
        votes.append(bool(qa & qb))
    if (da or db) and (da | fa) and (db | fb):
        votes.append(bool((da | fa) & (db | fb)))
    return 0 if not votes else (1 if any(votes) else -1)


def attr_features(pairs, attrs) -> pd.DataFrame:
    ext = {i: extract(attrs.loc[i]) for i in attrs.index}
    rows = []
    for x, y in zip(pairs.id_a, pairs.id_b):
        a, b = attrs.loc[x], attrs.loc[y]
        proj_a = a.projectid if pd.notna(a.projectid) else a.pty_project_name
        proj_b = b.projectid if pd.notna(b.projectid) else b.pty_project_name
        rows.append({
            "price_gap": gap(a.price, b.price), "size_gap": gap(a["size"], b["size"]),
            "rooms": tri(a.rooms, b.rooms), "project": tri(proj_a, proj_b),
            **{f: tri(ext[x][f], ext[y][f]) for f in ["floor", "block", "unit"]},
            "floor_band": band_tri(ext[x], ext[y]),
            "same_seller": int(a.seller_hash == b.seller_hash),
            "days_gap": abs(a.orig_list_time - b.orig_list_time) / 86_400_000,
        })
    return pd.DataFrame(rows)


# ---------- Output ----------
def main():
    pairs, norm, attrs = load()
    out = pd.concat([pairs[["pair_id", "split", "label"]],
                     text_features(pairs, norm), attr_features(pairs, attrs)], axis=1)
    out.to_parquet("data/pair_features.parquet", index=False)
    print(f"{len(out)} pairs x {out.shape[1] - 3} features -> data/pair_features.parquet")


if __name__ == "__main__":
    main()