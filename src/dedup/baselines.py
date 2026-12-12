"""
3 baseline phát hiện tin trùng trên tập cặp đã gán nhãn.

Input  : labels/pairs.csv, labels/candidates.csv (cột jaccard), labels/split.csv,
         data/snapshots/*/*.parquet
Process: Bỏ cặp "không chắc". 
            Với mỗi cặp, sẽ áp dụng các phương pháp sau
         1. md5(body)      : cặp trùng khi mô tả giống hệt (viết thường, bỏ khoảng trắng 2 đầu)
         2. GROUP BY       : cặp trùng khi cùng dự án, diện tích, giá, số phòng ngủ (bằng tuyệt đối);
                             thiếu 1 trong 4 trường -> không trùng 
         3. Ngưỡng Jaccard : cặp trùng khi Jaccard >= t; t chọn trên dev (F1 cao nhất) (có thể coi đây cũng là 1 bước training để chọn tham số)

         
Output : stdout + reports/baselines_<split>.csv: P, R, F1 (CI 95%), AP, ngưỡng

Chạy (từ thư mục gốc):
    python -X utf8 src\\dedup\\baselines.py                 (chạy trên tập data dev)
    python -X utf8 src\\dedup\\baselines.py --split test    (chỉ 1 lần, khi báo cáo kết quả cuối)
"""
import argparse
import hashlib
import sys

import duckdb
import pandas as pd

sys.path.insert(0, "src/dedup")
from evaluate import best_threshold, evaluate  # noqa: E402

ATTR = ["pty_project_name", "size", "price", "rooms"]


# ---------- Input ----------
def load_pairs() -> pd.DataFrame:
    pairs = pd.read_csv("labels/pairs.csv").drop_duplicates("pair_id", keep="last")
    jac = pd.read_csv("labels/candidates.csv")[["pair_id", "jaccard"]]
    split = pd.read_csv("labels/split.csv")
    d = pairs.merge(jac, on="pair_id").merge(split, on="pair_id")
    return d[d.label != -1].reset_index(drop=True)


def load_listings(ids) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("ids", pd.DataFrame({"list_id": list(ids)}))
    return con.sql(f"""
        SELECT list_id, body, {", ".join(ATTR)} FROM (
            SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true)
            WHERE list_id IN (SELECT list_id FROM ids))
        WHERE rn = 1
    """).df().set_index("list_id")


# ---------- Process ----------
def md5(s: pd.Series) -> pd.Series:
    return s.fillna("").str.strip().str.lower().map(lambda t: hashlib.md5(t.encode()).hexdigest())


def predict(d: pd.DataFrame, listings: pd.DataFrame, t: float) -> dict:
    a = listings.reindex(d.id_a).reset_index(drop=True)
    b = listings.reindex(d.id_b).reset_index(drop=True)
    return {
        "md5(body)": (md5(a.body) == md5(b.body)) & a.body.notna(),
        "GROUP BY attributes": a[ATTR].eq(b[ATTR]).fillna(False).all(axis=1),
        f"Jaccard >= {t:.2f}": d.jaccard >= t,
    }


# ---------- Output ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    args = ap.parse_args()
    # 0
    pairs = load_pairs()   #type df, load 495 pairs, skip 5 unsure, columns: pair_id, id_a, id_b, label, jaccard, split
    
    listings = load_listings(set(pairs.id_a) | set(pairs.id_b))
    
    dev = pairs[pairs.split == "dev"]  # df 245 rows


    t = best_threshold(dev.label, dev.jaccard)

    ev = pairs[pairs.split == args.split].reset_index(drop=True)
    rows = []
    for name, pred in predict(ev, listings, t).items():
        score = ev.jaccard if name.startswith("Jaccard") else None
        rows.append({"method": name, **evaluate(ev.label, pred, score)})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(f"reports/baselines_{args.split}.csv", index=False)
    print(f"split = {args.split}: {len(ev)} pairs, {int(ev.label.sum())} duplicates")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()