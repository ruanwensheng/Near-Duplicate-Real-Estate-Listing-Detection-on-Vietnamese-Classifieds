import argparse
import re

import duckdb
import pandas as pd

SEED = 42
REGION = {12000: "Hanoi", 13000: "HCMC"}
LABEL = {1: "Duplicate", 0: "Not duplicate", -1: "Unsure"}
STRATUM = {"high": "High", "mid": "Middle", "low": "Low"}


def tex(s) -> str:
    """Escape ký tự đặc biệt của LaTeX."""
    if s is None or (isinstance(s, float) and pd.isna(s)) or s is pd.NA:
        return "--"
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def short_title(s: str, n_words: int = 6) -> str:
    words = re.sub(r"\s+", " ", str(s or "")).strip().split(" ")
    return " ".join(words[:n_words]) + (" ..." if len(words) > n_words else "")


# ---------------- Table B1 ----------------
def snapshot_samples(date: str) -> pd.DataFrame:
    con = duckdb.connect()
    con.sql(f"""
        CREATE VIEW day AS
        SELECT * FROM read_parquet('data/snapshots/*/*.parquet',
                                   hive_partitioning = true, union_by_name = true)
        WHERE CAST(crawl_date AS DATE) = DATE '{date}'
    """)
    rules = [
        "region_v2 = 12000 AND pty_project_name IS NOT NULL AND floornumber IS NOT NULL",
        "region_v2 = 13000 AND pty_project_name IS NOT NULL AND floornumber IS NULL",
        "pty_project_name IS NULL AND floornumber IS NULL",
    ]
    parts = []
    for rule in rules:
        parts.append(con.sql(f"""
            SELECT list_id, region_v2, subject, price, size, rooms,
                   pty_project_name, floornumber, seller_hash
            FROM day
            WHERE {rule} AND price > 0 AND size > 0
            ORDER BY hash(list_id)          -- thứ tự giả ngẫu nhiên nhưng cố định
            LIMIT 1
        """).df())
    return pd.concat(parts, ignore_index=True)


def print_b1(df: pd.DataFrame):
    print("=== Table B1: sample rows of the snapshot ===")
    show = pd.DataFrame({
        "Listing id": df.list_id,
        "Region": df.region_v2.map(REGION),
        "Title (start)": df.subject.map(short_title),
        "Price (bn VND)": (df.price / 1e9).map(lambda v: f"{v:.2f}"),
        "Area (m2)": df["size"].map(lambda v: f"{v:g}"),
        "BR": df.rooms.astype("Int64"),
        "Project": df.pty_project_name.fillna("--"),
        "Floor": df.floornumber.astype("Int64").astype("string").fillna("--"),
        "Seller": df.seller_hash.str[:6],
    })
    print(show.to_string(index=False))
    print("\n--- LaTeX rows (thay 3 dòng \\fillme trong Table B1) ---")
    for r in show.itertuples(index=False):
        cells = [tex(x) for x in r]
        print("    " + " & ".join(cells) + r" \\")


# ---------------- Table B2 ----------------
def pair_samples() -> pd.DataFrame:
    cand = pd.read_csv("labels/candidates.csv")
    lab = pd.read_csv("labels/pairs.csv").drop_duplicates("pair_id", keep="last")
    df = cand.merge(lab[["pair_id", "label", "note"]], on="pair_id")
    df = df[df.note.fillna("") != "missing listing"]

    def pick(stratum, prefer_labels):
        g = df[df.stratum == stratum]
        for lb in prefer_labels:
            h = g[g.label == lb]
            if len(h):
                return h.sample(1, random_state=SEED)
        return g.sample(1, random_state=SEED)

    return pd.concat([pick("high", [1]), pick("mid", [1, 0]), pick("low", [1, 0])],
                     ignore_index=True)


def print_b2(df: pd.DataFrame):
    print("\n=== Table B2: sample rows of the labeled pair set ===")
    show = pd.DataFrame({
        "Pair id": df.pair_id,
        "Stratum": df.stratum.map(STRATUM),
        "Word Jaccard": df.jaccard.map(lambda v: f"{v:.2f}"),
        "Label": df.label.map(LABEL),
        "Note": df.note.fillna("--"),
        "Listing a": df.id_a,
        "Listing b": df.id_b,
    })
    print(show.to_string(index=False))
    low = show[show.Stratum == "Low"].iloc[0]
    if low.Label == "Duplicate":
        print("\n=> Có cặp TRÙNG ở tầng low: dùng làm ví dụ 'chữ khác nhưng cùng căn' trong Remark.")
    else:
        print("\n=> Tầng low không có cặp trùng nào trong mẫu đã chọn.")
    print("\n--- LaTeX rows (thay 3 dòng \\fillme trong Table B2) ---")
    for r in show.itertuples(index=False):
        cells = [tex(x) for x in r[:5]]          # 5 cột đầu khớp với Table B2
        print("    " + " & ".join(cells) + r" \\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-10-17", help="ngày snapshot cho Table B1")
    args = ap.parse_args()
    print_b1(snapshot_samples(args.date))
    print_b2(pair_samples())


if __name__ == "__main__":
    main()