"""
Thống kê các trường khác nhau trong các cặp khó.

Input  : labels/candidates.csv, 
            labels/pairs.csv, 
            data/snapshots/*/*.parquet
Process: 1. Lấy 2 loại cặp khó:
            type1 = Jaccard < 0.3 nhưng TRÙNG, 
            type2 = Jaccard >= 0.7 nhưng KHÔNG trùng
         2. So từng trường của 2 tin -> same / diff / missing (thiếu ở ít nhất 1 tin).
            Tầng, tòa, mã căn: lấy trường có sẵn, nếu trống thì trích từ tiêu đề + mô tả.
         3. Với mỗi loại, tính tỷ lệ diff trên số cặp so được (same + diff).
Output : stdout: bảng tỷ lệ khác nhau theo trường, mỗi loại một bảng
         reports/hard_pairs.csv: trạng thái từng trường của từng cặp

"""
import math
import re
import unicodedata

import duckdb
import pandas as pd

LOW, HIGH = 0.3, 0.7
TOLERANCE = {"price": 0.03, "size": 0.02}          # chênh lệch tương đối vẫn coi là bằng nhau
EXACT = ["rooms", "toilets", "direction", "balconydirection", "furnishing_sell",
         "property_legal_document", "apartment_type", "projectid", "area_v2", "ward",
         "street_name", "seller_hash"]
GEO_DIFF_M = 100                                    # tọa độ cách nhau hơn 100 m -> khác
PATTERNS = {                                        # trường có sẵn -> regex trích từ văn bản
    "floornumber": r"(?:\btầng|\btang|\blầu|\blau|\bt)\s*(\d{1,2})\b",
    "block": r"(?:\btòa|\btoà|\btoa|\bblock|\btháp|\bthap)\s+([a-z]{1,2}\d{0,2}(?:\.\d{1,2})?)\b",
    "unitnumber": r"(?:\bcăn\s*(?:số\s*)?(\d{3,4})\b|\b([a-z]\d?-\d{1,2}-\d{1,2})\b)",
}
UNIT_CODE = re.compile(r"[a-z]?\d?-?(\d{1,2})-(\d{1,2})")   # A-15-08 -> 1508


def canonical(field: str, v: str) -> str:
    """Đưa giá trị về một dạng để so: 12.0 -> 12, A-15-08 -> 1508."""
    v = v.strip().lower().removesuffix(".0")
    m = UNIT_CODE.fullmatch(v) if field == "unitnumber" else None
    return f"{int(m[1])}{m[2].zfill(2)}" if m else v


# ---------- Input ----------
def load_hard_pairs() -> pd.DataFrame:
    cand = pd.read_csv("labels/candidates.csv")
    lab = pd.read_csv("labels/pairs.csv").drop_duplicates("pair_id", keep="last")
    d = cand.merge(lab[["pair_id", "label"]], on="pair_id")
    d.loc[(d.label == 1) & (d.jaccard < LOW), "type"] = "type1: low J, duplicate"
    d.loc[(d.label == 0) & (d.jaccard >= HIGH), "type"] = "type2: high J, not duplicate"
    return d.dropna(subset=["type"])


def load_listings(ids) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("ids", pd.DataFrame({"list_id": list(ids)}))
    return con.sql("""
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true)
            WHERE list_id IN (SELECT list_id FROM ids))
        WHERE rn = 1
    """).df().set_index("list_id")


# ---------- Process ----------
def unit_values(row, field: str) -> set:
    """Giá trị tầng/tòa/mã căn: trường có sẵn, nếu trống thì trích từ văn bản."""
    v = row[field]
    if pd.notna(v) and str(v).strip():
        return {canonical(field, str(v))}
    text = unicodedata.normalize("NFC", f"{row.subject} {row.body}").lower()
    found = re.findall(PATTERNS[field], text)
    return {canonical(field, g) for m in found for g in (m if isinstance(m, tuple) else (m,)) if g}


def compare(a, b, field: str) -> str:
    if field in PATTERNS:
        va, vb = unit_values(a, field), unit_values(b, field)
        return "missing" if not va or not vb else ("same" if va & vb else "diff")
    if field == "location":
        if any(pd.isna(x) or x == 0 for x in (a.latitude, a.longitude, b.latitude, b.longitude)):
            return "missing"
        dy = (a.latitude - b.latitude) * 110_540
        dx = (a.longitude - b.longitude) * 111_320 * math.cos(math.radians(a.latitude))
        return "diff" if math.hypot(dx, dy) > GEO_DIFF_M else "same"
    va, vb = a[field], b[field]
    if pd.isna(va) or pd.isna(vb):
        return "missing"
    if field in TOLERANCE:
        return "same" if abs(va - vb) / max(va, vb) <= TOLERANCE[field] else "diff"
    return "same" if str(va).strip().lower() == str(vb).strip().lower() else "diff"


def field_status(pairs: pd.DataFrame, listings: pd.DataFrame) -> pd.DataFrame:
    fields = list(TOLERANCE) + EXACT + list(PATTERNS) + ["location"]
    rows = []
    for p in pairs.itertuples():
        if p.id_a not in listings.index or p.id_b not in listings.index:
            continue
        a, b = listings.loc[p.id_a], listings.loc[p.id_b]
        rows.append({"pair_id": p.pair_id, "type": p.type, "jaccard": round(p.jaccard, 3),
                     **{f: compare(a, b, f) for f in fields}})
    return pd.DataFrame(rows)


def summarize(status: pd.DataFrame) -> dict:
    fields = status.columns.drop(["pair_id", "type", "jaccard"])
    out = {}
    for t, g in status.groupby("type"):
        counts = g[fields].apply(lambda c: c.value_counts()).T.fillna(0).astype(int)
        counts = counts.reindex(columns=["same", "diff", "missing"], fill_value=0)
        counts["diff_rate"] = (counts["diff"] / (counts["same"] + counts["diff"])).round(2)
        out[f"{t} (n={len(g)})"] = counts.sort_values(["diff_rate", "diff"], ascending=False)
    return out


# ---------- Output ----------
def main():
    pairs = load_hard_pairs()
    listings = load_listings(set(pairs.id_a) | set(pairs.id_b))
    status = field_status(pairs, listings)
    status.to_csv("reports/hard_pairs.csv", index=False)
    for name, table in summarize(status).items():
        print(f"\n=== {name} ===\n{table.to_string()}")


if __name__ == "__main__":
    main()