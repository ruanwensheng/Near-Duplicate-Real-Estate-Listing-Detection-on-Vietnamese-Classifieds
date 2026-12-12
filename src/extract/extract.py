"""
Trích tầng, tòa, mã căn từ tiêu đề + mô tả (Information Extraction).

Input  : data/snapshots/*/*.parquet (bản mới nhất của mỗi list_id)
Process: 1. Trường có sẵn (floornumber, block, unitnumber) được ưu tiên.
         2. Trường trống -> trích bằng regex từ tiêu đề + mô tả (NFC, viết thường):
            tầng: "tầng 12", "lầu 12" (không dùng "T12" vì dễ nhầm tên tòa T1, T2)
            tòa : "tòa S2.05", "block A", "tháp B"
            mã căn: "căn 1508", "A-15-08" (cả hai quy về 1508)
         3. Tầng còn trống -> suy từ mã căn (1508 -> 15)
         4. Khoảng tầng (band), trích riêng: "tầng thấp/trung/cao", "tầng trung cao"
            -> {thấp, trung, cao}; "tầng 3x" -> 3x, "tầng mười mấy" -> 1x
            (bỏ "tầng trung tâm", "tầng cao cấp")
Output : hàm extract(row) -> {"floor", "block", "unit", "band": set} cho các bước sau;
         chạy trực tiếp: data/extracted.parquet + độ phủ trước/sau trích xuất

Chạy (từ thư mục gốc): python -X utf8 src\\extract\\extract.py
"""
import re
import unicodedata

import duckdb
import pandas as pd

FIELDS = {"floor": "floornumber", "block": "block", "unit": "unitnumber"}
PATTERNS = {
    "floor": re.compile(r"(?:\btầng|\btang|\blầu|\blau)\s*(?:số\s*)?(\d{1,2})\b"),
    "block": re.compile(r"(?:\btòa|\btoà|\btoa|\bblock|\btháp|\bthap)\s+([a-z]{1,2}\d{0,2}(?:\.\d{1,2})?)\b"),
    "unit": re.compile(r"\bcăn\s*(?:số\s*)?(\d{3,4})\b|\b([a-z]\d?-\d{1,2}-\d{1,2})\b"),
}
UNIT_CODE = re.compile(r"[a-z]?\d?-?(\d{1,2})-(\d{1,2})")             # A-15-08 -> 1508
FLOOR_WORD = r"(?:\btầng|\btang|\blầu|\blau)\s+"
BAND_RE = re.compile(FLOOR_WORD + r"(trung\s+cao|trung(?!\s*tâm)|cao(?!\s*cấp)|thấp|thap)\b")
DECADE_RE = re.compile(FLOOR_WORD + r"(?:(\d)x\b|(mười|hai mươi|ba mươi|bốn mươi)\s+mấy)")
WORD_DECADE = {"mười": "1", "hai mươi": "2", "ba mươi": "3", "bốn mươi": "4"}


# ---------- Input ----------
def load_listings() -> pd.DataFrame:
    return duckdb.connect().sql("""
        SELECT list_id, subject, body, floornumber, block, unitnumber FROM (
            SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true))
        WHERE rn = 1
    """).df()


# ---------- Process ----------
def canonical(field: str, v) -> str:
    v = str(v).strip().lower().removesuffix(".0")
    m = UNIT_CODE.fullmatch(v) if field == "unit" else None
    return f"{int(m[1])}{m[2].zfill(2)}" if m else v


def extract(row) -> dict:
    text = unicodedata.normalize("NFC", f"{row.subject or ''} {row.body or ''}").lower()
    out = {}
    for f, col in FIELDS.items():
        v = row[col]
        if pd.notna(v) and str(v).strip():
            out[f] = {canonical(f, v)}
        else:
            found = PATTERNS[f].findall(text)
            out[f] = {canonical(f, g) for m in found for g in (m if isinstance(m, tuple) else (m,)) if g}
    if not out["floor"]:                                                  # suy tầng từ mã căn
        out["floor"] = {str(int(u[:-2])) for u in out["unit"]
                        if u.isdigit() and len(u) >= 3 and 1 <= int(u[:-2]) <= 60}
    out["floor"] = {f for f in out["floor"] if f.isdigit() and 1 <= int(f) <= 60}
    out["band"] = {"thấp" if w == "thap" else w for m in BAND_RE.findall(text) for w in m.split()}
    out["band"] |= {(d or WORD_DECADE[w]) + "x" for d, w in DECADE_RE.findall(text)}
    return out


# ---------- Output ----------
def main():
    df = load_listings()
    ext = [extract(r) for _, r in df.iterrows()]
    out = pd.DataFrame({"list_id": df.list_id,
                        **{f: ["|".join(sorted(e[f])) for e in ext] for f in [*FIELDS, "band"]}})
    out.to_parquet("data/extracted.parquet", index=False)
    before = {f: df[col].notna().mean() for f, col in FIELDS.items()}
    after = {f: (out[f] != "").mean() for f in FIELDS}
    before["floor or band"], after["floor or band"] = before["floor"], ((out.floor != "") | (out.band != "")).mean()
    print(pd.DataFrame({"filled_before": before, "filled_after": after}).round(3))


if __name__ == "__main__":
    main()