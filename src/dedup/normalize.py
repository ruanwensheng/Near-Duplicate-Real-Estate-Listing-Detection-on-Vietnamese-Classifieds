"""
Chuẩn hoá văn bản tin rao.

Input  : data/snapshots/*/*.parquet (bản mới nhất của mỗi list_id): list_id, seller_hash, subject, body
Process: 1. Từng dòng: NFC -> viết thường -> dấu thanh một kiểu (hoà -> hòa) -> che SĐT, URL
            -> chuẩn số/đơn vị (2ty75 -> 2.75 tỷ, 2800tr -> 2.8 tỷ, 65m2 -> 65 m2, 2PN -> 2 pn)
            -> chuẩn từ đồng nghĩa (lầu -> tầng, ch -> căn hộ) -> bỏ emoji, ký tự trang trí
         2. Bỏ template: dòng mô tả có trong >= MIN_COUNT tin VÀ > SHARE số tin của cùng người đăng
         3. Ghép tiêu đề + các dòng mô tả; tạo bản bỏ dấu
Output : data/normalized.parquet
         list_id, seller_hash,
         text_all  : đã chuẩn hoá, CHƯA bỏ template (để so sánh)
         text      : đã chuẩn hoá và bỏ template (dùng cho các bước sau)
         text_ascii: text bỏ dấu (cho shingling, khớp cả tin gõ không dấu)
         n_template: số dòng template đã bỏ
 python -X utf8 src\\dedup\\normalize.py
"""
import re
import unicodedata
from collections import Counter

import duckdb
import pandas as pd

SHARE, MIN_COUNT = 0.3, 3          # ngưỡng template, chọn lại trên dev nếu cần

# hoà -> hòa, khoẻ -> khỏe, thuỷ -> thủy (không đụng "quý", "hoàng")
OLD_TONE = {}
for i in range(5):
    OLD_TONE["o" + "àáảãạ"[i]] = "òóỏõọ"[i] + "a"
    OLD_TONE["o" + "èéẻẽẹ"[i]] = "òóỏõọ"[i] + "e"
    OLD_TONE["u" + "ỳýỷỹỵ"[i]] = "ùúủũụ"[i] + "y"
TONE_RE = re.compile(r"(?<!q)(" + "|".join(OLD_TONE) + r")(?!\w)")

PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")
URL_RE = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:com|vn|net)\S*")
TY = r"(?:tỷ|tỉ|ty|ti)"
NUM = r"(\d+(?:[.,]\d+)?)"


def num(s: str) -> str:
    return f"{float(s.replace(',', '.')):g}"


def million(m) -> str:
    v = float(m[1].replace(",", "."))
    return f"{v / 1000:g} tỷ" if v >= 500 else f"{v:g} triệu"


RULES = [                                                           # thứ tự quan trọng
    (re.compile(rf"(\d+)[.,](\d+)\s*{TY}(?!\w)"), lambda m: f"{num(m[1] + '.' + m[2])} tỷ"),
    (re.compile(rf"(\d+)\s*{TY}\s*(\d{{1,3}})(?!\w)"), lambda m: f"{num(m[1] + '.' + m[2])} tỷ"),
    (re.compile(r"(\d+)t(\d{1,3})(?!\w)"), lambda m: f"{num(m[1] + '.' + m[2])} tỷ"),
    (re.compile(rf"(\d+)\s*{TY}(?!\w)"), lambda m: f"{m[1]} tỷ"),
    (re.compile(rf"{NUM}\s*(?:triệu|tr)(?!\w)"), million),
    (re.compile(rf"{NUM}\s*(?:m2|m²|mét vuông|met vuong)(?!\w)"), lambda m: f"{num(m[1])} m2"),
    (re.compile(r"(\d+)\s*(?:phòng ngủ|pn|phòng)(?!\w)"), lambda m: f"{m[1]} pn"),
    (re.compile(r"(\d+)\s*(?:wc|vs|vệ sinh|toilet)(?!\w)"), lambda m: f"{m[1]} wc"),
]
SYNONYM = {"lầu": "tầng", "ch": "căn hộ", "lh": "liên hệ", "dt": "diện tích", "tl": "thương lượng"}
SYNONYM_RE = re.compile(r"(?<!\w)(" + "|".join(SYNONYM) + r")(?!\w)")
SYMBOL_RE = re.compile(r"[^\w\s.,/%]")


# ---------- Input ----------
def load_listings() -> pd.DataFrame:
    return duckdb.connect().sql("""
        SELECT list_id, seller_hash, subject, body FROM (
            SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true))
        WHERE rn = 1
    """).df()


# ---------- Process ----------
def normalize_line(s: str) -> str:
    s = TONE_RE.sub(lambda m: OLD_TONE[m[1]], s.lower())
    s = URL_RE.sub(" _url_ ", PHONE_RE.sub(" _phone_ ", s))
    for pattern, repl in RULES:
        s = pattern.sub(repl, s)
    s = SYNONYM_RE.sub(lambda m: SYNONYM[m[1]], s)
    return re.sub(r"\s+", " ", SYMBOL_RE.sub(" ", s)).strip()


def normalize_lines(text) -> list[str]:
    text = unicodedata.normalize("NFC", text if isinstance(text, str) else "")
    return [ln for ln in map(normalize_line, text.split("\n")) if ln]


def template_lines(df: pd.DataFrame) -> dict:
    """seller_hash -> tập dòng template của người đó."""
    out = {}
    for seller, g in df.groupby("seller_hash"):
        counts = Counter(ln for lines in g.lines for ln in set(lines))
        out[seller] = {ln for ln, c in counts.items() if c >= MIN_COUNT and c / len(g) > SHARE}
    return out


def strip_accents(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d")


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(title=df.subject.map(lambda s: " ".join(normalize_lines(s))),
                   lines=df.body.map(normalize_lines))
    tmpl = template_lines(df)
    kept = [[ln for ln in lines if ln not in tmpl.get(s, set())]
            for s, lines in zip(df.seller_hash, df.lines)]
    out = df[["list_id", "seller_hash"]].copy()
    out["text_all"] = [" ".join([t, *ls]) for t, ls in zip(df.title, df.lines)]
    out["text"] = [" ".join([t, *ls]) for t, ls in zip(df.title, kept)]
    out["text_ascii"] = out.text.map(strip_accents)
    out["n_template"] = [len(a) - len(k) for a, k in zip(df.lines, kept)]
    return out


# ---------- Output ----------
def main():
    out = normalize(load_listings())
    out.to_parquet("data/normalized.parquet", index=False)
    print(f"{len(out)} listings; {(out.n_template > 0).mean():.1%} had template lines removed")


if __name__ == "__main__":
    main()