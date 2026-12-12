"""
Tìm các tin trùng với 1 tin bất kỳ (tin đã có hoặc tin mới), dùng index đã lưu.

Input  : models/dedup_index.joblib, data/embeddings.parquet (build_index.py),
         data/normalized.parquet, data/snapshots/*/*.parquet, data/clusters.parquet
Process: 1. Văn bản: tin đã có lấy từ normalized.parquet; tin mới chuẩn hoá như normalize.py
            (bỏ dòng template nếu biết người đăng)
         2. Blocking như make_pairs.py: cùng khu vực, quận, số phòng ngủ; diện tích lệch <= 3 m²; giá lệch <= 15%
         3. Đặc trưng như features.py: 4 điểm văn bản (TF-IDF, embedding lấy từ index) + thuộc tính
         4. Chấm bằng model đã lưu; trùng = xác suất >= ngưỡng và không mâu thuẫn tầng/tòa/mã căn (như cluster.py)
Output : Detector().query(listing) -> bảng ứng viên: list_id, các đặc trưng, proba, conflict, dup, cluster_id
         chạy trực tiếp: tự kiểm tra, chấm lại N cặp có sẵn trong scored_pairs.parquet bằng đường này,
         in chênh lệch xác suất lớn nhất (phải gần 0) và thời gian chấm 1 tin

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\detect.py
"""
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.path[:0] = ["src/dedup", "src/extract", "src/label"]
from features import MODEL, attr_features, minhash             # noqa: E402
from jaccard_norm import jaccard                                # noqa: E402
from make_pairs import MAX_PRICE_RATIO, MAX_SIZE_DIFF           # noqa: E402
from normalize import normalize_lines, strip_accents            # noqa: E402
from score_all import load_listings                             # noqa: E402

NEW_ID, N_CHECK, SEED = -1, 100, 42
CONFLICT = ["floor", "block", "unit"]


class Detector:
    # ---------- Input ----------
    def __init__(self):
        idx = joblib.load("models/dedup_index.joblib")
        self.model, self.t, self.cols = idx["model"], idx["threshold"], idx["cols"]
        self.tfidf, self.templates = idx["tfidf"], idx["templates"]
        self.attrs = load_listings()
        self.norm = pd.read_parquet("data/normalized.parquet").set_index("list_id")
        emb = pd.read_parquet("data/embeddings.parquet")
        self.emb = dict(zip(emb.list_id, emb.emb))
        self.cluster = pd.read_parquet("data/clusters.parquet").set_index("list_id").cluster_id
        self.encoder = None

    # ---------- Process ----------
    def encode(self, text: str) -> np.ndarray:
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(MODEL)
        return self.encoder.encode("query: " + text, normalize_embeddings=True)

    def text_of(self, lid, listing: dict) -> tuple[str, str]:
        if lid in self.norm.index:
            return self.norm.text[lid] or "", self.norm.text_ascii[lid] or ""
        tmpl = self.templates.get(listing.get("seller_hash"), set())
        body = [ln for ln in normalize_lines(listing.get("body")) if ln not in tmpl]
        text = " ".join([" ".join(normalize_lines(listing.get("subject"))), *body])
        return text, strip_accents(text)

    def candidates(self, lid, x: dict) -> pd.Index:
        a = self.attrs
        rooms = -1 if pd.isna(x.get("rooms")) else x["rooms"]
        m = ((a.region_v2 == x["region_v2"]) & (a.area_v2 == x["area_v2"]) & (a.rooms.fillna(-1) == rooms)
             & ((a["size"] - x["size"]).abs() <= MAX_SIZE_DIFF)
             & ((a.price - x["price"]).abs() / np.maximum(a.price, x["price"]) <= MAX_PRICE_RATIO)
             & (a.index != lid))
        return a.index[m.fillna(False).astype(bool)]

    def query(self, listing: dict) -> pd.DataFrame:
        lid = listing.get("list_id", NEW_ID)
        cand = self.candidates(lid, listing)
        if cand.empty:
            return pd.DataFrame()
        text, asc = self.text_of(lid, listing)
        e = self.emb[lid] if lid in self.emb else self.encode(text)
        asc_c = self.norm.text_ascii.reindex(cand).fillna("")
        sig = minhash(pd.concat([pd.Series({lid: asc}), asc_c]))
        emb_c = np.stack([self.emb[i] if i in self.emb else self.encode(self.norm.text.get(i) or "") for i in cand])

        out = pd.DataFrame({
            "list_id": cand,
            "jaccard_word": [jaccard(asc, s) for s in asc_c],
            "minhash": [(sig[lid] == sig[i]).mean() for i in cand],
            "tfidf": self.tfidf.transform(asc_c).multiply(self.tfidf.transform([asc])).sum(axis=1).A1,
            "embedding": emb_c @ e,
        })
        row = pd.DataFrame([listing], index=[lid]).astype(object)
        attrs = pd.concat([self.attrs.loc[cand], row.mask(row.isna(), pd.NA)])     # None -> NA như dữ liệu gốc
        out = pd.concat([out, attr_features(pd.DataFrame({"id_a": lid, "id_b": cand}), attrs)], axis=1)
        feat = out.columns[1:]
        out[feat] = out[feat].apply(pd.to_numeric, errors="coerce").astype(float)

        out["proba"] = self.model.predict_proba(out[self.cols])[:, 1]
        out["conflict"] = (out[CONFLICT] == -1).any(axis=1)
        out["dup"] = (out.proba >= self.t) & ~out.conflict
        out["cluster_id"] = out.list_id.map(self.cluster)
        return out.sort_values("proba", ascending=False).reset_index(drop=True)


# ---------- Output ----------
def main():
    det = Detector()
    pairs = pd.read_parquet("data/scored_pairs.parquet").sample(N_CHECK, random_state=SEED)
    diff, t0 = [], time.time()
    for a, g in pairs.groupby("id_a"):
        res = det.query(det.attrs.loc[a].to_dict() | {"list_id": a}).set_index("list_id")
        diff += list((res.proba.reindex(g.id_b).to_numpy() - g.proba.to_numpy()))
    diff = np.abs(diff)
    print(f"{len(diff)} cặp: chênh xác suất lớn nhất {np.nanmax(diff):.2e}, thiếu {np.isnan(diff).sum()} cặp; "
          f"{(time.time() - t0) / pairs.id_a.nunique():.2f} giây/tin")


if __name__ == "__main__":
    main()