"""
Lưu những gì cần để chấm 1 tin bất kỳ mà không phải chạy lại cả pipeline.

Input  : data/snapshots/*/*.parquet, data/normalized.parquet (normalize.py),
         data/pair_features.parquet + labels/pairs.csv (để train model, qua classifier.py)
Process: 1. Model chính (XGB-small, text + attr): ngưỡng từ out-of-fold trên dev (như classifier.py),
            rồi train lại trên toàn bộ dev
         2. TF-IDF char 3-5 gram học trên toàn bộ tin, như features.py
         3. Dòng template của từng người đăng, như normalize.py (để chuẩn hoá tin mới cùng cách)
         4. Embedding e5 của mọi tin, lưu theo list_id; lần chạy sau chỉ tính tin chưa có
Output : models/dedup_index.joblib: model, threshold, cols, tfidf, templates
         data/embeddings.parquet: list_id, emb (vector 768 chiều)

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\build_index.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path[:0] = ["src/dedup", "src/extract", "src/label"]
from classifier import FEATURE_SETS, load, models, oof_proba          # noqa: E402
from evaluate import best_threshold                                   # noqa: E402
from features import MODEL                                            # noqa: E402
from normalize import load_listings, normalize_lines, template_lines  # noqa: E402
from split import components                                          # noqa: E402

MODEL_NAME, FEATURES = "XGB-small", "text + attr"
INDEX, EMB = Path("models/dedup_index.joblib"), Path("data/embeddings.parquet")


# ---------- Process ----------
def train():
    dev = load().query("split == 'dev'").reset_index(drop=True)
    cols, model = FEATURE_SETS[FEATURES], models()[MODEL_NAME]
    X, y = dev[cols].astype(float), dev.label
    t = best_threshold(y, oof_proba(model, X, y, components(dev)))
    return clone(model).fit(X, y), t, cols


def templates() -> dict:
    df = load_listings()
    return template_lines(df.assign(lines=df.body.map(normalize_lines)))


def embeddings(norm: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    old = pd.read_parquet(EMB) if EMB.exists() else pd.DataFrame({"list_id": pd.Series(dtype="int64"), "emb": []})
    new = norm[~norm.list_id.isin(old.list_id)]
    if len(new):
        vec = SentenceTransformer(MODEL).encode(["query: " + t for t in new.text.fillna("")], batch_size=32,
                                                normalize_embeddings=True, show_progress_bar=True)
        old = pd.concat([old, pd.DataFrame({"list_id": new.list_id.to_numpy(), "emb": list(vec.astype("float32"))})])
    return old, len(new)


# ---------- Output ----------
def main():
    norm = pd.read_parquet("data/normalized.parquet")
    model, t, cols = train()
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    tfidf.fit(norm.text_ascii.fillna(""))
    INDEX.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": t, "cols": cols, "tfidf": tfidf, "templates": templates()}, INDEX)

    emb, n_new = embeddings(norm)
    emb.to_parquet(EMB, index=False)
    print(f"Ngưỡng {t:.3f}; {len(emb)} embedding ({n_new} mới) -> {INDEX}, {EMB}")


if __name__ == "__main__":
    main()