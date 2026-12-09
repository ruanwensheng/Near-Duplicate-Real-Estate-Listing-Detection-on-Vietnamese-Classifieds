"""
Hàm đánh giá dùng chung cho mọi phương pháp phát hiện tin trùng.(define metric)

Input  : y (1 = trùng, 0 = không trùng); dự đoán nhị phân; điểm số (nếu phương pháp có điểm)
Process: P, R, F1; khoảng tin cậy 95% của F1 (bootstrap trên cặp);
         AP = average precision (diện tích dưới đường PR); ngưỡng tối ưu F1 (chỉ gọi trên dev)
Output : dict các chỉ số
"""
import numpy as np


def prf(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp, fn = (y & pred).sum(), (~y & pred).sum(), (y & ~pred).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def f1_ci(y, pred, n=1000, seed=42):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    idx = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    return np.percentile([prf(y[i], pred[i])[2] for i in idx], [2.5, 97.5])


def average_precision(y, score):
    y = np.asarray(y, bool)[np.argsort(-np.asarray(score, float), kind="stable")]
    rank = np.flatnonzero(y) + 1                        # vị trí của từng cặp trùng sau khi xếp
    return float((np.arange(1, len(rank) + 1) / rank).mean()) if len(rank) else 0.0


def best_threshold(y, score):
    """Ngưỡng cho F1 cao nhất. Chỉ gọi trên dev."""
    score = np.asarray(score, float)
    cands = np.unique(score)
    return float(cands[np.argmax([prf(y, score >= t)[2] for t in cands])])


def evaluate(y, pred, score=None) -> dict:
    p, r, f = prf(y, pred)
    lo, hi = f1_ci(y, pred)
    ap = average_precision(y, score) if score is not None else np.nan
    return {"P": p, "R": r, "F1": f, "F1_low": lo, "F1_high": hi, "AP": ap}