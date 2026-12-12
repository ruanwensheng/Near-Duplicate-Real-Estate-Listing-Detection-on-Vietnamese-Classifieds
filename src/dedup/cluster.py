"""
Gom các tin trùng thành cụm: mỗi cụm là 1 căn hộ thật. So 2 cách gom.

Input  : data/scored_pairs.parquet (score_all.py), data/snapshots/*/*.parquet (danh sách tin hợp lệ)
Process: 1. Cạnh = cặp model báo trùng (dup = 1)
         2. Cắt cạnh mâu thuẫn: tầng, tòa hoặc mã căn trích được ở cả 2 tin nhưng khác nhau
         3. Gom cụm theo 2 cách:
            - cc   : thành phần liên thông; nối được qua tin trung gian (A~B, B~C -> A, B, C chung cụm)
                     -> ước lượng rộng, dễ gộp nhầm nhiều căn cùng layout
            - pivot: duyệt tin theo tổng xác suất cạnh giảm dần; tin chưa có cụm làm tâm và
                     nhận các tin chưa có cụm được báo trùng TRỰC TIẾP với nó
                     -> ước lượng thận trọng, không nối chuỗi; tâm là tin đại diện của cụm
         4. Mật độ cụm = số cạnh trong cụm / số cặp có thể (thấp = nối chuỗi)
Output : data/clusters.parquet: list_id, cluster_cc, size_cc, cluster_id, size, is_rep
         (cluster_id, size, is_rep theo pivot, là cách dùng cho các bước sau)
         reports/clusters_top.csv: 20 cụm pivot lớn nhất kèm số cạnh, mật độ
         stdout: số cạnh bị cắt, so sánh 2 cách, phân bố kích thước cụm pivot

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\cluster.py
"""
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CONFLICT = ["floor", "block", "unit"]
BINS, LABELS = [0, 1, 2, 3, 5, 10, np.inf], ["1", "2", "3", "4-5", "6-10", ">10"]


# ---------- Input ----------
def load() -> tuple[pd.DataFrame, pd.Series]:
    edges = pd.read_parquet("data/scored_pairs.parquet").query("dup == 1")
    ids = duckdb.sql("""
        SELECT list_id FROM (
            SELECT list_id, size, price,
                   row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true))
        WHERE rn = 1 AND size > 0 AND price > 0 ORDER BY list_id
    """).df().list_id               # cùng điều kiện với score_all.py
    return edges, ids


# ---------- Process ----------
def cc(ids: pd.Series, edges: pd.DataFrame) -> np.ndarray:
    idx = pd.Series(np.arange(len(ids)), index=ids)
    a, b = idx[edges.id_a].to_numpy(), idx[edges.id_b].to_numpy()
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(ids), len(ids)))
    return connected_components(graph, directed=False)[1]


def pivot(ids: pd.Series, edges: pd.DataFrame) -> np.ndarray:
    nbr, wdeg = defaultdict(set), defaultdict(float)
    for a, b, p in zip(edges.id_a, edges.id_b, edges.proba):
        nbr[a].add(b)
        nbr[b].add(a)
        wdeg[a] += p
        wdeg[b] += p
    center = {}
    for i in sorted(ids, key=lambda i: -wdeg[i]):
        if i not in center:
            center[i] = i
            for j in nbr[i]:
                center.setdefault(j, i)
    return ids.map(center).to_numpy()


def stats(cluster: pd.Series, edges: pd.DataFrame) -> pd.DataFrame:
    ca, cb = edges.id_a.map(cluster), edges.id_b.map(cluster)
    size = cluster.value_counts().rename("size")
    top = size[size > 1].to_frame()
    top["edges"] = ca[ca == cb].value_counts().reindex(top.index).fillna(0).astype(int)
    top["density"] = (top.edges / (top["size"] * (top["size"] - 1) / 2)).round(2)
    top.index.name = "cluster_id"
    return top.sort_values("size", ascending=False)


# ---------- Output ----------
def report(name: str, cluster: pd.Series, top: pd.DataFrame):
    n, k = len(cluster), cluster.nunique()
    big = top[top["size"] >= 4]
    print(f"{name:5s}: {n} tin -> {k} căn; {n - k} tin dư ({(n - k) / n:.1%}); "
          f"cụm > 10 tin: {(top['size'] > 10).sum()}; cụm >= 4 tin mật độ < 0.5: "
          f"{(big.density < 0.5).sum()}/{len(big)}")


def main():
    edges, ids = load()
    bad = edges[CONFLICT] == -1
    kept = edges[~bad.any(axis=1)]
    print(f"Cạnh trùng: {len(edges)}; cắt {bad.any(axis=1).sum()} cạnh mâu thuẫn "
          f"({', '.join(f'{c} {bad[c].sum()}' for c in CONFLICT)})")

    out = pd.DataFrame({"list_id": ids.to_numpy(), "cluster_cc": cc(ids, kept),
                        "cluster_id": pivot(ids, kept)})
    out["size_cc"] = out.groupby("cluster_cc").list_id.transform("size")
    out["size"] = out.groupby("cluster_id").list_id.transform("size")
    out["is_rep"] = out.list_id == out.cluster_id
    for name, col in [("cc", "cluster_cc"), ("pivot", "cluster_id")]:
        top = stats(out.set_index("list_id")[col], kept)
        report(name, out[col], top)

    out[["list_id", "cluster_cc", "size_cc", "cluster_id", "size", "is_rep"]].to_parquet(
        "data/clusters.parquet", index=False)
    top.head(20).to_csv("reports/clusters_top.csv")
    sizes = pd.cut(out[out.is_rep]["size"], BINS, labels=LABELS).value_counts().sort_index()
    print("Số cụm pivot theo kích thước:", sizes.to_dict())
    print(top.head(10).to_string())


if __name__ == "__main__":
    main()