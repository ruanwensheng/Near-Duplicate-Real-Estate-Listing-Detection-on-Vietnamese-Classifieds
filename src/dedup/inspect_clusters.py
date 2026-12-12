"""
Xem các cụm lớn có thật là 1 căn hay bị nối chuỗi nhiều căn.

Input  : data/clusters.parquet (cluster.py), reports/clusters_top.csv (mật độ),
         data/extracted.parquet (tầng, mã căn), data/snapshots/*/*.parquet
Process: với N cụm lớn nhất, đếm số người đăng, số dự án, khoảng giá, khoảng diện tích,
         các tầng và số mã căn khác nhau trích được, số ngày giữa tin đầu và tin cuối;
         lấy vài tiêu đề mẫu của 3 cụm lớn nhất
Output : stdout + reports/clusters_inspect.csv

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\inspect_clusters.py
"""
import duckdb
import pandas as pd

N, N_SUBJECT = 10, 5


# ---------- Input ----------
def load() -> pd.DataFrame:
    cl = pd.read_parquet("data/clusters.parquet")
    top = cl.drop_duplicates("cluster_id").nlargest(N, "size").cluster_id
    con = duckdb.connect()
    con.register("ids", cl[cl.cluster_id.isin(top)])
    return con.sql("""
        SELECT ids.cluster_id, s.list_id, s.subject, s.price, s.size, s.seller_hash,
               s.pty_project_name, s.orig_list_time, e.floor, e.unit
        FROM ids
        JOIN (SELECT * FROM (
                  SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
                  FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                                    union_by_name = true)) WHERE rn = 1) s USING (list_id)
        LEFT JOIN read_parquet('data/extracted.parquet') e USING (list_id)
    """).df()


# ---------- Process ----------
def values(col: pd.Series) -> set:
    return {v for x in col.dropna() for v in str(x).split("|") if v}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    dens = pd.read_csv("reports/clusters_top.csv", index_col="cluster_id").density
    g = df.groupby("cluster_id")
    out = pd.DataFrame({
        "size": g.size(),
        "density": dens.reindex(g.size().index),
        "sellers": g.seller_hash.nunique(),
        "projects": g.pty_project_name.nunique(),
        "price_ty": g.price.agg(lambda p: f"{p.min() / 1e9:.2f}-{p.max() / 1e9:.2f}"),
        "size_m2": g["size"].agg(lambda s: f"{s.min():g}-{s.max():g}"),
        "floors": g.floor.agg(lambda f: ",".join(sorted(values(f), key=int)) or "-"),
        "units": g.unit.agg(lambda u: len(values(u))),
        "days": g.orig_list_time.agg(lambda t: round((t.max() - t.min()) / 86_400_000)),
    })
    return out.sort_values("size", ascending=False)


# ---------- Output ----------
def main():
    df = load()
    out = summarize(df)
    out.to_csv("reports/clusters_inspect.csv")
    print(out.to_string())
    for cid in out.index[:3]:
        print(f"\nCụm {cid}:")
        for s in df[df.cluster_id == cid].subject.head(N_SUBJECT):
            print("  -", str(s)[:90])


if __name__ == "__main__":
    main()