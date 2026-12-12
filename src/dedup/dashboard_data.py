"""
Tính các bảng số liệu cho dashboard: tỷ lệ tin trùng và giá/m² trước, sau khi loại trùng.

Input  : data/clusters.parquet (cluster.py), data/snapshots/*/*.parquet
Process: 1. Ghép mỗi tin với cụm của nó (pivot: cluster_id, is_rep; liên thông: cluster_cc)
         2. Theo từng nhóm (thành phố, quận, dự án, người đăng):
              tin   = số tin, can = số căn (số cụm pivot), du = (tin - can) / tin
              du_cc = như du nhưng gom cụm theo liên thông (cận trên của tỷ lệ dư)
         3. Giá/m² (triệu): trung vị trên mọi tin (truoc) và chỉ trên tin đại diện mỗi cụm (sau);
            bỏ giá/m² ngoài khoảng 10-500 triệu như phần EDA
Output : reports/dash_region.csv, dash_district.csv (quận >= 100 tin),
         dash_project.csv (20 dự án nhiều tin nhất), dash_seller.csv (20 người đăng nhiều tin nhất)
         stdout: bảng thành phố + 5 dòng đầu mỗi bảng còn lại

Chạy (từ thư mục gốc): python -X utf8 src\\dedup\\dashboard_data.py
"""
import duckdb
import pandas as pd

MIN_DISTRICT, TOP = 100, 20


# ---------- Input ----------
def load() -> pd.DataFrame:
    con = duckdb.connect()
    con.register("cl", pd.read_parquet("data/clusters.parquet"))
    return con.sql("""
        SELECT cl.*, s.region_name, s.area_name, s.pty_project_name AS project, s.seller_hash,
               s.price / 1e6 / s.size AS price_m2
        FROM cl JOIN (SELECT * FROM (
                          SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
                          FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                                            union_by_name = true)) WHERE rn = 1) s USING (list_id)
    """).df()


# ---------- Process ----------
def summary(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    ok = df.price_m2.between(10, 500)
    g = df.groupby(keys)
    out = pd.DataFrame({"tin": g.size(), "can": g.cluster_id.nunique(), "can_cc": g.cluster_cc.nunique()})
    out["du"] = 1 - out.can / out.tin
    out["du_cc"] = 1 - out.can_cc / out.tin
    out["gia_m2_truoc"] = df[ok].groupby(keys).price_m2.median()
    out["gia_m2_sau"] = df[ok & df.is_rep].groupby(keys).price_m2.median()
    out["chenh_gia"] = out.gia_m2_truoc / out.gia_m2_sau - 1
    return out.drop(columns="can_cc").round(3).sort_values("tin", ascending=False)


# ---------- Output ----------
def main():
    df = load()
    tables = {
        "region": summary(df, ["region_name"]),
        "district": summary(df, ["region_name", "area_name"]).query(f"tin >= {MIN_DISTRICT}"),
        "project": summary(df.dropna(subset=["project"]), ["project"]).head(TOP),
        "seller": summary(df, ["seller_hash"]).head(TOP),
    }
    for name, t in tables.items():
        t.to_csv(f"reports/dash_{name}.csv")
        print(f"\n[{name}]\n{t.head(5 if name != 'region' else None).to_string()}")


if __name__ == "__main__":
    main()