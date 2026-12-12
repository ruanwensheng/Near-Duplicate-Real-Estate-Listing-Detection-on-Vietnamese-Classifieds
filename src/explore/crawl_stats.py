"""
Thống kê thời gian crawl và kích thước dữ liệu (cho phần Data collection của báo cáo).

Input  : data/snapshots/*/*.parquet
Process: 1. Theo từng ngày crawl: số tin, số tin mới (lần đầu xuất hiện)
         2. Các ngày bị thiếu trong khoảng từ ngày crawl đầu đến ngày crawl cuối
         3. Bản mới nhất của mỗi tin (như các bước sau): số tin theo thành phố,
            số tin hợp lệ (size > 0 và price > 0)
Output : reports/crawl_stats.csv (1 dòng / ngày crawl) + stdout

Chạy (từ thư mục gốc): python -X utf8 src\\explore\\crawl_stats.py
"""
import duckdb
import pandas as pd

SNAP = "read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true, union_by_name = true)"


# ---------- Input + Process ----------
def daily(con) -> pd.DataFrame:
    return con.sql(f"""
        WITH s AS (SELECT DISTINCT crawl_date::DATE AS crawl_date, list_id FROM {SNAP}),
             f AS (SELECT list_id, min(crawl_date) AS first_day FROM s GROUP BY 1)
        SELECT crawl_date, count(*) AS listings, count(*) FILTER (crawl_date = first_day) AS new_listings
        FROM s JOIN f USING (list_id) GROUP BY 1 ORDER BY 1
    """).df()


def by_city(con) -> pd.DataFrame:
    return con.sql(f"""
        SELECT coalesce(region_name, '(no city name)') AS city, count(*) AS listings,
               count(*) FILTER (size > 0 AND price > 0) AS valid
        FROM (SELECT list_id, region_name, size, price,
                     row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
              FROM {SNAP}) WHERE rn = 1
        GROUP BY 1 ORDER BY 2 DESC
    """).df()


# ---------- Output ----------
def main():
    con = duckdb.connect()
    d, c = daily(con), by_city(con)
    d.to_csv("reports/crawl_stats.csv", index=False)

    span = pd.date_range(d.crawl_date.min(), d.crawl_date.max())
    missing = span.difference(pd.to_datetime(d.crawl_date))
    print(f"Khoảng crawl: {span[0].date()} -> {span[-1].date()}; {len(d)}/{len(span)} ngày có dữ liệu")
    print("Ngày thiếu:", ", ".join(str(x.date()) for x in missing) or "không")
    print(f"Tin mỗi ngày crawl: trung bình {d.listings.mean():.0f}, nhỏ nhất {d.listings.min()}, "
          f"lớn nhất {d.listings.max()}; tin mới mỗi ngày (trừ ngày đầu): trung vị {d.new_listings[1:].median():.0f}")
    print(f"Tin khác nhau: {c.listings.sum()}; hợp lệ (size > 0, price > 0): {c.valid.sum()}")
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()