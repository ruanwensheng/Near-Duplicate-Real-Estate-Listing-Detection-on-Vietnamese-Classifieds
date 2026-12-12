"""
Demo Streamlit: kết quả phát hiện tin rao trùng lặp.

Input  : data/snapshots/*/*.parquet, data/clusters.parquet (cluster.py),
         data/scored_pairs.parquet (score_all.py), reports/*.csv (các bước đánh giá),
         models/dedup_index.joblib + data/embeddings.parquet (build_index.py, cho tab Kiểm tra tin)
Process: 5 tab
         1. Tổng quan  : số tin, số căn, tỷ lệ dư; biểu đồ theo quận, người đăng, chênh giá/m²
                         (dùng lại summary() của dashboard_data.py)
         2. Kiểm tra tin: nhập list_id hoặc dán 1 tin mới -> blocking, tính đặc trưng, chấm bằng model
                         (detect.py) -> các tin trùng kèm xác suất, nội dung tin giống nhất
         3. Cụm tin trùng: lọc theo thành phố, quận, dự án -> chọn 1 cụm -> các tin trong cụm
                         và các cặp model báo trùng bên trong cụm
         4. So 2 tin   : nhập 2 list_id -> xác suất trùng, đặc trưng, nội dung 2 tin cạnh nhau
         5. Đánh giá   : các bảng kết quả trên dev và test
Output : giao diện web, mặc định http://localhost:8501

Chạy (từ thư mục gốc): streamlit run src\\app\\app.py
"""
import sys
import time
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")                      # không mở cửa sổ đồ hoạ; tránh treo trên Windows
import matplotlib.pyplot as plt            # noqa: E402
import pandas as pd
import streamlit as st

sys.path.insert(0, "src/dedup")
from dashboard_data import summary  # noqa: E402
from detect import NEW_ID, Detector  # noqa: E402

plt.rcParams.update({                      # biểu đồ đen trắng, kiểu LaTeX
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "ytick.major.size": 0,
})
FEATS = ["proba", "jaccard_word", "minhash", "tfidf", "embedding", "price_gap", "size_gap",
         "project", "floor", "block", "unit", "same_seller", "days_gap"]
REPORTS = {"So sánh phương pháp văn bản (dev)": "reports/methods_dev.csv",
           "Classifier (dev)": "reports/classifier_dev.csv",
           "Baseline (test)": "reports/baselines_test.csv",
           "Classifier (test)": "reports/classifier_test.csv"}


# ---------- Input ----------
@st.cache_data(ttl=3600)                 # dữ liệu mới từ pipeline hằng ngày sau tối đa 1 giờ
def load_listings() -> pd.DataFrame:
    df = duckdb.sql("""
        SELECT list_id, subject, body, price, size AS m2, rooms, region_v2, area_v2, region_name, area_name,
               pty_project_name AS project, seller_hash, orig_list_time FROM (
            SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true))
        WHERE rn = 1 AND size > 0 AND price > 0
    """).df()
    cl = pd.read_parquet("data/clusters.parquet").rename(columns={"size": "n_cluster", "size_cc": "n_cluster_cc"})
    df = df.merge(cl, on="list_id")
    df["price_m2"] = df.price / 1e6 / df.m2
    df["posted"] = pd.to_datetime(df.orig_list_time, unit="ms").dt.date
    return df.set_index("list_id", drop=False)


@st.cache_resource(ttl=3600)
def load_detector() -> Detector:
    return Detector()


@st.cache_data(ttl=3600)
def load_pairs() -> pd.DataFrame:
    return pd.read_parquet("data/scored_pairs.parquet")


# ---------- Process ----------
def hbar(labels, values, xlabel, fmt, total=None):
    """Thanh ngang đen; total (nếu có) vẽ khung rỗng phía sau. Nhãn giá trị ở cột phải."""
    fig, ax = plt.subplots(figsize=(5.2, 0.19 * len(labels) + 0.55))
    y = range(len(labels))[::-1]
    if total is not None:
        ax.barh(y, total, height=0.62, fill=False, edgecolor="black", linewidth=0.6)
    ax.barh(y, values, height=0.62, color="black")
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_yticks(list(y), labels)
    ax.set_xlabel(xlabel)
    for yi, text in zip(y, fmt):
        ax.annotate(text, (1, yi), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def pair_row(pairs: pd.DataFrame, a: int, b: int) -> pd.Series | None:
    a, b = min(a, b), max(a, b)
    hit = pairs[(pairs.id_a == a) & (pairs.id_b == b)]
    return None if hit.empty else hit.iloc[0]


def show_listing(col, r: pd.Series):
    col.markdown(f"**{r.subject}**")
    col.caption(f"#{r.list_id} · {r.project or 'không ghi dự án'} · {r.area_name} · đăng {r.posted}")
    col.write(f"{r.price / 1e9:.2f} tỷ · {r.m2:g} m² · {r.rooms:g} PN · "
              f"người đăng {str(r.seller_hash)[:8]} · cụm {r.cluster_id} ({r.n_cluster} tin)")
    col.text(r.body)


def compare(df: pd.DataFrame, pairs: pd.DataFrame, a: int, b: int):
    if a not in df.index or b not in df.index:
        st.warning("Không tìm thấy list_id trong dữ liệu.")
        return
    p = pair_row(pairs, a, b)
    if p is None:
        st.info("Cặp này không qua blocking (khác quận hoặc số phòng ngủ, diện tích lệch > 3 m², "
                "hoặc giá lệch > 15%), nên model không chấm.")
    else:
        c = st.columns(3)
        c[0].metric("Xác suất trùng", f"{p.proba:.3f}")
        c[1].metric("Model kết luận", "Trùng" if p.dup else "Không trùng")
        c[2].metric("Cùng cụm pivot", "Có" if df.cluster_id[a] == df.cluster_id[b] else "Không")
        st.dataframe(p[FEATS[1:]].to_frame("giá trị").T, hide_index=True)
    left, right = st.columns(2)
    show_listing(left, df.loc[a])
    show_listing(right, df.loc[b])


# ---------- Output ----------
def tab_overview(df: pd.DataFrame):
    n, k, k_cc = len(df), df.cluster_id.nunique(), df.cluster_cc.nunique()
    c = st.columns(4)
    c[0].metric("Tin rao", f"{n:,}")
    c[1].metric("Căn sau khi gộp", f"{k:,}")
    c[2].metric("Tỷ lệ dư (pivot)", f"{1 - k / n:.1%}")
    c[3].metric("Tỷ lệ dư (liên thông)", f"{1 - k_cc / n:.1%}")
    st.dataframe(summary(df, ["region_name"]), width="stretch")

    dist = summary(df, ["region_name", "area_name"]).query("tin >= 100").reset_index()
    dist["label"] = dist.area_name.str.replace(r"^(Quận|Huyện|Thành phố)\s+", "", regex=True) + \
        dist.region_name.map({"Hà Nội": " (HN)"}).fillna(" (HCM)")
    left, right = st.columns(2)
    d = dist.sort_values("du", ascending=False)
    left.markdown("**Hình 1.** Tỷ lệ tin dư theo quận (≥ 100 tin)")
    left.pyplot(hbar(d.label, 100 * d.du, "%", [f"{v:.1%}" for v in d.du]))
    d = dist.sort_values("chenh_gia", ascending=False)
    right.markdown("**Hình 2.** Chênh giá/m² trung vị: mọi tin so với tin đại diện")
    right.pyplot(hbar(d.label, 100 * d.chenh_gia, "%", [f"{v:+.1%}" for v in d.chenh_gia]))

    s = summary(df, ["seller_hash"]).head(20)
    du = s.tin - s.can
    st.markdown("**Hình 3.** 20 tài khoản đăng nhiều nhất: cả thanh là số tin, phần đen là số tin dư")
    st.pyplot(hbar([f"TK {i + 1}" for i in range(len(s))], du, "số tin",
                   [f"{t:,} / {d:,}" for t, d in zip(s.tin, du)], total=s.tin))


def new_listing(df: pd.DataFrame) -> dict | None:
    c = st.columns(2)
    city = c[0].selectbox("Thành phố", sorted(df.region_name.dropna().unique()), key="n_city")
    areas = df[df.region_name == city].groupby("area_name")[["region_v2", "area_v2"]].first()
    area = c[1].selectbox("Quận", areas.index, key="n_area")
    with st.form("new"):
        c = st.columns(4)
        rooms = c[0].number_input("Phòng ngủ", 0, 10, 2)
        m2 = c[1].number_input("Diện tích (m²)", 10.0, 500.0, 55.0, step=0.5)
        price = c[2].number_input("Giá (tỷ)", 0.1, 200.0, 3.0, step=0.05)
        project = c[3].text_input("Dự án (nếu có)")
        subject = st.text_input("Tiêu đề")
        body = st.text_area("Mô tả", height=180)
        if not st.form_submit_button("Kiểm tra"):
            return None
    return {"list_id": NEW_ID, "region_v2": areas.region_v2[area], "area_v2": areas.area_v2[area],
            "rooms": rooms, "size": m2, "price": price * 1e9, "subject": subject, "body": body,
            "projectid": None, "pty_project_name": project.strip() or None, "floornumber": None,
            "block": None, "unitnumber": None, "seller_hash": "", "orig_list_time": time.time() * 1000}


def tab_check(df: pd.DataFrame):
    det = load_detector()
    mode = st.radio("Tin cần kiểm tra", ["Tin đã có (list_id)", "Dán tin mới"], horizontal=True)
    if mode == "Dán tin mới":
        listing = new_listing(df)
    else:
        s = st.text_input("list_id", key="check_id").strip()
        listing = det.attrs.loc[int(s)].to_dict() | {"list_id": int(s)} \
            if s.isdigit() and int(s) in det.attrs.index else None
        if s and listing is None:
            st.warning("Không tìm thấy list_id trong dữ liệu.")
    if listing is None:
        return

    with st.spinner("Đang chấm..."):
        res = det.query(listing)
    if res.empty:
        st.info("Không có tin nào qua blocking (cùng quận, cùng số phòng ngủ, diện tích lệch ≤ 3 m², "
                "giá lệch ≤ 15%), nên không có tin trùng.")
        return
    hit = res[res.dup]
    c = st.columns(4)
    c[0].metric("Ứng viên qua blocking", len(res))
    c[1].metric("Model báo trùng", len(hit))
    c[2].metric("Số cụm (căn) liên quan", hit.cluster_id.nunique())
    c[3].metric("Ngưỡng", f"{det.t:.3f}")
    st.dataframe(res[["list_id", "proba", "dup", "conflict", *FEATS[1:]]].round(3),
                 hide_index=True, width="stretch")

    best = res.list_id[0]
    st.markdown(f"**Tin giống nhất:** #{best}, xác suất {res.proba[0]:.3f} "
                f"({'trùng' if res.dup[0] else 'mâu thuẫn tầng/tòa/mã căn' if res.conflict[0] else 'không trùng'})")
    left, right = st.columns(2)
    if listing["list_id"] in df.index:
        show_listing(left, df.loc[listing["list_id"]])
    else:
        left.markdown(f"**{listing['subject']}**")
        left.caption("Tin mới")
        left.write(f"{listing['price'] / 1e9:.2f} tỷ · {listing['size']:g} m² · {listing['rooms']} PN")
        left.text(listing["body"])
    show_listing(right, df.loc[best])


def tab_clusters(df: pd.DataFrame, pairs: pd.DataFrame):
    c = st.columns(3)
    city = c[0].selectbox("Thành phố", ["Tất cả", *sorted(df.region_name.dropna().unique())])
    sub = df if city == "Tất cả" else df[df.region_name == city]
    area = c[1].selectbox("Quận", ["Tất cả", *sorted(sub.area_name.dropna().unique())])
    sub = sub if area == "Tất cả" else sub[sub.area_name == area]
    proj = c[2].selectbox("Dự án", ["Tất cả", *sorted(sub.project.dropna().unique())])
    sub = sub if proj == "Tất cả" else sub[sub.project == proj]

    g = sub[sub.n_cluster > 1].groupby("cluster_id")
    table = pd.DataFrame({
        "số tin": g.size(), "người đăng": g.seller_hash.nunique(),
        "dự án": g.project.first(), "quận": g.area_name.first(),
        "giá (tỷ)": g.price.agg(lambda p: f"{p.min() / 1e9:.2f}–{p.max() / 1e9:.2f}"),
        "m²": g.m2.agg(lambda m: f"{m.min():g}–{m.max():g}"),
    }).sort_values("số tin", ascending=False)
    st.caption(f"{len(table):,} cụm có từ 2 tin")
    if table.empty:
        return
    st.dataframe(table.head(200), width="stretch")

    cid = st.selectbox("Xem cụm", table.index,
                       format_func=lambda i: f"{i} · {table.loc[i, 'số tin']} tin · {table.loc[i, 'dự án'] or '—'}")
    members = df[df.cluster_id == cid]
    st.dataframe(members[["list_id", "is_rep", "subject", "price", "m2", "seller_hash", "posted"]]
                 .assign(price=lambda x: x.price / 1e9).rename(columns={"is_rep": "đại diện", "price": "giá (tỷ)"}),
                 hide_index=True, width="stretch")
    ids = set(members.list_id)
    inner = pairs[pairs.id_a.isin(ids) & pairs.id_b.isin(ids) & (pairs.dup == 1)]
    st.markdown(f"**Cặp model báo trùng trong cụm:** {len(inner)}")
    st.dataframe(inner[["id_a", "id_b", *FEATS]].sort_values("proba", ascending=False).round(3),
                 hide_index=True, width="stretch")
    if len(members) >= 2:
        c = st.columns(2)
        a = c[0].selectbox("Tin A", members.list_id, index=0)
        b = c[1].selectbox("Tin B", members.list_id, index=1)
        if a != b:
            compare(df, pairs, a, b)


def tab_pair(df: pd.DataFrame, pairs: pd.DataFrame):
    c = st.columns(2)
    a, b = c[0].text_input("list_id tin A"), c[1].text_input("list_id tin B")
    if a.strip().isdigit() and b.strip().isdigit():
        compare(df, pairs, int(a), int(b))


def tab_eval():
    for title, path in REPORTS.items():
        if Path(path).exists():
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Tin trùng Chợ Tốt Nhà", layout="wide")
    st.title("Phát hiện tin rao căn hộ trùng lặp trên Chợ Tốt Nhà")
    with st.spinner("Đang đọc dữ liệu..."):
        df, pairs = load_listings(), load_pairs()
    t = st.tabs(["Tổng quan", "Kiểm tra tin", "Cụm tin trùng", "So 2 tin", "Đánh giá model"])
    with t[0]:
        tab_overview(df)
    with t[1]:
        tab_check(df)
    with t[2]:
        tab_clusters(df, pairs)
    with t[3]:
        tab_pair(df, pairs)
    with t[4]:
        tab_eval()


main()