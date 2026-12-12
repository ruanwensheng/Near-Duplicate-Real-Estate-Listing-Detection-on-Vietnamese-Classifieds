"""
Kiểm tra regex tầng có bỏ sót không.

Input  : data/extracted.parquet (extract.py), data/snapshots/*/*.parquet
Process: 1. Lấy các tin VẪN thiếu tầng sau trích xuất
         2. Tìm từ khoá liên quan tầng theo cách rất lỏng (tầng, lầu, floor, T + số)
         3. Lấy ngẫu nhiên 30 tin có từ khoá, cắt đoạn văn quanh từ khoá để đọc
Output : stdout: tỷ lệ tin thiếu tầng nhưng có từ khoá + 30 đoạn văn mẫu

Chạy (từ thư mục gốc): python -X utf8 src\\extract\\check_floor_miss.py
"""
import re

import duckdb
import pandas as pd

KEYWORD = r"tầng|tang|lầu|lau|floor|\bt\d{1,2}\b"
N_SAMPLE, SEED = 30, 42


# ---------- Input ----------
def load() -> pd.DataFrame:
    text = duckdb.connect().sql("""
        SELECT list_id, lower(coalesce(subject, '') || ' ' || coalesce(body, '')) AS t FROM (
            SELECT *, row_number() OVER (PARTITION BY list_id ORDER BY crawl_date DESC) rn
            FROM read_parquet('data/snapshots/*/*.parquet', hive_partitioning = true,
                              union_by_name = true))
        WHERE rn = 1
    """).df()
    return text.merge(pd.read_parquet("data/extracted.parquet"), on="list_id")


# ---------- Process ----------
def missed(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    miss = df[df.floor == ""]
    return miss, miss[miss.t.str.contains(KEYWORD, regex=True)]


def snippet(text: str) -> str:
    m = re.search(rf".{{0,40}}(?:{KEYWORD}).{{0,40}}", text, flags=re.S)
    return m.group(0).replace("\n", " ") if m else ""


# ---------- Output ----------
def main():
    miss, hit = missed(load())
    print(f"thiếu tầng: {len(miss)} | có từ khoá tầng: {len(hit)} ({len(hit) / len(miss):.1%})\n")
    for t in hit.t.sample(min(N_SAMPLE, len(hit)), random_state=SEED):
        print("-", snippet(t))


if __name__ == "__main__":
    main()


"""
(wm) PS E:\DM_2026.1> python -X utf8 src\\extract\\check_floor_miss.py
thiếu tầng: 10195 | có từ khoá tầng: 3388 (33.2%)

- o tây hồ | 70m² | sổ đỏ lâu dài tòa e2, tầng trung – d’ el dorado tây hồ, căn hộ rộn
- chỉ : 3,450 tỷ ✈️ dt : 48m thông thuỷ - tầng trung cao  full đồ nội thất , pháp lý c
- t :  81 m2, 2pn, 2wc, giá : 3.7 tỷ/căn  tầng cao, thoáng mát, nhà mới đẹp, ( có sổ h
- n 3ngủ 100m2 🔥 ❌ full nội thất cơ bản ✔️tầng trung view hồ ngọc trai siêu đẹp 💵💵💵 gi
- 4,2 tỷ  📌 giá thực tế phụ thuộc mã căn, tầng, hướng view và chính sách từng thời điể
- , 2pn, có sân vườn chính chủ bán căn hộ tầng trệt vị trí vàng thuận tiện đi lại tận
- 2n+1 góc  rẻ 🔥🔥🔥 full đồ nội thất đẹp.  tầng trung  giá :  nhỉnh 3tỷ.  📞📞📞ac lh  097
-  2 - 104m2 - 3pn 2wc - 4,9 tỷ - hdmb -  lầu trung chung cư phúc yên 2 tọa lạc tại 3
- triệu view sông mặt tiền phạm thế hiển, tầng đẹp - pháp lý: đã có sổ hồng, căn thươn
- á đẹp, căn đẹp!** 💎  🏢 căn studio m²  🌳 tầng trung – bc tb thoáng mát  🛋️ nội thất:
-  ✅ căn hộ cao cấp mới 100% , toà nhà 25 tầng nổi 3 tầng hầm 8 thang máy , có nội thấ
- đẹp , xịn xò 🌿🌿🌿 🌸diện tích 83m2  🌸view tầng trung hướng cực đẹp  🌸nội thất cơ bản n
- chính chủ bán căn 2pn lầu cao view trực diện sông chính chủ cần b
- bán 8chdv ngay chợ bà chiểu hẽm 4.5 5 tầng x87m2 8pn8wwc + vị trí: kế bên chợ bà c
- n:  thông tin chi tiết: ❌ topaz elite - tầng mười mấy, view xéo hồ bơi  -85m2 3pn 2w
- art city - 80m2 🏡 cần bán căn góc 3pn – tầng trung ánh sáng ngập tràn vinhomes smart
- p như hình – xách vali về ở! 🔥  📍 gs1 – tầng trung 🏡 3n2vs – full nội thất 🌿 ban côn
- p căn hộ botanica premier- cdt novaland tầng thấp  - diện tích: 74m2  đầy đủ nội thấ
- ễn biểu p1 quận 5 - giá 3,5tỷ - căn góc lầu cao dt 55m2 (thông thuỷ trong sổ, dt th
- giữ dòng tiền. * nhiều căn view thoáng, tầng đẹp, nhà mới. * hỗ trợ xem nhà thực tế
- giá- đúng diện tích - diện tích: 75 m2, tầng cao, có bancong - 2 phòng ngủ (2 phòng
-  dài, 3pn, 1wc, full nội thất chỉ về ở, tầng thấp an toàn pccc, toà nhà có sảnh đón
-  biên - 33tr/m2 có sẵn sổ đỏ toà nhà 12 tầng  sổ đỏ 71m2 - 2.6 tỷ - giá khá hợp lý.
- bán căn hộ vinhomes ocean park 48m2 tầng thấp ⚡️bán 1n+ diện tích to 48m ⚡️tầng
- hực tế có thể chênh lệch tùy diện tích, tầng, hướng và tình trạng từng căn.  📜 căn h
- bán căn hộ 2 ngủ the matrix one, 88m2, tầng 3x 2 ngủ the matrix one diện tích 88m2
-  l345 ciputra dt 114m, 3pn, 2wc  căn hộ tầng thấp, diện tích các phòng lớn.  hướng n
- 🛋 full nội thất gỗ 🌬 ban công đông bắc, tầng 2x   📕 sổ hồng sẵn, pháp lý rõ ràng.  💰
-  – 2pn full nội thất | 6,5 tỷ  🏡 căn hộ tầng trung – sunshine sky city 📐 diện tích:
- ,05 tỷ btp – 1pn+ masteri centre point, tầng cao view công viên 36ha, đã có sổ hồng!


THÊM FEATURE floor_band, nói về độ cao của tầng !
"""    