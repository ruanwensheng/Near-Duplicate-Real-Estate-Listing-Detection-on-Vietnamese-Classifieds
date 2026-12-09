"""
Chia tập cặp đã gán nhãn thành dev / test theo thành phần liên thông.

Input  : labels/pairs.csv (pair_id, id_a, id_b, label)
Process: 1. Dựng đồ thị: mỗi tin là 1 đỉnh, mỗi cặp đã gán nhãn là 1 cạnh.
         2. Tìm thành phần liên thông (union-find). Mọi cặp của cùng 1 thành phần
            vào cùng 1 tập, để không tin nào xuất hiện ở cả dev lẫn test.
         3. Gán thành phần lần lượt (nhiều cặp trùng trước) vào tập đang ít cặp trùng hơn,
            hòa thì vào tập ít cặp hơn -> 2 tập cân bằng cả số cặp lẫn số cặp trùng.
Output : labels/split.csv (pair_id, split); stdout: số cặp theo tập x nhãn.
         Test được đóng băng: chỉ dùng 1 lần để báo cáo kết quả cuối.

Chạy (từ thư mục gốc): python -X utf8 src\\label\\split.py
"""
import pandas as pd

OUT = "labels/split.csv"
SEED = 42


# ---------- Input ----------
def load_pairs() -> pd.DataFrame:
    return pd.read_csv("labels/pairs.csv").drop_duplicates("pair_id", keep="last")


# ---------- Process ----------
def components(pairs: pd.DataFrame) -> pd.Series:
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pairs.id_a, pairs.id_b):
        parent[find(a)] = find(b)
    return pairs.id_a.map(find)


def assign(pairs: pd.DataFrame) -> pd.Series:
    comp = pairs.assign(comp=components(pairs), pos=pairs.label.eq(1))
    stats = (comp.groupby("comp").agg(n=("pair_id", "size"), pos=("pos", "sum"))
             .sample(frac=1, random_state=SEED)                  # hòa thì thứ tự ngẫu nhiên cố định
             .sort_values(["pos", "n"], ascending=False, kind="stable"))
    load = {"dev": [0, 0], "test": [0, 0]}                        # [số cặp trùng, số cặp]
    split = {}
    for c, r in stats.iterrows():
        s = min(load, key=lambda k: (load[k][0], load[k][1]) if r.pos else (load[k][1],))
        split[c] = s
        load[s][0] += r.pos
        load[s][1] += r.n
    return comp.comp.map(split)


# ---------- Output ----------
def main():
    pairs = load_pairs()
    pairs["split"] = assign(pairs)
    pairs[["pair_id", "split"]].to_csv(OUT, index=False)
    label = pairs.label.map({1: "duplicate", 0: "not_duplicate", -1: "unsure"})
    print(pd.crosstab(pairs.split, label, margins=True))


if __name__ == "__main__":
    main()