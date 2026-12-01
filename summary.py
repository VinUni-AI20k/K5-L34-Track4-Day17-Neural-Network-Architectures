"""Bảng tóm tắt results.csv: mỗi (model, config) một dòng, trung bình ± độ lệch chuẩn giữa các seed.

    python summary.py                 # đọc results.csv
    python summary.py other.csv

So sánh và chọn bằng VAL. Cột test đứng cuối, chỉ để báo cáo model bạn đã chọn.
"""
import csv, statistics, sys
from collections import defaultdict


def pct(xs):
    m = 100 * statistics.mean(xs)
    return f"{m:6.2f} ± {100 * statistics.stdev(xs):4.2f}" if len(xs) > 1 else f"{m:6.2f} (1 seed)"


def table(groups, title):
    print(f"\n{title}")
    print(f"{'model':8s} {'config':22s} {'params':>7s} {'n':>2s} {'val acc (%)':>16s} {'val shift4 (%)':>16s} "
          f"{'p95 ms':>7s} {'train s':>7s} {'test':>6s}")
    for (m, c), rs in sorted(groups.items(), key=lambda kv: -statistics.mean(float(r["val_acc"]) for r in kv[1])):
        sh = [float(r["val_shift4"]) for r in rs if r.get("val_shift4")]
        print(f"{m:8s} {c:22s} {int(rs[0]['params']):7,d} {len(rs):2d} "
              f"{pct([float(r['val_acc']) for r in rs]):>16s} {pct(sh) if sh else '–':>16s} "
              f"{statistics.median(float(r['p95_ms']) for r in rs):7.3f} "
              f"{statistics.mean(float(r['train_s']) for r in rs):7.1f} "
              f"{100 * statistics.mean(float(r['test_acc']) for r in rs):6.2f}")


def main(path="results.csv"):
    plain, perm = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(path)):
        (perm if r["permute"] == "1" else plain)[(r["model"], r.get("config", ""))].append(r)
    table(plain, "Ảnh thường, xếp theo val acc (chọn bằng val; cột test chỉ để báo cáo):")
    if perm:
        table(perm, "Shuffle test (--permute: pixel đã xáo), so với dòng cùng tên ở bảng trên:")
    print("\nval shift4 = val khi chữ số dịch phải 4 pixel (mục tiêu Bước 3). "
          "Chênh nhau ít hơn độ lệch chuẩn thì chưa nói được cái nào hơn.")


if __name__ == "__main__":
    main(*sys.argv[1:])
