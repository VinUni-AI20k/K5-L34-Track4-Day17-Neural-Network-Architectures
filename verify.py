"""Kiểm tra bài nộp trước khi nộp.

    python verify.py              # PASS / FAIL từng mục, vài giây
    python verify.py --rerun 2    # thêm: train lại 2 dòng ngẫu nhiên của results.csv và so số (giảng viên cũng chạy lệnh này)

Không chấm nội dung báo cáo (giảng viên đọc). Mã thoát 0 khi mọi mục PASS.
"""
import csv, os, random, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "w8-flatten"
results = []


def item(name, ok, why=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {why}" if why else ""))


def read_csv(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# 1. TODO tests
r = subprocess.run([sys.executable, os.path.join(HERE, "tests", "test_todos.py")],
                   capture_output=True, text=True, cwd=HERE)
fails = [l for l in r.stdout.splitlines() if l.startswith("FAIL")]
item("TODO-1/2/3 (tests/test_todos.py)", r.returncode == 0,
     "; ".join(fails) or (r.stderr.strip().splitlines() or ["lỗi khi chạy test"])[-1] if r.returncode else "")

# 2. results.csv
rows = read_csv("results.csv")
if rows is None:
    item("results.csv", False, "chưa có file; chạy python train.py ... (README Bước 1-3)")
else:
    plain = [x for x in rows if x["permute"] == "0"]
    seeds = lambda m, c: {x["seed"] for x in plain if x["model"] == m and x["config"] == c}
    miss = sorted({"0", "1", "2"} - seeds("raw_mlp", "default"))
    item("Bước 1: raw_mlp đủ 3 seed", not miss, "thiếu seed " + ", ".join(miss) if miss else "")
    miss = sorted({"0", "1", "2"} - seeds("cnn", BASE))
    item(f"Bước 2: cnn gốc ({BASE}) đủ 3 seed", not miss, "thiếu seed " + ", ".join(miss) if miss else "")
    perm = {x["model"] for x in rows if x["permute"] == "1"}
    miss = [m for m in ("raw_mlp", "cnn") if m not in perm]
    item("Bước 2: shuffle test cho raw_mlp và cnn", not miss, "thiếu --permute cho " + ", ".join(miss) if miss else "")
    base = {("raw_mlp", "default"), ("cnn", BASE)}
    tried = sorted({f'{x["model"]}:{x["config"]}' for x in plain} - {f"{m}:{c}" for m, c in base})
    item("Bước 3: thử ít nhất 3 thay đổi (núm CNN hoặc kiến trúc khác)", len(tried) >= 3,
         f"mới có {len(tried)}: {', '.join(tried) or 'chưa có'}" if len(tried) < 3 else ", ".join(tried))
    other = sorted({t.split(":")[0] for t in tried} - {"cnn", "raw_mlp"})
    item("Bước 3: có ít nhất một kiến trúc khác CNN", bool(other),
         "thử ví dụ python train.py --model lstm" if not other else ", ".join(other))
    final = [t for t in tried if seeds(*t.split(":", 1)) >= {"0", "1", "2"}]
    item("Bước 3: cấu hình bạn chọn chạy đủ 3 seed", bool(final),
         "chạy cấu hình chọn với --seed 0, 1, 2" if not final else ", ".join(final))
    keys = [(x["model"], x["config"], x["seed"], x["permute"]) for x in rows]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    item("results.csv: không có dòng trùng", not dup,
         f"{len(dup)} lần chạy bị ghi hơn 1 lần, ví dụ {dup[0]}; xoá dòng thừa" if dup else "")
    n = {x["n_train"] for x in rows}
    item("results.csv: cùng n_train", len(n) == 1,
         f"có {len(n)} giá trị {sorted(n)}: so sánh không công bằng" if len(n) > 1 else "")

# 3. report
rep = os.path.join(HERE, "report.md")
txt = open(rep, encoding="utf-8").read() if os.path.exists(rep) else ""
item("report.md có số đo", len(re.findall(r"\d+\.\d+", txt)) >= 8,
     "" if len(re.findall(r"\d+\.\d+", txt)) >= 8 else
     "chưa có report.md" if not txt else "báo cáo cần số từ CSV (ít nhất vài con số dạng 98.12 ± 0.10)")

# 4. tùy chọn: train lại vài dòng và so
if "--rerun" in sys.argv and rows:
    n = int(sys.argv[sys.argv.index("--rerun") + 1])
    pat = re.compile(r"w(\d+)-(flatten|gap)(-bn)?(?:-drop([\d.e-]+))?(?:-aug(\d+))?(?:-ep(\d+))?(?:-lr([\d.e-]+))?$")
    pat_other = re.compile(r"default(?:-aug(\d+))?(?:-ep(\d+))?(?:-lr([\d.e-]+))?$")
    for r in random.sample(rows, min(n, len(rows))):
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--model", r["model"], "--seed", r["seed"],
               "--epochs", r["epochs"]]
        if r["n_train"] != "55000": cmd += ["--n-train", r["n_train"]]
        if r["permute"] == "1": cmd += ["--permute"]
        m = (pat if r["model"] == "cnn" else pat_other).match(r["config"])
        if not m:
            item(f"chạy lại {r['model']} {r['config']} seed {r['seed']}", False, "config không đọc được"); continue
        if r["model"] == "cnn":
            w, head, bn, drop, aug, _, lr = m.groups()
            cmd += ["--width", w, "--head", head] + (["--bn"] if bn else []) + (["--dropout", drop] if drop else [])
        else:
            aug, _, lr = m.groups()
        cmd += (["--augment", aug] if aug else []) + (["--lr", lr] if lr else [])
        out = os.path.join(tempfile.mkdtemp(), "rerun.csv")
        subprocess.run(cmd + ["--out", out], cwd=HERE, capture_output=True)
        new = read_csv(out) if os.path.exists(out) else None
        name = f"chạy lại {r['model']} {r['config']} seed {r['seed']}{' --permute' if r['permute'] == '1' else ''}"
        if not new:
            item(name, False, "train.py lỗi"); continue
        d = abs(float(new[0]["val_acc"]) - float(r["val_acc"]))
        item(name, d <= 0.003, f"val_acc CSV {r['val_acc']} vs chạy lại {new[0]['val_acc']}")

# 5. Bước 4 (tùy chọn)
d = read_csv("diffusion.csv")
if d is not None:
    calls = {x["network_calls"] for x in d}
    item("Bước 4 diffusion: 200 / 20 / 5 lần gọi", {"200", "20", "5"} <= calls)
else:
    print("[ -- ] Bước 4 (tùy chọn): chưa làm")

print(f"\n{sum(results)}/{len(results)} mục PASS. Báo cáo một trang: giảng viên đọc và chấm.")
sys.exit(0 if all(results) else 1)
