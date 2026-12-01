"""Bước 3: chạy nhiều kiến trúc liền một lúc rồi in bảng tóm tắt.

    python run_all.py --models rnn lstm gru --seeds 0       # thử nhanh, seed 0
    python run_all.py --models lstm --seeds 1 2             # thêm seed cho model bạn chọn
"""
import argparse, subprocess, sys

DEFAULT = ["rnn", "lstm", "gru"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--augment", type=int, default=0)
    ap.add_argument("--shuffle-models", nargs="*", default=[])
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()
    extra = ["--epochs", str(a.epochs), "--out", a.out] + (["--n-train", str(a.n_train)] if a.n_train else []) + (["--augment", str(a.augment)] if a.augment else [])
    jobs = [(m, s, False) for m in a.models for s in a.seeds] + [(m, 0, True) for m in a.shuffle_models]
    for i, (m, s, p) in enumerate(jobs, 1):
        print(f"--- {i}/{len(jobs)} {m} seed {s}{' permuted' if p else ''}", flush=True)
        cmd = [sys.executable, "train.py", "--model", m, "--seed", str(s)] + extra + (["--permute"] if p else [])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    summarise(a.out)


def summarise(path):
    import summary
    summary.main(path)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        summarise(sys.argv[2])
    else:
        main()
