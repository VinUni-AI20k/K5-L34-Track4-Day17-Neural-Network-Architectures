"""Train một model trên MNIST và ghi thêm một dòng vào results.csv.

    python train.py --model raw_mlp                     # Bước 1: mạng thô, SGD viết tay
    python train.py --model cnn                         # Bước 2: CNN dùng conv2d() của bạn
    python train.py --model cnn --permute               # shuffle test: xáo pixel theo một hoán vị cố định
    python train.py --model cnn --head gap              # Bước 3: đổi MỘT núm mỗi lần ...
    python train.py --model lstm                        # ... hoặc đổi kiến trúc (rnn, lstm, gru, cnn_attn, vit, mamba)
    python train.py --model cnn --augment 2 --seed 1
"""
import argparse, csv, os, platform, random, statistics, time
import torch
import torch.nn.functional as F
from tinyarch.data import mnist, fixed_permutation, permute_pixels, shift, random_shift
from tinyarch.raw import cross_entropy, sgd_step
from tinyarch.models import MODELS, FAMILY, n_params

FIELDS = ["model", "config", "family", "seed", "permute", "n_train", "epochs", "params", "val_acc", "val_shift4", "test_acc",
          "shift2_acc", "shift4_acc", "train_s", "p50_ms", "p95_ms", "device", "torch"]


def set_seed(s):
    random.seed(s); torch.manual_seed(s)


@torch.no_grad()
def accuracy(model, loader, tf=lambda x: x):
    model.eval(); ok = n = 0
    for x, y in loader:
        ok += (model(tf(x)).argmax(1) == y).sum().item(); n += len(y)
    return ok / n


@torch.no_grad()
def latency_ms(model, runs=100, warmup=10):
    """Batch 1 on CPU, after warm-up. Report p50 and p95, not the mean."""
    model.eval(); x = torch.randn(1, 1, 28, 28); ts = []
    for i in range(warmup + runs):
        t0 = time.perf_counter(); model(x); dt = (time.perf_counter() - t0) * 1e3
        if i >= warmup: ts.append(dt)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * len(ts)) - 1]


def config_name(a):
    """Tên ngắn cho cấu hình, để mỗi dòng CSV nói rõ đã đổi gì."""
    if a.model != "cnn":
        c = "default"
    else:
        c = f"w{a.width}-{a.head}"
        if a.bn: c += "-bn"
        if a.dropout: c += f"-drop{a.dropout:g}"
    if a.augment: c += f"-aug{a.augment}"
    if a.epochs != 2: c += f"-ep{a.epochs}"
    if a.lr is not None: c += f"-lr{a.lr:g}"
    return c


def train_raw(model, tr, va, tf, a):
    """Bước 1: vòng train viết tay. forward -> loss -> backward -> sgd_step. Không optimizer."""
    lr = a.lr or 0.1
    params = list(model.parameters())
    for ep in range(a.epochs):
        for x, y in tr:
            loss = cross_entropy(model(tf(x)), y)     # TODO-1a + TODO-1b
            loss.backward()                           # autograd tính gradient cho W1, b1, W2, b2
            sgd_step(params, lr)                      # TODO-1c
        print(f"[raw_mlp seed={a.seed}] epoch {ep + 1}/{a.epochs} loss {loss.item():.3f} "
              f"val {accuracy(model, va, tf):.4f}", flush=True)


def train_adamw(model, tr, va, tf_train, tf, a):
    """Bước 2-4: cùng ý tưởng, nhưng dùng optimizer AdamW và lịch learning rate có sẵn của PyTorch."""
    lr = a.lr or 3e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=a.epochs * len(tr))
    for ep in range(a.epochs):
        model.train()
        for x, y in tr:
            loss = F.cross_entropy(model(tf_train(x)), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        print(f"[{a.model} {config_name(a)} seed={a.seed}] epoch {ep + 1}/{a.epochs} loss {loss.item():.3f} "
              f"val {accuracy(model, va, tf):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=None, help="subset size; default = all 55,000")
    ap.add_argument("--lr", type=float, default=None, help="mặc định: 0.1 cho raw_mlp (SGD), 3e-3 cho model khác (AdamW)")
    # núm vặn của CNN (Bước 3); model khác bỏ qua
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--head", choices=["flatten", "gap"], default="flatten")
    ap.add_argument("--bn", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--augment", type=int, default=0, help="random shift tối đa N pixel lúc train (TODO-3)")
    ap.add_argument("--permute", action="store_true", help="shuffle test: fixed pixel permutation")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    if a.model != "cnn" and (a.width != 8 or a.head != "flatten" or a.bn or a.dropout):
        ap.error(f"--width/--head/--bn/--dropout chỉ dành cho --model cnn (bạn chọn {a.model})")
    if a.model == "raw_mlp" and a.augment:
        ap.error("raw_mlp là mốc Bước 1; --augment dùng cho các model ở Bước 3")
    if a.permute and a.augment:
        ap.error("--augment cùng --permute không có nghĩa: dịch ảnh đã xáo pixel")

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    set_seed(a.seed)
    tr, va, te = mnist(a.data, a.n_train, a.seed)
    perm = fixed_permutation()
    tf = (lambda x: permute_pixels(x, perm)) if a.permute else (lambda x: x)

    knobs = dict(width=a.width, head=a.head, bn=a.bn, dropout=a.dropout)
    model = MODELS[a.model](**knobs)
    config = config_name(a)
    aug = (lambda x: random_shift(x, a.augment)) if a.augment else (lambda x: x)
    t0 = time.perf_counter()
    if a.model == "raw_mlp":
        train_raw(model, tr, va, tf, a)
    else:
        train_adamw(model, tr, va, lambda x: aug(tf(x)), tf, a)
    train_s = time.perf_counter() - t0

    row = dict(model=a.model, config=config, family=FAMILY[a.model], seed=a.seed, permute=int(a.permute),
               n_train=len(tr.dataset), epochs=a.epochs, params=n_params(model),
               val_acc=round(accuracy(model, va, tf), 4), test_acc=round(accuracy(model, te, tf), 4),
               train_s=round(train_s, 1), device="cpu", torch=torch.__version__)
    # shift test: dịch chữ số sang phải k pixel, chỉ lúc đánh giá (không có nghĩa khi đã xáo pixel).
    # val_shift4 trên tập val: dùng để CHỌN ở Bước 3. shift2/4_acc trên tập test: chỉ để báo cáo.
    row["val_shift4"] = "" if a.permute else round(accuracy(model, va, lambda x: shift(x, 4)), 4)
    for k in (2, 4):
        row[f"shift{k}_acc"] = "" if a.permute else round(accuracy(model, te, lambda x, k=k: shift(x, k)), 4)
    row["p50_ms"], row["p95_ms"] = (round(v, 3) for v in latency_ms(model))

    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new: w.writeheader()
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
