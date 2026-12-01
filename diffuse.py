"""Train the tiny DDPM, then sample with 200, 20 and 5 network calls (same sampler, same seed) and time each.

    python diffuse.py --epochs 3            # writes samples_200.png, samples_20.png, samples_5.png, diffusion.csv
    python diffuse.py --epochs 3 --eta 0    # deterministic DDIM instead (compare the pictures)
"""
import argparse, csv, os, time
import torch
from torchvision.utils import save_image
from tinyarch.data import mnist, MEAN, STD
from tinyarch.diffusion import Schedule, TinyUNet, diffusion_loss, sample_ddim
from tinyarch.models import n_params


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sync(dev):
    """GPUs run asynchronously: without a sync the timer stops before the work is done."""
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--eta", type=float, default=1.0, help="1 = stochastic (DDPM-like), 0 = deterministic DDIM")
    ap.add_argument("--load", default=None, help="skip training: load tiny_unet.pt and only sample")
    ap.add_argument("--out", default="diffusion.csv")
    a = ap.parse_args()
    dev = pick_device(a.device)
    torch.manual_seed(a.seed)
    tr, _, _ = mnist("data", a.n_train, a.seed)
    sched, model = Schedule(a.T), TinyUNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * len(tr))
    print(f"TinyUNet {n_params(model):,} params on {dev}")
    t0 = time.perf_counter()
    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=dev)); a.epochs = 0
    for ep in range(a.epochs):
        model.train(); tot = n = 0
        for x, _ in tr:
            loss = diffusion_loss(model, x.to(dev), sched)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            tot += loss.item() * len(x); n += len(x)
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / n:.4f}", flush=True)
    train_s = time.perf_counter() - t0
    if not a.load:
        torch.save(model.state_dict(), "tiny_unet.pt")

    model.eval(); rows = []
    with torch.no_grad():                          # warm-up: first calls compile kernels
        for _ in range(3):
            model(torch.randn(64, 1, 28, 28, device=dev), torch.zeros(64, dtype=torch.long, device=dev))
    for nfe in (a.T, 20, 5):
        name, fn = str(nfe), (lambda nfe=nfe: sample_ddim(model, sched, 64, nfe, dev, eta=a.eta))
        torch.manual_seed(a.seed)
        sync(dev); t1 = time.perf_counter(); x = fn(); sync(dev); dt = time.perf_counter() - t1
        save_image((x.cpu() * STD + MEAN).clamp(0, 1), f"samples_{name}.png", nrow=8)
        rows.append(dict(sampler=f"ddim_eta{a.eta:g}", network_calls=nfe, batch=64, seconds_for_64=round(dt, 2),
                         ms_per_call=round(1e3 * dt / nfe, 1), params=n_params(model), seed=a.seed,
                         epochs=a.epochs, T=a.T, n_train=len(tr.dataset), train_s=round(train_s, 1),
                         device=dev, torch=torch.__version__))
        print(rows[-1])
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        if new: w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
