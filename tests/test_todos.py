"""Kiểm tra TODO của Bước 1-3. Chạy: python tests/test_todos.py   (hoặc python -m pytest -q tests/test_todos.py)"""
import inspect, os, re, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tinyarch.raw import RawMLP, cross_entropy, sgd_step
from tinyarch.conv import conv2d, CNN
from tinyarch.data import random_shift, MEAN, STD

BG = (0 - MEAN) / STD


def _no_shortcut(fn, banned):
    """Bài này là tự viết: TODO không được gọi lại hàm có sẵn của PyTorch."""
    src = inspect.getsource(fn)
    body = src.split('"""')[-1] if src.count('"""') >= 2 else src
    for b in banned:
        assert not re.search(b, body), f"{fn.__name__} dùng {b.replace(chr(92), '')}: bài này yêu cầu tự viết"


def test_0_no_library_shortcuts():
    _no_shortcut(RawMLP.forward, [r"F\.linear", r"nn\.Linear"])
    _no_shortcut(cross_entropy, [r"cross_entropy\(", r"nll_loss", r"log_softmax"])
    _no_shortcut(sgd_step, [r"optim"])
    _no_shortcut(conv2d, [r"conv2d\(", r"nn\.Conv2d"])


def test_1a_forward_shape_and_math():
    torch.manual_seed(0)
    m = RawMLP(hidden=16)
    x = torch.randn(5, 1, 28, 28)
    try:
        out = m(x)
    except NotImplementedError:
        raise
    except RuntimeError as e:
        raise AssertionError(f"forward lỗi shape ({e}). x vào có shape (B, 1, 28, 28): duỗi thành (B, 784) trước khi nhân W1") from None
    assert out.shape == (5, 10), f"logits phải có shape (5, 10), nhận {tuple(out.shape)}"
    ref = torch.relu(x.reshape(5, -1) @ m.W1 + m.b1) @ m.W2 + m.b2
    assert torch.allclose(out, ref, atol=1e-5), "forward chưa đúng relu(x·W1 + b1)·W2 + b2"


def test_1b_cross_entropy_matches_pytorch():
    torch.manual_seed(0)
    logits, y = torch.randn(8, 10) * 5, torch.randint(0, 10, (8,))
    got = cross_entropy(logits, y)
    assert got.dim() == 0, "loss phải là MỘT số (trung bình trên batch)"
    assert torch.allclose(got, F.cross_entropy(logits, y), atol=1e-5), "khác F.cross_entropy"
    big = torch.tensor([[1000.0, 0.0]]), torch.tensor([1])
    assert torch.isfinite(cross_entropy(*big)), "logits lớn cho inf/nan: dùng logsumexp thay vì exp rồi chia"


def test_1c_sgd_step_moves_against_gradient():
    w = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    (w ** 2).sum().backward()                       # grad = 2w = [2, -4]
    sgd_step([w], lr=0.1)
    assert torch.allclose(w.detach(), torch.tensor([0.8, -1.6])), "w mới phải là w - lr * grad"
    assert w.grad is None or float(w.grad.abs().sum()) == 0, "nhớ xoá gradient sau khi cập nhật"


def test_2_conv2d_matches_pytorch():
    torch.manual_seed(0)
    for (B, Ci, Co, H, W, k, p) in [(2, 1, 4, 28, 28, 3, 1), (3, 5, 7, 9, 11, 3, 1), (1, 2, 3, 8, 8, 5, 0)]:
        x, w, b = torch.randn(B, Ci, H, W), torch.randn(Co, Ci, k, k), torch.randn(Co)
        ref = F.conv2d(x, w, b, padding=p)
        try:
            got = conv2d(x, w, b, padding=p)
        except NotImplementedError:
            raise
        except RuntimeError as e:
            raise AssertionError(f"conv2d lỗi ({e}) với k={k}, padding={p}. Kiểm tra: bias phải có shape (C_out, 1) "
                                 f"để cộng vào (B, C_out, L); H_out = H + 2*padding - k + 1, không phải H") from None
        assert got.shape == ref.shape, f"shape {tuple(got.shape)} khác {tuple(ref.shape)} (k={k}, padding={p})"
        assert torch.allclose(got, ref, atol=1e-4), f"giá trị khác F.conv2d (C_in={Ci}, C_out={Co}, k={k})"


def test_2_cnn_runs():
    for kw in [{}, {"head": "gap"}, {"bn": True, "dropout": 0.1, "width": 16}]:
        assert CNN(**kw)(torch.randn(2, 1, 28, 28)).shape == (2, 10)


def test_3_random_shift():
    torch.manual_seed(0)
    x = torch.full((64, 1, 28, 28), BG)
    x[:, :, 12:16, 12:16] = 3.0                     # một ô sáng ở giữa
    out = random_shift(x, 2)
    assert out.shape == x.shape, "shape phải giữ nguyên (B, 1, 28, 28)"
    assert torch.equal(random_shift(x, 0), x), "max_px = 0 thì không đổi gì"
    pos = {tuple((o[0] > 1).nonzero()[0].tolist()) for o in out}
    assert len(pos) > 1, "mọi ảnh dịch giống nhau: mỗi ảnh phải có (dx, dy) riêng"
    assert all(abs(r - 12) <= 2 and abs(c - 12) <= 2 for r, c in pos), "dịch quá max_px"
    assert not (out == 0).any(), "phần lộ ra phải là màu nền (BG = (0 - MEAN) / STD), không phải 0"
    assert torch.allclose((out > 1).sum((1, 2, 3)).float(), torch.full((64,), 16.0)), "ô sáng bị cắt mất hoặc nhân đôi"


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
