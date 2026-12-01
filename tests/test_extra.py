"""TODO-A attention, TODO-M selective scan (Bước 3, khi bạn chọn cnn_attn / vit / mamba) và TODO-D1/D2 diffusion (Bước 4).
Run: python tests/test_extra.py"""
import math, os, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tinyarch.attention import attention
from tinyarch.mamba import selective_scan
from tinyarch.diffusion import Schedule, q_sample, diffusion_loss


def test_attention_is_hand_written():
    import inspect
    body = inspect.getsource(attention).split('"""')[-1]
    assert "scaled_dot_product_attention" not in body and "MultiheadAttention" not in body, \
        "attention() gọi lại hàm có sẵn của PyTorch: bài này yêu cầu tự viết"


def test_attention_matches_pytorch():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    assert torch.allclose(attention(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-5)


def test_attention_rows_are_averages():
    # if every value is the same vector, any weighting must return that vector
    q, k = torch.randn(1, 1, 4, 8), torch.randn(1, 1, 4, 8)
    v = torch.ones(1, 1, 4, 8) * 3.0
    assert torch.allclose(attention(q, k, v), v, atol=1e-5)


def _scan_reference(x, delta, A, B, C, D):
    b, T, d = x.shape
    y = torch.zeros(b, T, d)
    for bi in range(b):
        for c in range(d):
            h = torch.zeros(A.shape[1])
            for t in range(T):
                h = torch.exp(delta[bi, t, c] * A[c]) * h + delta[bi, t, c] * B[bi, t] * x[bi, t, c]
                y[bi, t, c] = (C[bi, t] * h).sum() + D[c] * x[bi, t, c]
    return y


def test_selective_scan_matches_loop():
    torch.manual_seed(0)
    b, T, d, N = 2, 6, 3, 4
    x, delta = torch.randn(b, T, d), F.softplus(torch.randn(b, T, d))
    A, B, C, D = -torch.rand(d, N) - 0.1, torch.randn(b, T, N), torch.randn(b, T, N), torch.randn(d)
    assert torch.allclose(selective_scan(x, delta, A, B, C, D), _scan_reference(x, delta, A, B, C, D), atol=1e-5)


def test_selective_scan_forgets_with_large_delta():
    # large Δ with A < 0 => exp(ΔA) ~ 0: the state forgets everything before (a "reset")
    b, T, d, N = 1, 3, 1, 2
    x = torch.tensor([[[5.0], [0.0], [0.0]]])
    delta = torch.tensor([[[1.0], [50.0], [1.0]]])
    A, B, C, D = -torch.ones(d, N), torch.ones(b, T, N), torch.ones(b, T, N), torch.zeros(d)
    y = selective_scan(x, delta, A, B, C, D)
    assert y[0, 0, 0] > 1 and abs(y[0, 2, 0]) < 1e-6


def test_q_sample_endpoints_and_variance():
    s = Schedule(200)
    x0 = torch.ones(20000, 1, 1, 1)
    noise = torch.randn_like(x0)
    xt0 = q_sample(x0, torch.zeros(20000, dtype=torch.long), noise, s)
    assert torch.allclose(xt0.mean(), torch.tensor(1.0), atol=0.02)          # t=0: almost the data
    xT = q_sample(x0, torch.full((20000,), 199), noise, s)
    assert abs(xT.mean().item()) < 0.03 and abs(xT.std().item() - 1) < 0.03  # t=T: almost N(0, 1)


def test_diffusion_loss_is_noise_prediction():
    # a "network" that returns zeros must score E||eps||^2 = 1
    torch.manual_seed(0)
    zero = lambda x, t: torch.zeros_like(x)
    loss = diffusion_loss(zero, torch.randn(4096, 1, 4, 4), Schedule(200))
    assert abs(loss.item() - 1.0) < 0.05


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
