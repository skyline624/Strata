"""Tests ConvRot. `python test_convrot.py` (ou pytest). Le test sur poids réels est ignoré sans le checkpoint."""
import os
import sys

import torch

from convrot import ConvRotLinear, dequantize, group_size_for, hadamard, quantize_rowwise, rotate_blocks


def quantize_weight(w: torch.Tensor, g: int) -> ConvRotLinear:
    """quantize_int8_convrot_weight de comfy-kitchen : W_rot = W @ H^T par bloc, échelle par ligne = max|W_rot|/127."""
    out, k = w.shape
    h = hadamard(g)
    w_rot = (w.reshape(out, k // g, g) @ h.T).reshape(out, k)
    q, s = quantize_rowwise(w_rot)
    return ConvRotLinear(q, s, g)


def test_hadamard():
    for g in (4, 16, 64, 256):
        h = hadamard(g)
        assert torch.allclose(h, h.T)
        assert torch.allclose(h @ h, torch.eye(g), atol=1e-6), g
        assert h.abs().max() <= 1 / (g**0.5) + 1e-7  # entrées +-1/sqrt(g)


def test_group_rule():
    assert [group_size_for(k) for k in (3072, 8192, 1280, 256, 10920, 4096)] == [256, 256, 256, 256, 4, 256]


def test_exact_equals_dequant_matmul():
    torch.manual_seed(0)
    for out, k in ((96, 768), (40, 1280), (64, 256)):
        w = torch.randn(out, k)
        lin = quantize_weight(w, group_size_for(k))
        x = torch.randn(7, k)
        wd = lin.dequantized()
        # dequantification proche de W d'origine (erreur de quantification int8, ~1 % relatif)
        assert (wd - w).norm() / w.norm() < 0.02
        # mode (a) : (x @ H) @ (q*s)^T  ==  x @ W_deq^T  (identité, ne dépend que des erreurs fp32)
        y = lin(x, "exact")
        y_ref = x @ wd.T
        assert (y - y_ref).abs().max() / y_ref.abs().max() < 1e-5, (out, k)
        # les deux chemins quantifiés restent proches du chemin exact
        for mode, tol in (("w8a8", 0.03), ("w8a16", 1e-4)):
            ym = lin(x, mode)
            rel = (ym - y).norm() / y.norm()
            assert rel < tol, (mode, float(rel))


def test_rotation_preserves_norm():
    x = torch.randn(5, 1280)
    assert torch.allclose(rotate_blocks(x, 256).norm(dim=-1), x.norm(dim=-1), rtol=1e-5)
    assert torch.allclose(rotate_blocks(rotate_blocks(x, 256), 256), x, atol=1e-5)  # H H = I


def test_real_weights_if_present():
    root = os.environ.get("MAGI2_WEIGHTS", "/mnt/donnees/serveur-ia-dev/magi2/weights/magi2/diffusion_models")
    if not os.path.isdir(root):
        return
    from ckpt import Checkpoint

    ck = Checkpoint(root)
    lin = ck.linear("block.layers.2.attention.linear_proj")
    assert lin.g == 256 and lin.q.dtype == torch.int8 and lin.q.shape == (3072, 3072)
    x = torch.randn(4, 3072)
    y = lin(x, "exact")
    assert (y - x @ lin.dequantized().T).abs().max() / y.abs().max() < 1e-5
    print("poids réels : ok, |W| rms =", float(lin.dequantized().pow(2).mean().sqrt()))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    sys.exit(0)
