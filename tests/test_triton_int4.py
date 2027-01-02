"""Week 5: the fused Triton INT4 kernel must match the plain PyTorch Int4Linear.

Skipped without Triton and a CUDA GPU (so on a laptop). To check the maths on a Linux
machine with Triton but no GPU, run Triton's interpreter on the CPU (slow):

    TRITON_INTERPRET=1 pytest tests/test_triton_int4.py
"""

import os

import pytest
import torch
import torch.nn as nn

pytest.importorskip("triton")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if not (INTERPRET or torch.cuda.is_available()):
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
DEV = "cpu" if INTERPRET else "cuda"


def _rel_err(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _pair(n_in, n_out, bias, group_size, dtype):
    """The same quantized layer twice: (torch path, triton path)."""
    from nukvah.quant import Int4Linear

    torch.manual_seed(0)
    lin = nn.Linear(n_in, n_out, bias=bias).to(DEV, dtype)
    return [Int4Linear.from_linear(lin, group_size, kernel=k) for k in ("torch", "triton")]


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 2e-3)])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_matches_torch_path(group_size, bias, dtype, tol):
    # 896 = 1.75 loop steps, so this also covers the masked last step.
    ref, fused = _pair(896, 24, bias, group_size, dtype)
    x = torch.randn(2, 3, 896, device=DEV, dtype=dtype)           # [B, T, in]
    with torch.no_grad():
        a, b = fused(x), ref(x)
    assert a.shape == (2, 3, 24) and a.dtype == dtype
    assert _rel_err(a, b) < tol


def test_non_contiguous_input():
    ref, fused = _pair(128, 16, True, 32, torch.float32)
    x = torch.randn(3, 2, 128, device=DEV).transpose(0, 1)        # [2, 3, 128], strides out of order
    with torch.no_grad():
        assert _rel_err(fused(x), ref(x)) < 1e-5


def test_rejects_wrong_input_size():
    _, fused = _pair(128, 16, True, 32, torch.float32)
    with pytest.raises(ValueError, match="expected 128"):
        fused(torch.randn(1, 64, device=DEV))


def test_whole_model_matches(tiny_hf):
    from nukvah.model import load_from_hf
    from nukvah.quant import quantize_model

    ref, fused = [quantize_model(load_from_hf(tiny_hf, device=DEV), bits=4, group_size=32, kernel=k)
                  for k in ("torch", "triton")]
    ids = torch.randint(0, 512, (2, 5), device=DEV)
    with torch.no_grad():
        assert _rel_err(fused(ids), ref(ids)) < 1e-4
