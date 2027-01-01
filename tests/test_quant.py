"""Week 3: quantization tests. Quality on the real model is measured with
bench/perplexity.py; these only check the mechanics."""

import pytest
import torch
import torch.nn as nn


def test_int4_pack_roundtrip():
    from nukvah.quant import pack_int4, unpack_int4

    q = torch.randint(-8, 8, (6, 32), dtype=torch.int8)
    packed = pack_int4(q)
    assert packed.dtype == torch.uint8 and packed.shape == (6, 16)
    assert torch.equal(unpack_int4(packed), q)


def _rel_err(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_int8_linear_close_to_fp():
    from nukvah.quant import Int8Linear

    torch.manual_seed(0)
    lin = nn.Linear(128, 64)
    q = Int8Linear.from_linear(lin)
    assert q.weight_q.dtype == torch.int8
    x = torch.randn(4, 10, 128)
    with torch.no_grad():
        assert _rel_err(q(x), lin(x)) < 0.01


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_int4_linear_close_to_fp(group_size):
    from nukvah.quant import Int4Linear

    torch.manual_seed(0)
    lin = nn.Linear(128, 64)
    q = Int4Linear.from_linear(lin, group_size=group_size)
    assert q.weight_packed.dtype == torch.uint8
    x = torch.randn(4, 10, 128)
    with torch.no_grad():
        assert _rel_err(q(x), lin(x)) < 0.15


@pytest.mark.parametrize("bits", [8, 4])
def test_quantize_model_shrinks_and_still_works(tiny_hf, bits):
    from nukvah.model import load_from_hf
    from nukvah.quant import model_size_mb, quantize_model

    fp = load_from_hf(tiny_hf)
    q = quantize_model(load_from_hf(tiny_hf), bits=bits, group_size=32)
    assert not any(type(m) is nn.Linear for m in q.layers.modules())
    assert model_size_mb(q) < model_size_mb(fp)
    ids = torch.randint(0, 512, (1, 10))
    with torch.no_grad():
        assert torch.isfinite(q(ids)).all()
        assert _rel_err(q(ids), fp(ids)) < (0.05 if bits == 8 else 0.5)  # random tiny weights are harsh on int4


def test_kernel_option_is_checked():
    from nukvah.quant import Int4Linear, quantize_model

    with pytest.raises(ValueError, match="kernel must be"):
        Int4Linear(64, 8, group_size=32, kernel="cuda")
    with pytest.raises(ValueError, match="only exists for bits=4"):
        quantize_model(nn.Module(), bits=8, kernel="triton")
