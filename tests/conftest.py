"""Shared test fixtures (plumbing).

The tests compare your code against Hugging Face's Qwen2 implementation on a TINY
randomly-initialised model, so they run in seconds on a laptop CPU. The real 0.5B
model is only used when NUKVAH_REAL=1 (do that on Kaggle).
"""

import os

import pytest
import torch

REAL = os.environ.get("NUKVAH_REAL") == "1"
REAL_MODEL = os.environ.get("NUKVAH_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


def tiny_hf_config():
    from transformers import Qwen2Config

    cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=192,  # divisible by int4 group sizes 32/64
        num_hidden_layers=2,
        num_attention_heads=4,  # H = 4
        num_key_value_heads=2,  # Hkv = 2  -> GQA with 2 query heads per kv head
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        initializer_range=0.1,  # bigger than default so greedy argmax isn't a coin flip
        attn_implementation="eager",
    )
    # transformers 4.x uses rope_theta, 5.x uses rope_parameters; set both.
    cfg.rope_theta = 10_000.0
    if getattr(cfg, "rope_parameters", None) is not None:
        cfg.rope_parameters = {"rope_type": "default", "rope_theta": 10_000.0}
    return cfg


@pytest.fixture(scope="session")
def tiny_hf():
    from transformers import Qwen2ForCausalLM

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(tiny_hf_config()).eval()
    # Random biases too, so a missing q/k/v bias actually changes the output.
    with torch.no_grad():
        for layer in model.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                proj.bias.normal_(0, 0.1)
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.weight.normal_(1.0, 0.1)
    return model


@pytest.fixture(scope="session")
def tiny_model(tiny_hf):
    from nukvah.model import load_from_hf

    return load_from_hf(tiny_hf)


@pytest.fixture
def prompt_ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 512, (1, 12), generator=g)
