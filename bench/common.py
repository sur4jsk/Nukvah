"""Shared helpers for benchmark scripts (plumbing)."""

import datetime as dt
import json
import pathlib
import subprocess

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "bench.jsonl"

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def device_name(device: str) -> str:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def append_row(row: dict) -> None:
    """Append one result to results/bench.jsonl. Never delete rows: this is your lab notebook."""
    row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "commit": git_commit(), **row}
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def load_models(model_name: str, impl: str, dtype: torch.dtype, device: str, quant: str = "none", group_size: int = 128,
                kernel: str = "torch"):
    """Returns (model, tokenizer). impl='hf' gives the HF model, anything else gives yours."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    hf = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    if impl == "hf":
        if quant != "none":
            raise SystemExit("--quant only applies to your implementation")
        return hf.to(device).eval(), tok

    from nukvah.model import load_from_hf

    model = load_from_hf(hf, dtype=dtype, device=device)
    del hf
    if quant != "none":
        from nukvah.quant import quantize_model

        model = quantize_model(model, bits=8 if quant == "int8" else 4, group_size=group_size, kernel=kernel)
    return model, tok
