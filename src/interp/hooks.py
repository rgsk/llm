"""Read a trained model's activations with torch forward hooks."""

import sys
from pathlib import Path
from types import SimpleNamespace as namespace
from typing import Protocol

# src/tokenizer.py shadows src/video/tokenizer.py on the shared path; src/video wins here
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video"))

import numpy as np
import torch
from torch import Tensor

from backend import USE_TORCH
from checkpoint import latest_ckpt, load_checkpoint
from gpt import GPT
from paths import DATA_ROOT
from tokenizer import OurBPETokenizer, tokenizer_for

assert USE_TORCH, "hooks need torch's nn.Module (VIDEO_BACKEND=torch)"


def load_tinystories(device: str = "cuda") -> tuple[GPT, OurBPETokenizer]:
    """The 27M TinyStories base, in eval mode, with its tokenizer."""
    model, _ = load_checkpoint(latest_ckpt("tinystories"), device)
    return model.eval(), tokenizer_for("tinystories_eot")


def val_rows(n: int, T: int = 512, device: str = "cuda") -> Tensor:
    """The first n * (T + 1) TinyStories val tokens as rows [n, T + 1]: inputs [:, :-1], targets
    [:, 1:]. Rows run across story boundaries, as in pretraining."""
    val = np.fromfile(DATA_ROOT / "tinystories_eot" / "val.bin", dtype=np.uint16)
    rows = val[: n * (T + 1)].astype(np.int64).reshape(n, T + 1)
    return torch.from_numpy(rows).to(device)


class Cache(Protocol):  # what run_with_cache returns
    logits: Tensor  # [B, T, V]
    embed: Tensor  # [B, T, E]
    attn: list[Tensor]  # n_layer x [B, T, E]
    ffn: list[Tensor]
    final: Tensor


@torch.no_grad()
def run_with_cache(model: GPT, idx: Tensor) -> Cache:
    """One forward pass, keeping every write into the residual stream, each [B, T, E]."""
    acts: dict[str, Tensor] = {}

    def save_out(name):
        def hook(module, args, out):
            acts[name] = out

        return hook

    def save_in(name):
        def hook(module, args):
            acts[name] = args[0]

        return hook

    handles = [
        model.blocks[0].register_forward_pre_hook(save_in("embed")),
        model.ln_f.register_forward_pre_hook(save_in("final")),
    ]
    for i, block in enumerate(model.blocks):
        handles.append(block.attn.register_forward_hook(save_out(f"attn{i}")))
        handles.append(block.ffwd.register_forward_hook(save_out(f"ffn{i}")))
    try:
        logits = model(idx)
        assert isinstance(logits, Tensor)  # no use_cache, so no tuple
    finally:
        for h in handles:
            h.remove()

    n = len(model.blocks)
    return namespace(
        logits=logits,
        embed=acts["embed"],
        attn=[acts[f"attn{i}"] for i in range(n)],
        ffn=[acts[f"ffn{i}"] for i in range(n)],
        final=acts["final"],  # residual stream entering ln_f
    )


def decompose(cache: Cache) -> namespace:
    """Every write into the residual stream, in order: embed, attn0, ffn0, attn1, ..."""
    names, parts = ["embed"], [cache.embed]
    for i, (a, f) in enumerate(zip(cache.attn, cache.ffn, strict=True)):
        names += [f"attn{i}", f"ffn{i}"]
        parts += [a, f]
    return namespace(names=names, stack=torch.stack(parts))  # stack [C, B, T, E]


if __name__ == "__main__":
    from nbtools import show

    model, tok = load_tinystories()
    idx = torch.tensor(
        [tok.encode("Once upon a time, there was a little")], device="cuda"
    )
    cache = run_with_cache(model, idx)
    components = decompose(cache)
    show(
        idx.shape,
        cache.final.shape,
        components.stack.shape,
        components.names,
        f"max |sum - final|: {(components.stack.sum(0) - cache.final).abs().max():.2e}",
        f"write norms at last token: { ({n: round(v, 1) for n, v in zip(components.names, components.stack[:, 0, -1].norm(dim=-1).tolist())}) }",
        f"final norm at last token: {cache.final[0, -1].norm():.1f}",
        f"prediction: {tok.decode([int(cache.logits[0, -1].argmax())])!r}",
    )
