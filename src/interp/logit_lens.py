"""Logit lens: unembed the residual stream after every write, as if the model stopped there."""

from types import SimpleNamespace as namespace
from typing import Protocol

import torch
from torch import Tensor

from hooks import (
    GPT,
    Cache,
    OurBPETokenizer,
    decompose,
    load_tinystories,
    run_with_cache,
)


class Lens(Protocol):  # what logit_lens returns
    names: list[str]  # C writes: embed, attn0, ffn0, ...
    logits: Tensor  # [C, B, T, V]


@torch.no_grad()
def logit_lens(model: GPT, cache: Cache) -> Lens:
    """Logits from the residual after each write: embed, +attn0, +ffn0, ..., +ffn{L-1}."""
    components = decompose(cache)
    resid = components.stack.cumsum(0)  # [C, B, T, E]; resid[-1] is the final residual
    # the same ln_f + lm_head the real output goes through
    return namespace(names=components.names, logits=model.lm_head(model.ln_f(resid)))


def show_lens(
    lens: Lens, tok: OurBPETokenizer, b: int = 0, t: int = -1, k: int = 3
) -> None:
    """One row per write: top-k tokens there, and the probability and rank of the final top-1."""
    logits = lens.logits[:, b, t]  # [C, V]
    target = int(logits[-1].argmax())  # what the full model predicts
    probs = logits.softmax(-1)
    print(f"final prediction: {tok.decode([target])!r}")
    for name, l, p in zip(lens.names, logits, probs, strict=True):
        top = [tok.decode([i]) for i in l.topk(k).indices.tolist()]
        rank = int((l > l[target]).sum())  # 0 = it's the top token here
        print(f"{name:>6}  p={p[target]:.3f}  rank={rank:<4}  {top}")


if __name__ == "__main__":
    from nbtools import show

    model, tok = load_tinystories()
    idx = torch.tensor([tok.encode("Lily wanted to play with her")], device="cuda")
    cache = run_with_cache(model, idx)
    lens = logit_lens(model, cache)
    show(
        lens.logits.shape,
        f"max |lens[-1] - logits|: {(lens.logits[-1] - cache.logits).abs().max():.2e}",
    )
    show_lens(lens, tok)
