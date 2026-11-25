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
    val_rows,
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


class LensStats(Protocol):  # what lens_stats returns; each field [C] except names
    names: list[str]
    agree: Tensor
    kl: Tensor
    loss: Tensor
    rise: Tensor


@torch.no_grad()
def lens_stats(model: GPT, rows: Tensor, batch: int = 4) -> LensStats:
    """Per write, the mean over every position of rows [N, T + 1] (see hooks.val_rows):
    agree  the lens's top-1 is the final top-1
    kl     KL(final || lens) in nats: how far the lens's distribution still is from the output
    loss   the lens's cross-entropy on the real next token
    rise   this write raised log p(final top-1) (nan for embed: nothing before it)"""
    assert len(rows) % batch == 0  # equal batches, so a mean of batch means is the mean
    agree, kl, loss, rise = [], [], [], []
    for i in range(0, len(rows), batch):
        x, y = rows[i : i + batch, :-1], rows[i : i + batch, 1:]
        lens = logit_lens(model, run_with_cache(model, x))
        logp = lens.logits.log_softmax(-1)  # [C, B, T, V]
        C = len(logp)
        final = logp[-1]  # [B, T, V]
        top = final.argmax(-1, keepdim=True)  # [B, T, 1]
        p_top = logp.gather(-1, top.expand(C, -1, -1, -1)).squeeze(-1)  # [C, B, T]
        p_real = logp.gather(-1, y[..., None].expand(C, -1, -1, -1)).squeeze(-1)
        agree.append((logp.argmax(-1, keepdim=True) == top).float().flatten(1).mean(1))
        kl.append((final.exp() * (final - logp)).sum(-1).flatten(1).mean(1))
        loss.append(-p_real.flatten(1).mean(1))
        up = (p_top[1:] > p_top[:-1]).float().flatten(1).mean(1)  # [C - 1]
        rise.append(torch.cat([up.new_tensor([float("nan")]), up]))
    return namespace(
        names=lens.names,
        agree=torch.stack(agree).mean(0).cpu(),  # each [C]
        kl=torch.stack(kl).mean(0).cpu(),
        loss=torch.stack(loss).mean(0).cpu(),
        rise=torch.stack(rise).mean(0).cpu(),
    )


def show_stats(stats: LensStats) -> None:
    """One row per write of lens_stats' numbers."""
    for j, name in enumerate(stats.names):
        print(
            f"{name:>6}  agree={stats.agree[j]:.2f}  kl={stats.kl[j]:5.2f}"
            f"  loss={stats.loss[j]:5.2f}  rise={stats.rise[j]:.2f}"
        )


if __name__ == "__main__":
    from nbtools import show

    model, tok = load_tinystories()
    print("\n=== one prompt ===")
    text = "Lily wanted to play with her"
    idx = torch.tensor([tok.encode(text)], device="cuda")
    cache = run_with_cache(model, idx)
    lens = logit_lens(model, cache)
    show(
        text,
        lens.logits.shape,
        f"max |lens[-1] - logits|: {(lens.logits[-1] - cache.logits).abs().max():.2e}",
    )
    show_lens(lens, tok)
    print("\n=== lens_stats: 512 val rows x 512 tokens ===")
    stats = lens_stats(model, val_rows(512))  # 262,144 positions, ~8 s
    show_stats(stats)
