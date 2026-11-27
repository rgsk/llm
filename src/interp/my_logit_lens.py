from types import SimpleNamespace as namespace
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from my_hooks import (
    GPT,
    Cache,
    OurBPETokenizer,
    decompose,
    load_tinystories,
    run_with_cache,
    val_rows,
)
from nbtools import show


class Lens(Protocol):
    names: list[str]
    logits: Tensor  # [C, B, T, V]


@torch.no_grad()
def logit_lens(model: GPT, cache: Cache) -> Lens:
    components = decompose(cache)
    resid = components.stack.cumsum(0)  # [?]; resid[-1] is the final residual
    return namespace(
        names=components.names,
        logits=model.lm_head(model.ln_f(resid)),  # [C, B, T, V]
    )


class LensStats(Protocol):
    names: list[str]
    agree: Tensor  # [C]
    kl: Tensor  # [C]
    loss: Tensor  # [C]
    rise: Tensor  # [C]


@torch.no_grad()
def lens_stats(model: GPT, rows: Tensor, batch: int = 4) -> LensStats:
    # rows: long[n, T + 1]
    assert len(rows) % batch == 0  # equal batches, so a mean of batch means is the mean
    agree, kl, loss, rise = [], [], [], []  # each [[C]]
    for i in range(0, len(rows), batch):
        x, y = rows[i : i + batch, :-1], rows[i : i + batch, 1:]  # each long[B, T]
        cache = run_with_cache(model, x)
        lens = logit_lens(model, cache)
        logp = lens.logits.log_softmax(-1)  # [?]
        C = len(logp)
        final = cache.logits.log_softmax(-1)  # [?]
        top = final.argmax(-1, keepdim=True)  # [?]
        p_top = logp.gather(-1, top.expand(C, -1, -1, -1)).squeeze(-1)  # [?]
        p_real = logp.gather(-1, y[..., None].expand(C, -1, -1, -1)).squeeze(-1)  # [?]
        agree.append(
            (logp.argmax(-1, keepdim=True) == top).float().flatten(1).mean(1)  # [?]
        )
        kl.append(
            (final.exp() * (final - logp)).sum(-1).flatten(1).mean(1)  # [?]
        )
        loss.append(
            -p_real.flatten(1).mean(1)  # [?]
        )
        up = (p_top[1:] > p_top[:-1]).float().flatten(1).mean(1)  # [?]
        rise.append(
            torch.cat([up.new_tensor([float("nan")]), up])  # [?]
        )
    return namespace(
        names=lens.names,
        agree=torch.stack(agree).mean(0).cpu(),
        kl=torch.stack(kl).mean(0).cpu(),
        loss=torch.stack(loss).mean(0).cpu(),
        rise=torch.stack(rise).mean(0).cpu(),
    )


def show_lens(
    lens: Lens, tok: OurBPETokenizer, b: int = 0, t: int = -1, k: int = 3
) -> None:
    logits = lens.logits[:, b, t]  # [?]
    target = int(logits[-1].argmax())  # what the full model predicts
    probs = logits.softmax(-1)
    print(f"final prediction: {tok.decode([target])!r}")
    for name, l, p in zip(lens.names, logits, probs, strict=True):
        top = [tok.decode([i]) for i in l.topk(k).indices.tolist()]
        rank = int((l > l[target]).sum())  # 0 = it's the top token here
        print(f"{name:>6}  p={p[target]:.3f}  rank={rank:<4}  {top}")


def show_stats(stats: LensStats) -> None:
    for j, name in enumerate(stats.names):
        print(
            f"{name:>6}  agree={stats.agree[j]:.2f}  kl={stats.kl[j]:5.2f}"
            f"  loss={stats.loss[j]:5.2f}  rise={stats.rise[j]:.2f}"
        )


def demo_lens():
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


def demo_lens_stats():
    model, _ = load_tinystories()
    print("\n=== lens_stats: 512 val rows x 512 tokens ===")
    stats = lens_stats(model, val_rows(512))  # 262,144 positions, ~8 s
    show_stats(stats)


def demo_lens_stats_derivation():
    model, _ = load_tinystories()
    B = 2
    T = 6
    rows = val_rows(B, T=T)  # long[B, T+1]
    x, y = rows[:, :-1], rows[:, 1:]  # [?]
    lens = logit_lens(model, run_with_cache(model, x))
    C = len(lens.logits)
    logp = lens.logits.log_softmax(-1)  # [?]
    final = logp[-1]  # [?]
    top = final.argmax(-1, keepdim=True)  # [?] the model's guess at each position
    hits = logp.argmax(-1, keepdim=True) == top  # [?]
    agree = hits.float().mean((1, 2, 3))  # [?]

    def per_layer(
        t: Tensor,  # [C]
    ):
        return {n: round(float(v), 2) for n, v in zip(lens.names, t)}

    show(f"`agree`: {per_layer(agree)}")

    p_top = logp.gather(-1, top.expand(C, -1, -1, -1)).squeeze(-1)  # [?]
    p_real = logp.gather(-1, y[..., None].expand(C, -1, -1, -1)).squeeze(-1)  # [?]

    loss = -p_real.mean((1, 2))  # [?]
    real = F.cross_entropy(lens.logits[-1].flatten(0, 1), y.flatten())
    if __debug__:
        torch.testing.assert_close(loss[-1], real)
    show(loss[-1], real, f"`loss`: {per_layer(loss)}")

    up = p_top[1:] > p_top[:-1]  # [?]
    rise_mean = up.float().mean((1, 2))  # [?]
    rise = torch.cat([rise_mean.new_tensor([float("nan")]), rise_mean])  # [?]
    show(f"`rise`: {per_layer(rise)}")

    kl_pos = (final.exp() * (final - logp)).sum(-1)  # [?]
    kl = kl_pos.mean((1, 2))  # [?]
    torch_kl = F.kl_div(
        logp, final.expand_as(logp), log_target=True, reduction="none"
    ).sum(-1)  # [?]
    if __debug__:
        torch.testing.assert_close(kl_pos, torch_kl, atol=1e-4, rtol=1e-5)
    show(
        kl[-1],  # the last lens is final itself
        f"`kl`: {per_layer(kl)}",
    )


if __name__ == "__main__":
    demo_lens()
