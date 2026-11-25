"""Logit lens: unembed the residual stream after every write, as if the model stopped there."""

from types import SimpleNamespace as namespace
from typing import Protocol

import torch
from torch import Tensor, nn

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
def logit_lens(model: GPT, cache: Cache, maps: nn.ModuleList | None = None) -> Lens:
    """Logits from the residual after each write: embed, +attn0, +ffn0, ..., +ffn{L-1}.
    With maps (fit_tuned_lens), each residual h is first moved to h + maps[c](h): the tuned lens."""
    components = decompose(cache)
    resid = components.stack.cumsum(0)  # [C, B, T, E]; resid[-1] is the final residual
    if maps is not None:
        resid = torch.stack([h + m(h) for h, m in zip(resid, maps, strict=True)])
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
def lens_stats(
    model: GPT, rows: Tensor, batch: int = 4, maps: nn.ModuleList | None = None
) -> LensStats:
    """Per write, the mean over every position of rows [N, T + 1] (see hooks.val_rows):
    agree  the lens's top-1 is the final top-1
    kl     KL(final || lens) in nats: how far the lens's distribution still is from the output
    loss   the lens's cross-entropy on the real next token
    rise   this write raised log p(final top-1) (nan for embed: nothing before it)"""
    assert len(rows) % batch == 0  # equal batches, so a mean of batch means is the mean
    agree, kl, loss, rise = [], [], [], []
    for i in range(0, len(rows), batch):
        x, y = rows[i : i + batch, :-1], rows[i : i + batch, 1:]
        cache = run_with_cache(model, x)
        lens = logit_lens(model, cache, maps)
        logp = lens.logits.log_softmax(-1)  # [C, B, T, V]
        C = len(logp)
        final = cache.logits.log_softmax(-1)  # [B, T, V]; == logp[-1] without maps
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


@torch.no_grad()
def collect(model: GPT, rows: Tensor, batch: int = 4) -> tuple[Tensor, Tensor]:
    """Every position of rows [N, T + 1]: the residual after each write [C, P, E] and the
    final log-probs [P, V], with P = N * T positions."""
    T = rows.shape[1] - 1
    C, E, V = (
        2 * len(model.blocks) + 1,
        model.ln_f.weight.shape[0],
        model.lm_head.out_features,
    )
    # filled in place: a list + torch.cat would hold everything twice at the end
    resid = rows.new_empty(C, len(rows) * T, E, dtype=torch.float32)
    final = rows.new_empty(len(rows) * T, V, dtype=torch.float32)
    for i in range(0, len(rows), batch):
        cache = run_with_cache(model, rows[i : i + batch, :-1])
        n = len(cache.logits) * T  # positions in this batch
        resid[:, i * T : i * T + n] = decompose(cache).stack.cumsum(0).flatten(1, 2)
        final[i * T : i * T + n] = cache.logits.flatten(0, 1).log_softmax(-1)
    return resid, final


def fit_tuned_lens(
    model: GPT, rows: Tensor, steps: int = 300, lr: float = 1e-3, bs: int = 1024
) -> nn.ModuleList:
    """One affine map per write, h -> h + W h + b, trained so that lm_head(ln_f(.)) matches the
    final output: the loss is KL(final || tuned lens), summed over writes. W and b start at 0,
    so before training it is exactly the plain lens."""
    resid, final = collect(model, rows)
    C, P, E = resid.shape
    maps = nn.ModuleList(nn.Linear(E, E) for _ in range(C)).to(resid.device)
    for m in maps:
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
    opt = torch.optim.Adam(maps.parameters(), lr=lr)
    frozen = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)  # gradients go to the maps only, never into the model
    try:
        for _ in range(steps):
            i = torch.randint(0, P, (bs,), device=resid.device)
            target = final[i]  # [bs, V]
            loss = 0.0
            # not the last write: it is the output, so its map must stay 0. Its gradient is ~0,
            # but Adam rescales even tiny gradients to full-size steps and it would drift
            for c in range(C - 1):
                h = resid[c, i]  # [bs, E]
                logp = model.lm_head(model.ln_f(h + maps[c](h))).log_softmax(-1)
                loss = loss + (target.exp() * (target - logp)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    finally:
        for p, g in zip(model.parameters(), frozen, strict=True):
            p.requires_grad_(g)
    return maps.eval()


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
