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


@torch.no_grad()
def collect(model: GPT, rows: Tensor, batch: int = 4) -> tuple[Tensor, Tensor]:
    # rows: long[n, T + 1]
    # out: resid, final [?]
    T = rows.shape[1] - 1
    C, E, V = (
        2 * len(model.blocks) + 1,
        int(model.ln_f.weight.shape[0]),
        model.lm_head.out_features,
    )
    # filled in place: a list + torch.cat would hold everything twice at the end
    resid = rows.new_empty(C, len(rows) * T, E, dtype=torch.float32)  # [C, P, E]
    final = rows.new_empty(len(rows) * T, V, dtype=torch.float32)  # [P, V]
    for i in range(0, len(rows), batch):
        cache = run_with_cache(model, rows[i : i + batch, :-1])
        p = len(cache.logits) * T  # positions in this batch
        resid[:, i * T : i * T + p] = decompose(cache).stack.cumsum(0).flatten(1, 2)
        final[i * T : i * T + p] = cache.logits.flatten(0, 1).log_softmax(-1)
    return resid, final  # [?]


def fit_tuned_lens(
    model: GPT, rows: Tensor, steps: int = 300, lr: float = 1e-3, bs: int = 1024
) -> nn.ModuleList:
    # rows: long[n, T + 1]
    """One affine map per write, h -> h + W h + b, trained so that lm_head(ln_f(.)) matches the
    final output: the loss is KL(final || tuned lens), summed over writes. W and b start at 0,
    so before training it is exactly the plain lens."""

    resid, final = collect(model, rows)  # [?]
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
            target = final[i]  # [?]
            loss = 0.0
            # not the last write: it is the output, so its map must stay 0. Its gradient is ~0,
            # but Adam rescales even tiny gradients to full-size steps and it would drift
            for c in range(C - 1):
                h = resid[c, i]  # [?]
                logp = model.lm_head(model.ln_f(h + maps[c](h))).log_softmax(
                    -1
                )  # [bs, V]
                loss = loss + (target.exp() * (target - logp)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    finally:
        for p, g in zip(model.parameters(), frozen, strict=True):
            p.requires_grad_(g)
    return maps.eval()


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
    rows = val_rows(B, T=T)  # [?]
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
