"""Mini GPT on characters.

dims:
    B = batch_size          batch size
    T = block_size          context length
    E = n_embed             embedding size
    V = vocab_size          tokens in the vocabulary
    nh = n_head             attention heads
    hs = head_size = E/nh   head size
    L = n_layer             transformer blocks
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


def repo_root() -> Path:
    here = Path(__file__)
    for d in here.parents:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError("no pyproject.toml found above " + str(here))


text = (repo_root() / "data" / "input.txt").read_text()
device = "cuda" if torch.cuda.is_available() else "cpu"


class CharTokenizer:
    def __init__(self, text: str):
        self.itoc = sorted(set(text))
        self.ctoi = {c: i for i, c in enumerate(self.itoc)}
        self.vocab_size = len(self.itoc)

    def encode(self, s: str) -> list[int]:
        return [self.ctoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itoc[i] for i in ids)


tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)  # [N]
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(d: Tensor, *, batch_size: int, block_size: int) -> tuple[Tensor, Tensor]:
    # d: long[N]
    # out: x, y [?]
    ix = torch.randint(len(d) - block_size, (batch_size,))  # [?]
    x = torch.stack([d[i : i + block_size] for i in ix])  # [B, T]
    y = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])  # [B, T]
    return x.to(device), y.to(device)  # [?]


class ResidualProj(nn.Linear):
    """Linear whose output is added to the residual stream; gets 1/sqrt(2*n_layer) init."""


class FlashAttention(nn.Module):
    def __init__(self, *, n_embed: int, n_head: int):
        super().__init__()
        assert n_embed % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(n_embed, 3 * n_embed, bias=False)
        self.proj = ResidualProj(n_embed, n_embed)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        q, k, v = rearrange(
            self.qkv(x), "b t (three nh hs) -> three b nh t hs", three=3, nh=self.n_head
        )  # [?]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [?]
        out = rearrange(out, "b nh t hs -> b t (nh hs)")  # [?]
        return self.proj(out)  # [?]


class Head(nn.Module):
    """One attention head, causal."""

    def __init__(self, *, block_size: int, n_embed: int, head_size: int):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        B, T, E = x.shape
        q = self.query(x)  # [?]
        k = self.key(x)  # [?]
        scores = q @ rearrange(k, "b t hs -> b hs t") * self.head_size**-0.5  # [?]
        scores = scores.masked_fill(~self.tril[:T, :T], float("-inf"))  # [?]
        w = F.softmax(scores, dim=-1)  # [?]
        v = self.value(x)  # [?]
        return w @ v  # [?]


class MultiHeadAttention(nn.Module):
    """n_head separate Heads, concatenated."""

    def __init__(self, *, block_size: int, n_embed: int, n_head: int):
        super().__init__()
        assert n_embed % n_head == 0, "n_embed must divide by n_head"
        head_size = n_embed // n_head
        self.heads = nn.ModuleList(
            [
                Head(block_size=block_size, n_embed=n_embed, head_size=head_size)
                for _ in range(n_head)
            ]
        )
        self.proj = ResidualProj(n_embed, n_embed)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # [?]
        return self.proj(out)  # [?]


class CausalSelfAttention(nn.Module):
    """All heads in one batched matmul, with an explicit causal mask."""

    def __init__(self, *, block_size: int, n_embed: int, n_head: int):
        super().__init__()
        assert n_embed % n_head == 0
        self.n_head = n_head
        self.head_size = n_embed // n_head
        self.qkv = nn.Linear(n_embed, 3 * n_embed, bias=False)
        self.proj = ResidualProj(n_embed, n_embed)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        B, T, E = x.shape
        hs = self.head_size
        qkv = self.qkv(x)  # [?]
        qkv = rearrange(qkv, "b t (three e) -> three b t e", three=3)  # [?]
        q, k, v = (
            rearrange(t, "b t (nh hs) -> b nh t hs", nh=self.n_head) for t in qkv
        )  # [?]
        scores = q @ rearrange(k, "b nh t hs -> b nh hs t") * hs**-0.5  # [?]
        scores = scores.masked_fill(~self.tril[:T, :T], float("-inf"))  # [?]
        w = F.softmax(scores, dim=-1)  # [?]
        out = w @ v  # [?]
        out = rearrange(out, "b nh t hs -> b t (nh hs)")  # [?]
        return self.proj(out)  # [?]


Attention = Literal["flash", "csa", "mha"]


def make_attention(kind: Attention, *, block_size: int, n_embed: int, n_head: int):
    match kind:
        case "flash":
            return FlashAttention(n_embed=n_embed, n_head=n_head)
        case "csa":
            return CausalSelfAttention(
                block_size=block_size, n_embed=n_embed, n_head=n_head
            )
        case "mha":
            return MultiHeadAttention(
                block_size=block_size, n_embed=n_embed, n_head=n_head
            )


class FeedForward(nn.Module):
    def __init__(self, *, n_embed: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            ResidualProj(4 * n_embed, n_embed),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        return self.net(x)


class Block(nn.Module):
    def __init__(
        self,
        *,
        block_size: int,
        n_embed: int,
        n_head: int,
        attention: Attention = "flash",
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)
        self.attn = make_attention(
            attention, block_size=block_size, n_embed=n_embed, n_head=n_head
        )
        self.ffwd = FeedForward(n_embed=n_embed)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, E]
        # out: [?]
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int
    n_embed: int
    n_head: int
    n_layer: int
    vocab_size: int = tok.vocab_size
    attention: Attention = "flash"


@dataclass
class TrainConfig:
    batch_size: int
    max_steps: int
    lr: float
    eval_interval: int = 100
    eval_iters: int = 100


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_layer = cfg.n_layer
        self.block_size = cfg.block_size
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embed)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embed)
        self.blocks = nn.ModuleList(
            [
                Block(
                    block_size=cfg.block_size,
                    n_embed=cfg.n_embed,
                    n_head=cfg.n_head,
                    attention=cfg.attention,
                )
                for _ in range(cfg.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.n_embed)
        self.lm_head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding_table.weight

    def _init_weights(self, module: nn.Module) -> None:
        with torch.no_grad():
            if isinstance(module, nn.Linear):
                std = 0.02
                if isinstance(module, ResidualProj):
                    std *= (2 * self.n_layer) ** -0.5
                module.weight.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(mean=0.0, std=0.02)

    def forward(self, idx: Tensor) -> Tensor:
        # idx: long[B, T]
        # out: [?]
        B, T = idx.shape
        x = self.token_embedding_table(idx)  # [?]
        pos = self.position_embedding_table(torch.arange(T, device=idx.device))  # [?]
        x = x + pos
        for block in self.blocks:
            x = block(x)  # [?]
        return self.lm_head(self.ln_f(x))  # [?]


def batch_loss(
    model: GPT,
    x: Tensor,  # long[B, T]
    y: Tensor,  # long[B, T]
) -> Tensor:  # [?]
    B, T = x.shape
    logits = model(x)  # [?]
    return F.cross_entropy(logits.reshape(B * T, -1), y.reshape(B * T))


@torch.no_grad()
def full_val_loss(model: GPT, *, batch_size: int) -> float:
    was_training = model.training
    model.eval()
    T = model.block_size
    nwin = (len(val_data) - 1) // T  # how many full windows fit
    xs = val_data[: nwin * T].view(nwin, T)  # [?]
    ys = val_data[1 : nwin * T + 1].view(nwin, T)  # [?] targets, shifted +1
    # summed on the GPU: no sync per batch
    total, count = torch.tensor(0.0, device=device), 0
    for i in range(0, nwin, batch_size):
        x, y = (
            xs[i : i + batch_size].to(device),
            ys[i : i + batch_size].to(device),
        )  # [?]
        # weight by #tokens so the mean is correct over the uneven last chunk
        total += batch_loss(model, x, y) * y.numel()
        count += y.numel()
    model.train(was_training)
    return (total / count).item()


@torch.no_grad()
def train_loss_est(model: GPT, *, batch_size: int, iters: int) -> float:
    """Cheap estimate from random batches; the train split is too big for a full pass."""
    was_training = model.training
    model.eval()
    losses: list[Tensor] = []
    for _ in range(iters):
        x, y = get_batch(
            train_data, batch_size=batch_size, block_size=model.block_size
        )  # [?]
        losses.append(batch_loss(model, x, y))
    model.train(was_training)
    return torch.stack(losses).mean().item()  # one sync, not one per batch


def train(model: GPT, cfg: TrainConfig):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    def evaluate(step: int):
        tr = train_loss_est(model, batch_size=cfg.batch_size, iters=cfg.eval_iters)
        va = full_val_loss(model, batch_size=cfg.batch_size)
        print(f"  step {step:>4} : train {tr:.3f}   val {va:.3f}")

    for step in range(cfg.max_steps):
        if step % cfg.eval_interval == 0:
            evaluate(step)
        x, y = get_batch(
            train_data, batch_size=cfg.batch_size, block_size=model.block_size
        )  # [?]
        loss = batch_loss(model, x, y)  # [?]
        opt.zero_grad()
        loss.backward()
        opt.step()
    evaluate(cfg.max_steps)


@torch.no_grad()
def generate(
    model: GPT,
    idx: Tensor,  # long[B, T]
    *,
    max_new_tokens: int,
) -> Tensor:  # [?]
    was_training = model.training
    model.eval()
    for i in range(max_new_tokens):
        logits = model(idx[:, -model.block_size :])[:, -1, :]  # [?]
        probs = F.softmax(logits, dim=-1)  # [?]
        nxt = torch.multinomial(probs, num_samples=1)  # [?]
        idx = torch.cat([idx, nxt], dim=1)  # [B, T+i+1]
    model.train(was_training)
    return idx  # [B, T + max_new_tokens]


gpt_cfg = GPTConfig(block_size=8, n_embed=64, n_head=4, n_layer=3)
train_cfg = TrainConfig(batch_size=32, max_steps=500, lr=1e-2)
print(gpt_cfg)
print(train_cfg)

x, y = get_batch(
    train_data,
    batch_size=train_cfg.batch_size,
    block_size=gpt_cfg.block_size,
)
print(x.shape, y.shape)

model = GPT(gpt_cfg).to(device)
deep_cfg = replace(gpt_cfg, n_layer=6)
for cfg in (gpt_cfg, deep_cfg):
    n_params = sum(p.numel() for p in GPT(cfg).parameters())
    print(f"n_layer={cfg.n_layer}: {n_params:,} params")
print(model(x).shape)  # [B, T, V]
# untrained, so close to uniform over the vocab: loss ≈ ln(65) = 4.17
print(batch_loss(model, x, y).item())

train(model, train_cfg)

prompt = torch.tensor([tok.encode("\n")], device=device)  # [1, T]
out = generate(model, prompt, max_new_tokens=200)  # [?]
print(tok.decode(out[0].tolist()))
