import pytest
import torch
from torch import Tensor

import hooks
import my_hooks
from hooks import GPT


@pytest.fixture
def model() -> GPT:
    torch.manual_seed(0)
    m = GPT(
        vocab_size=64, block_size=16, n_embed=32, n_head=4, n_layer=3,
        norm="rms", ffn="gated", position="rope", attention="flex",
    )
    return m.eval()


@pytest.fixture
def idx() -> Tensor:
    return torch.randint(0, 64, (2, 10))


def test_val_rows():
    mine = my_hooks.val_rows(4, T=8, device="cpu")
    assert torch.equal(mine, hooks.val_rows(4, T=8, device="cpu"))
    assert mine.dtype == torch.int64


def test_run_with_cache(model: GPT, idx: Tensor):
    mine = my_hooks.run_with_cache(model, idx)
    ref = hooks.run_with_cache(model, idx)
    for field in ("logits", "embed", "final"):
        assert torch.equal(getattr(mine, field), getattr(ref, field)), field
    for field in ("attn", "ffn"):
        a, b = getattr(mine, field), getattr(ref, field)
        assert len(a) == len(b) == 3, field
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert torch.equal(x, y), f"{field}{i}"


def test_hooks_removed_even_on_error(model: GPT):
    bad = torch.randint(0, 64, (2, 17))  # longer than block_size: forward raises
    with pytest.raises(AssertionError, match="block_size"):
        my_hooks.run_with_cache(model, bad)
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()
    )


def test_decompose(model: GPT, idx: Tensor):
    cache = hooks.run_with_cache(model, idx)
    mine, ref = my_hooks.decompose(cache), hooks.decompose(cache)
    assert mine.names == ref.names
    assert torch.equal(mine.stack, ref.stack)
