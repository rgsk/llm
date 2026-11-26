import pytest
import torch
from torch import Tensor

from my_hooks import GPT, decompose, run_with_cache  # hooks puts src/video on the path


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


def test_cache_logits_match_plain_forward(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    assert torch.equal(cache.logits, model(idx))


def test_hooks_are_removed(model: GPT, idx: Tensor):
    run_with_cache(model, idx)
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()
    )


def test_residual_is_sum_of_writes(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    components = decompose(cache)
    assert components.names == [
        "embed",
        "attn0",
        "ffn0",
        "attn1",
        "ffn1",
        "attn2",
        "ffn2",
    ]
    assert components.stack.shape == (7, 2, 10, 32)
    torch.testing.assert_close(components.stack.sum(0), cache.final)


def test_embed_is_token_embedding_under_rope(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    assert torch.equal(cache.embed, model.token_embedding_table(idx))
