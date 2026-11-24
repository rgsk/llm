import pytest
import torch
from torch import Tensor

from hooks import GPT, run_with_cache  # hooks puts src/video on the path
from logit_lens import logit_lens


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


def test_one_lens_per_write(model: GPT, idx: Tensor):
    lens = logit_lens(model, run_with_cache(model, idx))
    assert lens.names[0] == "embed" and lens.names[-1] == "ffn2"
    assert lens.logits.shape == (7, 2, 10, 64)  # [C, B, T, V]


def test_last_lens_is_the_real_output(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    torch.testing.assert_close(logit_lens(model, cache).logits[-1], cache.logits)


def test_first_lens_unembeds_the_embedding(model: GPT, idx: Tensor):
    cache = run_with_cache(model, idx)
    expected = model.lm_head(model.ln_f(cache.embed))
    torch.testing.assert_close(logit_lens(model, cache).logits[0], expected)
