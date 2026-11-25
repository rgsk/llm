import torch
import torch.nn.functional as F
from torch import Tensor

from hooks import load_tinystories, run_with_cache, val_rows
from logit_lens import logit_lens
from nbtools import label, show

if __name__ == "__main__":
    model, tok = load_tinystories()
    B = 2
    T = 6
    V = 4097
    rows = val_rows(B, T=T)  # [B, T+1]
    x, y = rows[:, :-1], rows[:, 1:]  # [?]
    lens = logit_lens(model, run_with_cache(model, x))
    C = len(lens.logits)
    logp = lens.logits.log_softmax(-1)  # [?]
    final = logp[-1]  # [?]
    top = final.argmax(-1, keepdim=True)  # [?] the model's guess at each position
    hits = logp.argmax(-1, keepdim=True) == top  # [?]
    agree = hits.float().mean((1, 2, 3))  # [?]

    def per_layer(
        t: Tensor,
    ):
        """
        t: [C]
        """
        return {n: round(float(v), 2) for n, v in zip(lens.names, t)}

    show(
        label("agree", per_layer(agree)),
    )

    p_top = logp.gather(-1, top.expand(C, -1, -1, -1)).squeeze(-1)  # [?]
    p_real = logp.gather(-1, y[..., None].expand(C, -1, -1, -1)).squeeze(-1)  # [?]

    loss = -p_real.mean((1, 2))  # [?]
    real = F.cross_entropy(lens.logits[-1].flatten(0, 1), y.flatten())
    if __debug__:
        torch.testing.assert_close(loss[-1], real)
    show(
        loss[-1],
        real,
        label("loss", per_layer(loss)),
    )

    up = p_top[1:] > p_top[:-1]  # [?]
    rise_mean = up.float().mean((1, 2))  # [?]
    rise = torch.cat([rise_mean.new_tensor([float("nan")]), rise_mean])  # [?]
    show(
        label("rise", per_layer(rise)),
    )

    kl_pos = (final.exp() * (final - logp)).sum(-1)  # [?]
    kl = kl_pos.mean((1, 2))  # [?]
    torch_kl = F.kl_div(
        logp, final.expand_as(logp), log_target=True, reduction="none"
    ).sum(-1)  # [?]
    if __debug__:
        torch.testing.assert_close(kl_pos, torch_kl, atol=1e-4, rtol=1e-5)
    show(
        kl[-1],  # the last lens is final itself
        label("kl", per_layer(kl)),
    )
