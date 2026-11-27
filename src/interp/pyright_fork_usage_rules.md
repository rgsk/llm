# Pyright fork: usage rules

How to group values so the fork types them, and when a class is worth declaring.

## 1. Namespace: a group read by field later

Use a namespace when later code (another cell, another function) reads its fields by name.

```python
data = namespace(train=..., val=...)
stats = namespace(state=mean_std(...), action=mean_std(...))
stats.state.mean  # read cells later
```

Values used up in the same cell stay plain variables:

```python
# not: prompt = namespace(text=...); prompt.idx = ...
text = "Once upon a time, there was a little"
idx = torch.tensor([tok.encode(text)], device="cuda")
```

## 2. Tuple: a few values unpacked on the spot

When the caller unpacks the result right away and each name reads fine on its own:

```python
def load_tinystories(device: str = "cuda") -> tuple[GPT, OurBPETokenizer]:
    model, _ = load_checkpoint(latest_ckpt("tinystories"), device)
    return model.eval(), tokenizer_for("tinystories_eot")


model, tok = load_tinystories()  # not ts.model, ts.tok
```

Keep a namespace when the fields are generic words and need the prefix to make sense:

```python
components = decompose(cache)
components.names, components.stack  # `names`, `stack` alone don't say whose
```

## 3. Protocol: once a namespace crosses a function boundary

If a namespace is passed as an argument to another function, declare its shape as a `Protocol`.
Use it as that parameter's type and as the producer's return type.

```python
class Cache(Protocol):  # what run_with_cache returns
    logits: Tensor  # [B, T, V]
    embed: Tensor  # [B, T, E]
    attn: list[Tensor]
    ffn: list[Tensor]
    final: Tensor


def run_with_cache(model: GPT, idx: Tensor) -> Cache:
    ...
    return namespace(logits=logits, embed=..., attn=..., ffn=..., final=...)


def decompose(cache: Cache) -> namespace: ...
```

- With `-> Cache`, the fork checks the body too: drop `final=` and it reports `"final" is not present`.
- Extra fields are fine: a namespace with more fields still fits `Cache`.
- Never instantiate a Protocol; the namespace is the value.
- If the result is only read by the caller and never passed on, `-> namespace` and no class
  (`decompose` above).

**Write the Protocol from what the fork inferred, not by guessing.** Start with a plain
`namespace(...)`, and once it gets passed on, copy its fields. In the editor, hover `namespace(`:

```
(class) namespace(...) -> SimpleNamespace[{
    logits: Tensor
    embed: Tensor
    attn: list[Tensor]
    ffn: list[Tensor]
    final: Tensor
}]
```

From the CLI, wrap it in `reveal_type(namespace(...))` in a scratch copy and run the fork (rule 7):

```
Type of "namespace(logits=logits, ...)" is "SimpleNamespace[{logits: Tensor, embed: Tensor,
attn: list[Tensor], ffn: list[Tensor], final: Tensor}]"
```

Each `name: type` becomes a Protocol field. A field that shows `list` or `Any` here means
something upstream is untyped (rule 5): fix that first, then copy.

## 4. Dataclass: only for real data types

A dataclass is for something with its own identity, built in several places across the codebase
(`GPTConfig`, a saved results record). A bundle that a dict would otherwise hold, and that grows
as the code grows (`Cache` gains attention patterns later), is a namespace + Protocol.

## 5. Type what a namespace is built from

The fork types a field from the value that goes in. An untyped dict gives untyped fields, so
say what an empty container will hold. A shape comment does it, written the way Python writes
the value (`[[S]]` a list, `{str: [S]}` a dict), with no annotation needed:

```python
acts = {}  # {str: [B, T, E]}   without it, cache.attn is `list`, not `list[Tensor[B, T, E]]`
norms = []  # [[C]]
...
return namespace(attn=[acts[f"attn{i}"] for i in range(n)], ...)
```

On a tuple (several names, a returned tuple, `out:`), `each` gives every element one shape; a
plain shape there does nothing. Different shapes are listed one per element:

```python
agree, kl = [], []  # each [[C]]
x, y = rows[:, :-1], rows[:, 1:]  # each long[B, T]
# out: x, y long[B, T+1], long[B, T]
```

## 6. Annotate params and returns, tests included

```python
@pytest.fixture
def model() -> GPT: ...


def test_residual_is_sum_of_writes(model: GPT, idx: Tensor): ...
```

## 7. Confirm inference, don't chase errors

The project runs with `typeCheckingMode = "off"`; don't make files pass basic/strict.
To check what the fork infers, use `reveal_type` with the fork's CLI (the `.venv` basedpyright is
stock and reports every namespace field as `Any`):

```bash
node ~/Documents/codes/projects/basedpyright-frozendict/packages/pyright/index.js \
    --pythonpath .venv/bin/python file.py
```
