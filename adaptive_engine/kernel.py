"""Optional Linux CUDA kernel. One program streams pages for a query/head."""
import torch
import triton
import triton.language as tl


@triton.jit
def _attention(Q, K, V, TABLE, OUT, past, groups: tl.constexpr, H: tl.constexpr,
               KV: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, D)
    offsets = tl.arange(0, TILE)
    query = tl.load(Q + (row * H + head) * D + dims)
    maximum = -float("inf")
    denom = 0.
    acc = tl.full((D,), 0., tl.float32)
    for start in range(0, past + row + 1, TILE):
        pos = start + offsets
        mask = pos <= past + row
        block = tl.load(TABLE + pos // PAGE, mask=mask, other=0)
        addr = ((block * PAGE + pos % PAGE) * KV + head // groups) * D
        key = tl.load(K + addr[:, None] + dims[None, :], mask=mask[:, None], other=0)
        val = tl.load(V + addr[:, None] + dims[None, :], mask=mask[:, None], other=0)
        # Match the eager reference's model-dtype matmul and scale rounding.
        scores = (tl.sum(query[None, :].to(tl.float32) * key.to(tl.float32), 1)
                  .to(query.dtype).to(tl.float32) * (D ** -0.5))
        scores = scores.to(query.dtype).to(tl.float32)
        scores = tl.where(mask, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 0))
        correction = tl.exp(maximum - new_max)
        weights = tl.exp(scores - new_max).to(query.dtype).to(tl.float32)
        acc = acc * correction + tl.sum(weights[:, None] * val.to(tl.float32), 0)
        denom = denom * correction + tl.sum(weights, 0)
        maximum = new_max
    tl.store(OUT + (row * H + head) * D + dims, acc / denom)


def paged_attention(q, keys, values, table, past):
    q = q.contiguous()
    out = torch.empty_like(q)
    h, d = q.shape[1:]
    kv = keys.shape[2]
    _attention[(len(q), h)](q, keys, values, table, out, past, h // kv, h, kv, d, keys.shape[1], 32)
    return out
