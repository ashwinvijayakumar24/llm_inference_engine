"""
Plain-PyTorch emulation of the Triton decode-attention kernel's ALGORITHM.

Triton does not run on macOS, so the kernel in attn_triton.py cannot be executed
on a laptop. This file transcribes the same steps — one "program" per
(sequence, KV head, split), a loop over BLOCK_N-token tiles, masked loads, the
online softmax update, and the split combine — into ordinary tensor code that
runs on a CPU. It exists for two reasons:

  1. The algorithm's edge cases (padding, tile and split boundaries, empty
     splits, large scores) can be tested anywhere, before a GPU is involved.
  2. It is the readable side-by-side for the kernel: every line here has a
     matching line in attn_triton.py.

It is slow on purpose (Python loops over programs). It is never benchmarked.
"""

import torch

NEG_INF = float("-inf")


def partial_program(q, k, v, seq_len, lo, chunk, block_n, scale):
    """
    One program of pass 1. q: (G, D) fp16 — the G query heads sharing this KV
    head. k, v: (L, D) fp16 — this sequence's, this KV head's cache.
    Returns the partial state (m, l, acc) over tokens [lo, min(lo+chunk, seq_len)).
    """
    G, D = q.shape
    L = k.shape[0]
    hi = min(lo + chunk, seq_len)

    m = torch.full((G,), NEG_INF)            # running max score, per query head
    l = torch.zeros(G)                       # running sum of exp(score - m)
    acc = torch.zeros(G, D)                  # running sum of exp(score - m) * V
    qf = q.float()

    for start in range(lo, hi, block_n):
        offs = start + torch.arange(block_n)
        mask = offs < hi                     # tokens of this tile that exist
        safe = offs.clamp(max=L - 1)         # a masked load never dereferences

        # Masked load: positions outside the mask read as 0, like other=0.0.
        kt = torch.where(mask[:, None], k[safe].float(), torch.zeros(()))
        s = (qf @ kt.T) * scale                              # (G, block_n)
        s = torch.where(mask[None, :], s, torch.full((), NEG_INF))

        m_new = torch.maximum(m, s.max(dim=1).values)
        alpha = torch.exp(m - m_new)         # rescales everything seen so far
        p = torch.exp(s - m_new[:, None])    # masked tokens -> exp(-inf) = 0
        l = l * alpha + p.sum(dim=1)

        vt = torch.where(mask[:, None], v[safe].float(), torch.zeros(()))
        acc = acc * alpha[:, None] + p @ vt
        m = m_new

    return m, l, acc


def combine(pm, pl, pa):
    """
    Pass 2. pm, pl: (S, G); pa: (S, G, D). Merge S partial states into the final
    output without a loop. An empty split has m = -inf and l = 0, so its weight
    exp(-inf - m) is exactly 0 and it drops out.
    """
    m = pm.max(dim=0).values                 # (G,)
    w = torch.exp(pm - m[None, :])           # (S, G)
    l = (pl * w).sum(dim=0)
    acc = (pa * w[:, :, None]).sum(dim=0)
    return acc / l[:, None]


def attention_decode_emulated(q, k, v, lens, scale, n_splits=1, block_n=64):
    """
    Same contract as TritonDecodeAttention.__call__ (HND layout):
        q: (B, n_heads, D)   k,v: (B, n_kv, L, D)   lens: (B,)  ->  (B, n_heads, D) fp16
    """
    B, n_heads, D = q.shape
    n_kv, L = k.shape[1], k.shape[2]
    G = n_heads // n_kv
    chunk = -(-L // n_splits)                # ceil(L / n_splits)
    out = torch.empty(B, n_heads, D)

    for b in range(B):
        for g in range(n_kv):
            qg = q[b, g * G:(g + 1) * G]
            parts = [partial_program(qg, k[b, g], v[b, g], int(lens[b]),
                                     s * chunk, chunk, block_n, scale)
                     for s in range(n_splits)]
            if n_splits == 1:                # single-pass path: no combine launch
                m, l, acc = parts[0]
                o = acc / l[:, None]
            else:
                o = combine(torch.stack([p[0] for p in parts]),
                            torch.stack([p[1] for p in parts]),
                            torch.stack([p[2] for p in parts]))
            out[b, g * G:(g + 1) * G] = o
    return out.half()
