"""
Plain-PyTorch emulation of the PAGED Triton decode-attention kernel's ALGORITHM.

The paged counterpart of attn_tile_emulation.py: it transcribes
attn_triton_paged.py — one "program" per (sequence, KV head, split), a loop
over BLOCK_N-token tiles, a gather through the page table, masked loads, the
online softmax update, and the split combine — into tensor code that runs on a
CPU. Every line of `partial_program_paged` has a matching line in the kernel.

It also holds `build_paged_cache`, which turns padded (B, n_kv, L, D) K/V into
a page pool plus a CSR page table with a shuffled page assignment. The CPU and
the GPU tests both build their paged inputs with it.

It is slow on purpose (Python loops over programs). It is never benchmarked.
"""

import torch

from attn_tile_emulation import NEG_INF, combine

PAGE_SIZE = 16


def build_paged_cache(k, v, lens, page_size=PAGE_SIZE, shuffle=True, extra_pages=3,
                      fill=float("nan"), seed=0):
    """
    Padded K/V -> page pool + CSR page table.

        k, v: (B, n_kv, L, D)   lens: (B,), every entry >= 1
        returns k_pool, v_pool: (num_blocks, page_size, n_kv, D)
                kv_indptr (B+1,), kv_indices (total pages,), kv_last_page_len (B,)  all int32

    Sequence b gets ceil(lens[b] / page_size) pages. With shuffle=True the page
    ids are a random draw from the pool, so a sequence's pages are neither
    contiguous nor increasing and the pages of different sequences interleave;
    with shuffle=False they are 0, 1, 2, ... in order.

    Everything the page table does not point at — the `extra_pages` unused
    pages and the unused tail of each last page — holds `fill`. The default is
    NaN, so any read outside the table poisons the output.
    """
    B, n_kv, _, D = k.shape
    lens = [int(n) for n in lens]
    assert all(n >= 1 for n in lens), "every sequence needs at least one token"
    n_pages = [-(-n // page_size) for n in lens]
    total = sum(n_pages)
    num_blocks = total + extra_pages

    if shuffle:
        perm = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(seed))[:total]
    else:
        perm = torch.arange(total)

    k_pool = torch.full((num_blocks, page_size, n_kv, D), fill, dtype=k.dtype, device=k.device)
    v_pool = torch.full((num_blocks, page_size, n_kv, D), fill, dtype=v.dtype, device=v.device)

    indptr, at = [0], 0
    for b in range(B):
        for j in range(n_pages[b]):
            t0 = j * page_size
            t1 = min(t0 + page_size, lens[b])
            page = int(perm[at + j])
            # (n_kv, tokens, D) -> (tokens, n_kv, D): NHD inside a page.
            k_pool[page, :t1 - t0] = k[b, :, t0:t1].transpose(0, 1)
            v_pool[page, :t1 - t0] = v[b, :, t0:t1].transpose(0, 1)
        at += n_pages[b]
        indptr.append(at)

    # An exact multiple of page_size reports page_size, never 0.
    last = [n - (p - 1) * page_size for n, p in zip(lens, n_pages)]
    i32 = dict(dtype=torch.int32, device=k.device)
    return (k_pool, v_pool, torch.tensor(indptr, **i32), perm.to(**i32), torch.tensor(last, **i32))


def paged_lens(kv_indptr, kv_last_page_len, page_size=PAGE_SIZE):
    """Sequence lengths implied by the page table: (pages - 1) * page_size + last."""
    n_pages = kv_indptr[1:] - kv_indptr[:-1]
    return (n_pages - 1) * page_size + kv_last_page_len


def partial_program_paged(q, k_pool, v_pool, kv_indices, page_lo, g, seq_len,
                          lo, chunk, block_n, scale, page_size=PAGE_SIZE):
    """
    One program of pass 1. q: (G, D) fp16 — the G query heads sharing KV head g.
    k_pool, v_pool: the whole pools. kv_indices: the whole flat page list;
    page_lo is where this sequence's pages start in it (kv_indptr[b]).
    Returns the partial state (m, l, acc) over tokens [lo, min(lo+chunk, seq_len)).
    """
    G, D = q.shape
    n_kv = k_pool.shape[2]
    hi = min(lo + chunk, seq_len)

    # The kernel addresses the pool as one flat array of elements. Viewing it as
    # (token slot, KV head, D) is the same arithmetic one level up:
    # element (slot * n_kv + g) * D + d  ==  flat[slot, g, d].
    k_flat = k_pool.reshape(-1, n_kv, D)
    v_flat = v_pool.reshape(-1, n_kv, D)

    m = torch.full((G,), NEG_INF)            # running max score, per query head
    l = torch.zeros(G)                       # running sum of exp(score - m)
    acc = torch.zeros(G, D)                  # running sum of exp(score - m) * V
    qf = q.float()

    for start in range(lo, hi, block_n):
        offs = start + torch.arange(block_n)                 # logical token positions
        mask = offs < hi                     # tokens of this tile that exist

        # Gather, step 1: the page id of each token. Masked load, other=0.
        page_idx = page_lo + offs // page_size
        safe = page_idx.clamp(max=kv_indices.shape[0] - 1)   # a masked load never dereferences
        page = torch.where(mask, kv_indices[safe].long(), torch.zeros((), dtype=torch.long))

        # Step 2: the token's slot in the pool. A masked token points at page 0;
        # whatever is there is discarded by the masks below.
        slot = page * page_size + offs % page_size

        # Masked load: positions outside the mask read as 0, like other=0.0.
        kt = torch.where(mask[:, None], k_flat[slot, g].float(), torch.zeros(()))
        s = (qf @ kt.T) * scale                              # (G, block_n)
        s = torch.where(mask[None, :], s, torch.full((), NEG_INF))

        m_new = torch.maximum(m, s.max(dim=1).values)
        alpha = torch.exp(m - m_new)         # rescales everything seen so far
        p = torch.exp(s - m_new[:, None])    # masked tokens -> exp(-inf) = 0
        l = l * alpha + p.sum(dim=1)

        vt = torch.where(mask[:, None], v_flat[slot, g].float(), torch.zeros(()))
        acc = acc * alpha[:, None] + p @ vt
        m = m_new

    return m, l, acc


def attention_decode_paged_emulated(q, k_pool, v_pool, kv_indptr, kv_indices, kv_last_page_len,
                                    scale, n_splits=1, block_n=64, page_size=PAGE_SIZE,
                                    max_len=None):
    """
    Same contract as TritonPagedDecodeAttention.__call__:
        q: (B, n_heads, D)   k_pool, v_pool: (num_blocks, page_size, n_kv, D)
        kv_indptr: (B+1,)   kv_indices: (pages,)   kv_last_page_len: (B,)   ->  (B, n_heads, D) fp16
    max_len: upper bound on the sequence lengths (sets the split width, as the
    padded length L does in kernel A). None -> the longest sequence.
    """
    B, n_heads, D = q.shape
    n_kv = k_pool.shape[2]
    assert k_pool.shape[1] == page_size
    G = n_heads // n_kv
    lens = paged_lens(kv_indptr, kv_last_page_len, page_size)
    L = int(lens.max()) if max_len is None else max_len
    assert L >= int(lens.max()), "max_len must bound every sequence"
    chunk = -(-L // n_splits)                # ceil(L / n_splits)
    out = torch.empty(B, n_heads, D)

    for b in range(B):
        for g in range(n_kv):
            qg = q[b, g * G:(g + 1) * G]
            parts = [partial_program_paged(qg, k_pool, v_pool, kv_indices, int(kv_indptr[b]), g,
                                           int(lens[b]), s * chunk, chunk, block_n, scale, page_size)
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
