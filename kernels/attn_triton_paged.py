"""
Decode attention in Triton — batched, PAGED ("kernel B").

Kernel A (attn_triton.py) reads K and V from one contiguous, padded tensor per
batch. A serving layer does not store the cache that way: it keeps a POOL of
fixed-size pages and gives every sequence a list of page ids, so sequences can
grow, shrink and share prefixes without copying. This kernel computes the same
attention as kernel A but reads K and V through that page list.

WHAT IT READS
-------------
    q:                (B, n_heads, head_dim)              one new query token per sequence
    k_pool, v_pool:   (num_blocks, PAGE_SIZE, n_kv, head_dim)   FlashInfer's "NHD" paged layout
    kv_indptr:        (B + 1,) int32   sequence b owns kv_indices[kv_indptr[b] : kv_indptr[b+1]]
    kv_indices:       (total pages,) int32   physical page ids, in logical order
    kv_last_page_len: (B,) int32       tokens used in a sequence's last page, 1..PAGE_SIZE
    out:              (B, n_heads, head_dim)

The three page-table tensors are a CSR description (compressed sparse row: one
flat list of entries plus an offset per row), the same one FlashInfer's
BatchDecodeWithPagedKVCacheWrapper.plan takes and the one
llm_serving_layer/serving/backends/paged_torch.py dereferences. Sequence b has

    len_b = (pages_b - 1) * PAGE_SIZE + kv_last_page_len[b]

tokens, and its token n lives at

    pool[ kv_indices[kv_indptr[b] + n // PAGE_SIZE],  n % PAGE_SIZE,  kv_head,  : ]

WHAT CHANGES FROM KERNEL A
--------------------------
Only how a tile of K or V is addressed. The grid (B * n_kv, n_splits), the
online softmax, the three dot modes, the scratch layout and the combine kernel
are kernel A's; `_combine` is imported, not copied. In kernel A a tile's
addresses are `base + token * stride`, which the compiler sees as one straight
run of memory. Here each token first loads its page id from kv_indices and the
address is computed from that id — a GATHER: a load whose addresses come from
another load. The price of paging is exactly that extra load plus addresses the
compiler can no longer assume are consecutive.

A tile does not have to line up with pages: the page id is looked up per token,
so BLOCK_N and the split boundaries are independent of PAGE_SIZE.

The plain-PyTorch transcription of this algorithm is attn_paged_emulation.py;
read the two side by side.

STATUS: see docs/triton/FINDINGS.md for what has and has not been run.
"""

import torch
import triton
import triton.language as tl

from attn_triton import (  # noqa: F401  (the DOT_* names are re-exported)
    DOT_FP16, DOT_FP32, DOT_MANUAL, MAX_SPLITS, TritonDecodeAttention, _combine,
)

PAGE_SIZE = 16   # tokens per page: FlashInfer's page size, the serving layer's block size


@triton.jit(do_not_specialize=["chunk", "n_splits"])
def _partial_paged(
    q_ptr, k_ptr, v_ptr,                # k_ptr, v_ptr: the page POOLS
    indptr_ptr, indices_ptr, last_ptr,  # the CSR page table, all int32
    pm_ptr, pl_ptr, pa_ptr,             # scratch for partial states (pass 2 input)
    out_ptr,                            # written only when SINGLE_PASS
    stride_qb, stride_qh,               # q/out strides in ELEMENTS: batch, head
    scale, chunk, n_splits,             # runtime scalars (not specialised, as in kernel A)
    N_KV: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DOT_MODE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    # --- Which program am I? (same grid as kernel A) ------------------------
    pid = tl.program_id(0).to(tl.int64)     # int64: offsets below can pass 2^31
    split = tl.program_id(1)
    b = pid // N_KV                         # sequence
    g = pid % N_KV                          # KV head

    # --- This sequence's row of the page table ------------------------------
    # Kernel A is handed the length; here it is derived from the table.
    page_lo = tl.load(indptr_ptr + b)                       # first entry in kv_indices
    n_pages = tl.load(indptr_ptr + b + 1) - page_lo
    seq_len = (n_pages - 1) * PAGE_SIZE + tl.load(last_ptr + b)

    # --- This program's slice of the context --------------------------------
    lo = split * chunk
    hi = tl.minimum(lo + chunk, seq_len)    # never read past the sequence's length

    offs_g = tl.arange(0, GROUPS)
    offs_d = tl.arange(0, HEAD_DIM)

    # --- Load the Q tile once: (GROUPS, HEAD_DIM) ---------------------------
    q_row = b * stride_qb + (g * GROUPS + offs_g) * stride_qh       # (GROUPS,)
    q = tl.load(q_ptr + q_row[:, None] + offs_d[None, :])           # fp16

    # --- Online softmax state, one entry per query head of the group --------
    m = tl.full([GROUPS], float("-inf"), dtype=tl.float32)   # running max score
    l = tl.zeros([GROUPS], dtype=tl.float32)                 # running sum of exp(s - m)
    acc = tl.zeros([GROUPS, HEAD_DIM], dtype=tl.float32)     # running sum of exp(s - m) * V

    # If the slice is empty (hi <= lo) the loop body never runs and the state
    # stays (m=-inf, l=0, acc=0), which pass 2 gives weight exactly 0.
    for start in range(lo, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)   # LOGICAL token positions
        mask_n = offs_n < hi                     # which tokens of this tile exist

        # THE GATHER, step 1: which physical page holds each token?
        # A masked token reads no table entry and gets page 0; its K and V
        # loads below are masked too, so page 0 is never dereferenced for it.
        page_idx = page_lo + offs_n // PAGE_SIZE                     # (BLOCK_N,) into kv_indices
        page = tl.load(indices_ptr + page_idx, mask=mask_n, other=0)

        # Step 2: element offsets into the pool, in int64. The pool is
        # (num_blocks, PAGE_SIZE, N_KV, HEAD_DIM), so token slot t of the pool
        # (t = page * PAGE_SIZE + position inside the page) and KV head g start
        # at element (t * N_KV + g) * HEAD_DIM.
        slot = page.to(tl.int64) * PAGE_SIZE + offs_n % PAGE_SIZE    # (BLOCK_N,) int64
        tile = (slot * N_KV + g)[:, None] * HEAD_DIM + offs_d[None, :]

        k = tl.load(k_ptr + tile, mask=mask_n[:, None], other=0.0)   # (BLOCK_N, HEAD_DIM)

        # From here to the end of the loop the code is kernel A's, line for line.
        # scores = q @ k^T  ->  (GROUPS, BLOCK_N), fp32
        if DOT_MODE == 0:
            s = tl.sum(q.to(tl.float32)[:, None, :] * k.to(tl.float32)[None, :, :], axis=2)
        elif DOT_MODE == 1:
            s = tl.dot(q, k.T)                   # fp16 x fp16 -> fp32
        else:
            s = tl.dot(q.to(tl.float32), k.to(tl.float32).T, input_precision="ieee")
        s = s * scale
        # A masked token loaded K = 0, which would score 0, not "absent".
        s = tl.where(mask_n[None, :], s, float("-inf"))

        # Online softmax update. Every tile has at least one real token
        # (start < hi), so m_new is finite and m - m_new is never inf - inf.
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)                # rescales everything seen so far
        p = tl.exp(s - m_new[:, None])           # masked tokens -> exp(-inf) = 0
        l = l * alpha + tl.sum(p, axis=1)

        v = tl.load(v_ptr + tile, mask=mask_n[:, None], other=0.0)   # (BLOCK_N, HEAD_DIM)

        # acc += p @ v  ->  (GROUPS, HEAD_DIM)
        if DOT_MODE == 0:
            pv = tl.sum(p[:, :, None] * v.to(tl.float32)[None, :, :], axis=1)
        elif DOT_MODE == 1:
            pv = tl.dot(p.to(tl.float16), v)
        else:
            pv = tl.dot(p, v.to(tl.float32), input_precision="ieee")
        acc = acc * alpha[:, None] + pv
        m = m_new

    if SINGLE_PASS:
        # One split: normalise and write the answer. No second kernel.
        o = acc / l[:, None]
        tl.store(out_ptr + q_row[:, None] + offs_d[None, :], o.to(tl.float16))
    else:
        # Scratch layout: pm, pl are (B*N_KV, n_splits, GROUPS); pa adds HEAD_DIM.
        # Identical to kernel A's, which is why its _combine can read it.
        row = (pid * n_splits + split) * GROUPS + offs_g             # (GROUPS,)
        tl.store(pm_ptr + row, m)
        tl.store(pl_ptr + row, l)
        tl.store(pa_ptr + row[:, None] * HEAD_DIM + offs_d[None, :], acc)


# ---------------------------------------------------------------------------
# Autotuning: the same candidates as kernel A, so that a difference in the
# winning configuration is caused by the gather and not by the search space.
# ---------------------------------------------------------------------------
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": bn}, num_warps=nw, num_stages=ns)
    for bn, nw, ns in [
        (32, 2, 2), (32, 4, 2), (32, 8, 2),
        (64, 2, 2), (64, 4, 2), (64, 8, 2), (64, 4, 3),
        (128, 2, 2), (128, 4, 2), (128, 8, 2), (128, 4, 3), (128, 8, 3),
    ]
]

AUTOTUNE_KEY = ["HEAD_DIM", "GROUPS", "PAGE_SIZE", "DOT_MODE", "SINGLE_PASS"]


class TritonPagedDecodeAttention(TritonDecodeAttention):
    """
    Owns the scratch buffers and launches the kernels.

        attn = TritonPagedDecodeAttention(n_heads=32, n_kv=8, head_dim=64, max_batch=64)
        out = attn(q, k_pool, v_pool, kv_indptr, kv_indices, kv_last_page_len, scale,
                   max_len=longest_sequence)

    A subclass of TritonDecodeAttention only to share its scratch buffers,
    `choose_splits` and SM count; the call takes a page pool and a page table
    where kernel A takes padded K, V and lens.

    config: None -> autotune on first use. Or a dict such as
            {"BLOCK_N": 64, "num_warps": 4, "num_stages": 2} to pin one.
            BLOCK_N must be a power of two (tl.arange) but need not be a
            multiple of the page size.
    """

    def __init__(self, n_heads, n_kv, head_dim, max_batch, device="cuda:0",
                 dot_mode=DOT_MANUAL, config=None, page_size=PAGE_SIZE):
        super().__init__(n_heads, n_kv, head_dim, max_batch, device=device,
                         dot_mode=dot_mode, config=config, kv_layout="NHD")
        assert page_size >= 1
        if config is not None and "BLOCK_N" in config:
            bn = config["BLOCK_N"]
            assert bn & (bn - 1) == 0, "BLOCK_N must be a power of two"
        self.page_size = page_size

    _jit_kernel = staticmethod(lambda: _partial_paged)

    def _new_tuner(self):      # one tuner per (B, max_len, n_splits), as in kernel A
        return triton.autotune(configs=AUTOTUNE_CONFIGS, key=AUTOTUNE_KEY)(_partial_paged)

    def longest(self, kv_indptr, kv_last_page_len) -> int:
        """
        Length of the longest sequence in the page table. Reads the result back
        to the host, so it SYNCHRONIZES the device: call it when the table
        changes, not on every attention call, and pass the answer as max_len.
        """
        n_pages = kv_indptr[1:] - kv_indptr[:-1]
        return int(((n_pages - 1) * self.page_size + kv_last_page_len).max())

    def __call__(self, q, k_pool, v_pool, kv_indptr, kv_indices, kv_last_page_len, scale,
                 n_splits=None, out=None, max_len=None):
        """
        max_len: an upper bound on every sequence's length; it plays the role of
        kernel A's padded length L (it sets the split width). Tokens at or past
        n_splits * ceil(max_len / n_splits) are NOT read, so a bound that is too
        small silently drops context. None -> computed with `longest` (a sync).
        """
        B = q.shape[0]
        assert B <= self.max_batch
        assert q.dtype == k_pool.dtype == v_pool.dtype == torch.float16
        assert kv_indptr.dtype == kv_indices.dtype == kv_last_page_len.dtype == torch.int32, \
            "the page table must be int32"
        assert kv_indptr.shape[0] == B + 1 and kv_last_page_len.shape[0] == B
        assert q.stride(-1) == 1
        assert k_pool.shape == v_pool.shape, "k_pool and v_pool must share a layout"
        assert tuple(k_pool.shape[1:]) == (self.page_size, self.n_kv, self.head_dim), \
            "pools must be (num_blocks, page_size, n_kv, head_dim)"
        # The kernel computes pool offsets from the shape, not from strides.
        assert k_pool.is_contiguous() and v_pool.is_contiguous()
        assert kv_indptr.is_contiguous() and kv_indices.is_contiguous() \
            and kv_last_page_len.is_contiguous()

        if out is None:
            out = torch.empty(B, self.n_heads, self.head_dim, dtype=torch.float16, device=q.device)
        assert out.stride() == q.stride(), "out must share q's layout"

        L = self.longest(kv_indptr, kv_last_page_len) if max_len is None else int(max_len)
        assert L >= 1
        S = self.choose_splits(B, L) if n_splits is None else n_splits
        assert 1 <= S <= MAX_SPLITS
        chunk = -(-L // S)
        single = S == 1

        kernel, extra = self._kernel_for(B, L, S)
        kernel[(B * self.n_kv, S)](
            q, k_pool, v_pool,
            kv_indptr, kv_indices, kv_last_page_len,
            self.pm, self.pl, self.pa, out,
            q.stride(0), q.stride(1),
            float(scale), chunk, S,
            N_KV=self.n_kv, GROUPS=self.groups, HEAD_DIM=self.head_dim,
            PAGE_SIZE=self.page_size,
            DOT_MODE=self.dot_mode, SINGLE_PASS=single,
            **extra,
        )
        if not single:
            _combine[(B * self.n_kv,)](
                self.pm, self.pl, self.pa, out,
                out.stride(0), out.stride(1), S,
                N_KV=self.n_kv, GROUPS=self.groups, HEAD_DIM=self.head_dim,
                MAX_S=MAX_SPLITS,
            )
        return out
