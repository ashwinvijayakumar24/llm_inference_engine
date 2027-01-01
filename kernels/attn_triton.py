"""
Decode attention in Triton — batched, contiguous, padded ("kernel A").

Triton is a Python-embedded language for GPU kernels (triton-lang.org; not the
NVIDIA inference server). You write operations on small fixed-size TILES of
data; the compiler decides how threads, registers and shared memory carry them
out. Written against Triton 3.9.0, the version PyTorch 2.16 pins.

WHAT IT COMPUTES
----------------
The same thing as kernels/attention_decode.cu, with a batch axis and a length
per sequence:

    q:    (B, n_heads, head_dim)        one new query token per sequence
    k, v: (B, n_kv, L, head_dim)        "HND" layout, or
          (B, L, n_kv, head_dim)        "NHD" layout (the engine cache's order)
    lens: (B,)                          sequence b uses tokens [0, lens[b]); every lens[b] >= 1
                                        (a length of 0 gives 0/0 = NaN; not checked, a check would sync)
    out:  (B, n_heads, head_dim)

fp16 in and out, fp32 accumulation. Query head h reads KV head h // GROUPS.

HOW THE WORK IS DIVIDED (compare with the CUDA v3 kernel)
---------------------------------------------------------
CUDA v3 launches one BLOCK per (query head, split) with head_dim THREADS, and
each thread handles one token at a time. Here the unit is a PROGRAM — one
instance of the function below — and the grid is

    (B * n_kv, n_splits)

so one program owns one sequence, one KV head and one slice of the context. It
serves all GROUPS query heads of that KV head at once, which means the K and V
data are read from memory ONCE instead of GROUPS times. Inside, it walks its
slice in tiles of BLOCK_N tokens.

Pass 1 (`_partial`) reduces each slice to a partial softmax state (m, l, acc).
Pass 2 (`_combine`) merges the slices. With n_splits == 1 the first kernel
writes the final answer and pass 2 is never launched.

The plain-PyTorch transcription of this algorithm is attn_tile_emulation.py;
read the two side by side.

STATUS: see docs/triton/FINDINGS.md for what has and has not been run.
"""

import torch
import triton
import triton.language as tl

# How the two matrix products are computed. Chosen at compile time.
# Measured (docs/triton/FINDINGS.md, 2026-12-26): DOT_FP16 reaches the memory-bandwidth
# ceiling on an H200 and an L40S. DOT_MANUAL is 7.6x slower on the H200 and 1.5x on the
# L40S: it needs 250 registers per thread, which caps occupancy at 12.5%.
DOT_MANUAL = 0   # broadcast multiply + tl.sum, all fp32 (mirrors the CUDA kernel; the teaching case)
DOT_FP16 = 1     # tl.dot on fp16 tiles (tensor cores; p is rounded to fp16). The default.
DOT_FP32 = 2     # tl.dot on fp32 tiles, IEEE precision (see the note at the call)

MAX_SPLITS = 16  # tile size of the combine kernel's split axis; a power of two
# In DOT_FP16 mode a context shorter than this is not split. Measured on an A100, H100 and
# H200 (docs/triton/FINDINGS.md, split-count sweep): the combine launch costs 11 to 23 us,
# and a single program reads 8,192 tokens in about that time, so splitting loses up to 25%
# at L = 2,048 and 8,192 and wins 2 to 3.7x at L = 32,768. The manual mode is slower per
# token and gains from splitting at every length measured, so it keeps the old rule.
MIN_SPLIT_CONTEXT_FP16 = 16384


# do_not_specialize: by default Triton compiles a separate binary when an integer
# argument equals 1 or is divisible by 16. chunk and n_splits change from call to
# call, so that default would only multiply compile time.
@triton.jit(do_not_specialize=["chunk", "n_splits"])
def _partial(
    q_ptr, k_ptr, v_ptr, lens_ptr,
    pm_ptr, pl_ptr, pa_ptr,             # scratch for partial states (pass 2 input)
    out_ptr,                            # written only when SINGLE_PASS
    stride_qb, stride_qh,               # q/out strides in ELEMENTS: batch, head
    stride_kb, stride_kh, stride_kn,    # k/v strides in elements: batch, KV head, token
    scale, chunk, n_splits,             # runtime scalars (see do_not_specialize above)
    N_KV: tl.constexpr,                 # constexpr = known at compile time. Triton
    GROUPS: tl.constexpr,               # compiles one specialised binary per distinct
    HEAD_DIM: tl.constexpr,             # combination of these values.
    BLOCK_N: tl.constexpr,
    DOT_MODE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    # --- Which program am I? (CUDA: blockIdx.x / blockIdx.y) ---------------
    pid = tl.program_id(0).to(tl.int64)     # int64: offsets below can pass 2^31
    split = tl.program_id(1)
    b = pid // N_KV                         # sequence
    g = pid % N_KV                          # KV head

    # --- This program's slice of the context -------------------------------
    seq_len = tl.load(lens_ptr + b)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, seq_len)    # never read past the sequence's length

    # tl.arange builds an index VECTOR; combining two with [:, None] / [None, :]
    # builds a 2-D tile of offsets. This is how Triton addresses a tile.
    offs_g = tl.arange(0, GROUPS)
    offs_d = tl.arange(0, HEAD_DIM)

    # --- Load the Q tile once: (GROUPS, HEAD_DIM) --------------------------
    q_row = b * stride_qb + (g * GROUPS + offs_g) * stride_qh       # (GROUPS,)
    q = tl.load(q_ptr + q_row[:, None] + offs_d[None, :])           # fp16

    # --- Online softmax state, one entry per query head of the group -------
    m = tl.full([GROUPS], float("-inf"), dtype=tl.float32)   # running max score
    l = tl.zeros([GROUPS], dtype=tl.float32)                 # running sum of exp(s - m)
    acc = tl.zeros([GROUPS, HEAD_DIM], dtype=tl.float32)     # running sum of exp(s - m) * V

    kv_base = b * stride_kb + g * stride_kh

    # If the slice is empty (hi <= lo) the loop body never runs and the state
    # stays (m=-inf, l=0, acc=0), which pass 2 gives weight exactly 0.
    for start in range(lo, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < hi                     # which tokens of this tile exist
        tile = kv_base + offs_n.to(tl.int64)[:, None] * stride_kn + offs_d[None, :]

        # MASKED LOAD: where the mask is false nothing is read from memory and
        # the element takes the value `other`. This replaces a bounds `if`.
        k = tl.load(k_ptr + tile, mask=mask_n[:, None], other=0.0)   # (BLOCK_N, HEAD_DIM)

        # scores = q @ k^T  ->  (GROUPS, BLOCK_N), fp32
        if DOT_MODE == 0:
            s = tl.sum(q.to(tl.float32)[:, None, :] * k.to(tl.float32)[None, :, :], axis=2)
        elif DOT_MODE == 1:
            s = tl.dot(q, k.T)                   # fp16 x fp16 -> fp32
        else:
            # Without input_precision="ieee" Triton runs an fp32 dot in TF32
            # (19-bit inputs, truncated), which would not be an fp32 result.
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
        row = (pid * n_splits + split) * GROUPS + offs_g             # (GROUPS,)
        tl.store(pm_ptr + row, m)
        tl.store(pl_ptr + row, l)
        tl.store(pa_ptr + row[:, None] * HEAD_DIM + offs_d[None, :], acc)


@triton.jit(do_not_specialize=["n_splits"])
def _combine(
    pm_ptr, pl_ptr, pa_ptr, out_ptr,
    stride_ob, stride_oh,
    n_splits,
    N_KV: tl.constexpr, GROUPS: tl.constexpr, HEAD_DIM: tl.constexpr,
    MAX_S: tl.constexpr,
):
    """Pass 2: grid (B * N_KV,). Merge the partial states of all splits."""
    pid = tl.program_id(0).to(tl.int64)
    b = pid // N_KV
    g = pid % N_KV

    offs_s = tl.arange(0, MAX_S)
    offs_g = tl.arange(0, GROUPS)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_s = offs_s < n_splits                   # the split axis is a masked tile too

    idx = (pid * n_splits + offs_s)[:, None] * GROUPS + offs_g[None, :]     # (MAX_S, GROUPS)
    pm = tl.load(pm_ptr + idx, mask=mask_s[:, None], other=float("-inf"))
    pl = tl.load(pl_ptr + idx, mask=mask_s[:, None], other=0.0)

    # Split 0 is never empty (lens >= 1), so m is finite.
    m = tl.max(pm, axis=0)                       # (GROUPS,) global max
    w = tl.exp(pm - m[None, :])                  # weight of each split; empty -> 0
    l = tl.sum(pl * w, axis=0)

    pa = tl.load(pa_ptr + idx[:, :, None] * HEAD_DIM + offs_d[None, None, :],
                 mask=mask_s[:, None, None], other=0.0)                     # (MAX_S, GROUPS, HEAD_DIM)
    acc = tl.sum(pa * w[:, :, None], axis=0)     # (GROUPS, HEAD_DIM)

    o = acc / l[:, None]
    o_row = b * stride_ob + (g * GROUPS + offs_g) * stride_oh
    tl.store(out_ptr + o_row[:, None] + offs_d[None, :], o.to(tl.float16))


# ---------------------------------------------------------------------------
# Autotuning: Triton compiles the kernel once per Config, times each, and keeps
# the fastest. The search runs the first time a new `key` value is seen. The key
# can only name kernel arguments, and batch size and context length are not
# arguments, so one tuner would reuse whatever won on the FIRST shape it saw for
# every later shape. The wrapper therefore keeps one tuner per (B, L, n_splits).
# Compiled binaries are cached on the kernel itself, so extra tuners only cost
# the timing runs.
# BLOCK_N    tokens per tile
# num_warps  warps (groups of 32 threads) per program
# num_stages software-pipelining depth for the loads in the loop
# ---------------------------------------------------------------------------
AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": bn}, num_warps=nw, num_stages=ns)
    for bn, nw, ns in [
        (32, 2, 2), (32, 4, 2), (32, 8, 2),
        (64, 2, 2), (64, 4, 2), (64, 8, 2), (64, 4, 3),
        (128, 2, 2), (128, 4, 2), (128, 8, 2), (128, 4, 3), (128, 8, 3),
    ]
]

AUTOTUNE_KEY = ["HEAD_DIM", "GROUPS", "DOT_MODE", "SINGLE_PASS"]


# Streaming multiprocessors per GPU: the hardware units programs are scheduled on.
_SM_COUNT = {"A100": 108, "H100": 132, "H200": 132, "L40S": 142}


def _sm_count(device) -> int:
    name = torch.cuda.get_device_name(device)
    for key, n in _SM_COUNT.items():
        if key in name:
            return n
    return 108


class TritonDecodeAttention:
    """
    Owns the scratch buffers and launches the kernels.

        attn = TritonDecodeAttention(n_heads=32, n_kv=8, head_dim=64, max_batch=64)
        out = attn(q, k, v, lens, scale)

    Asynchronous like any PyTorch op: the call returns once the kernels are
    queued. Nothing here synchronizes the device.

    config: None -> autotune on first use. Or a dict such as
            {"BLOCK_N": 64, "num_warps": 4, "num_stages": 2} to pin one
            configuration (what the benchmark and the tests do).
    """

    def __init__(self, n_heads, n_kv, head_dim, max_batch, device="cuda:0",
                 dot_mode=DOT_FP16, config=None, kv_layout="HND"):
        groups = n_heads // n_kv
        assert n_heads % n_kv == 0, "n_heads must be a multiple of n_kv"
        # tl.arange needs power-of-two lengths.
        assert groups & (groups - 1) == 0, "group size must be a power of two"
        assert head_dim & (head_dim - 1) == 0, "head_dim must be a power of two"
        assert kv_layout in ("HND", "NHD")
        self.n_heads, self.n_kv, self.head_dim, self.groups = n_heads, n_kv, head_dim, groups
        self.max_batch, self.device = max_batch, torch.device(device)
        self.dot_mode, self.config, self.kv_layout = dot_mode, config, kv_layout
        self.n_sm = _sm_count(self.device)
        if config is not None and dot_mode != DOT_MANUAL:
            # In p @ v the tile size is the inner dimension of tl.dot, and Triton
            # requires that to be at least 16 on NVIDIA GPUs.
            assert config.get("BLOCK_N", 16) >= 16, \
                "the tl.dot modes need BLOCK_N >= 16; use dot_mode=DOT_MANUAL for smaller tiles"

        rows = max_batch * n_kv * MAX_SPLITS * groups
        self.pm = torch.empty(rows, dtype=torch.float32, device=device)
        self.pl = torch.empty(rows, dtype=torch.float32, device=device)
        self.pa = torch.empty(rows * head_dim, dtype=torch.float32, device=device)
        self._tuners, self._last_tuner = {}, None

    # The two hooks a subclass (the paged kernel) replaces.
    _jit_kernel = staticmethod(lambda: _partial)

    def _new_tuner(self):
        return triton.autotune(configs=AUTOTUNE_CONFIGS, key=AUTOTUNE_KEY)(_partial)

    def _kernel_for(self, B, L, S):
        """The pinned kernel, or the autotuner belonging to this shape."""
        if self.config is not None:
            return self._jit_kernel(), self.config
        shape = (B, L, S)
        if shape not in self._tuners:
            self._tuners[shape] = self._new_tuner()
        self._last_tuner = self._tuners[shape]
        return self._last_tuner, {}

    def choose_splits(self, batch: int, L: int) -> int:
        """
        Enough programs to keep every SM busy (about two each), but no split
        shorter than 256 tokens. A large batch already fills the GPU, so it gets
        one split and skips the combine launch entirely. So does a short context
        in DOT_FP16 mode (see MIN_SPLIT_CONTEXT_FP16).
        """
        if self.dot_mode == DOT_FP16 and L < MIN_SPLIT_CONTEXT_FP16:
            return 1
        want = -(-2 * self.n_sm // (batch * self.n_kv))          # ceil
        return max(1, min(want, MAX_SPLITS, -(-L // 256)))

    def __call__(self, q, k, v, lens, scale, n_splits=None, out=None):
        B = q.shape[0]
        assert B <= self.max_batch
        assert q.dtype == k.dtype == v.dtype == torch.float16
        assert lens.dtype == torch.int32, "lens must be int32"
        assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
        assert k.stride() == v.stride(), "k and v must share a layout"
        if self.kv_layout == "HND":       # (B, n_kv, L, D)
            L, kh, kn = k.shape[2], k.stride(1), k.stride(2)
        else:                             # (B, L, n_kv, D)
            L, kh, kn = k.shape[1], k.stride(2), k.stride(1)

        if out is None:
            out = torch.empty(B, self.n_heads, self.head_dim, dtype=torch.float16, device=q.device)
        assert out.stride() == q.stride(), "out must share q's layout"

        S = self.choose_splits(B, L) if n_splits is None else n_splits
        assert 1 <= S <= MAX_SPLITS
        chunk = -(-L // S)
        single = S == 1

        kernel, extra = self._kernel_for(B, L, S)
        kernel[(B * self.n_kv, S)](
            q, k, v, lens, self.pm, self.pl, self.pa, out,
            q.stride(0), q.stride(1),
            k.stride(0), kh, kn,
            float(scale), chunk, S,
            N_KV=self.n_kv, GROUPS=self.groups, HEAD_DIM=self.head_dim,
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

    def best_config(self):
        """The pinned configuration, or what autotuning picked for the last shape called."""
        return self.config if self.config is not None else self._last_tuner.best_config
