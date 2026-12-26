"""
Triton decode-attention kernel tests (kernel B: batched, paged).

Runs on a Linux GPU node only: needs CUDA and Triton. Skips cleanly elsewhere.
The same edge cases are pinned on CPU by tests/test_attention_paged_emulation.py.

Gate: max-abs-diff < 1e-3 against the fp32 torch reference, the same bar kernel
A and the CUDA kernels are held to. Inputs are generated padded, as for kernel
A, and moved into a page pool with a shuffled page table whose unused slots are
NaN, so every test also checks that nothing outside the table is read. Parity
with kernel A is always checked; parity with FlashInfer when it is installed.
"""

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "build"))
sys.path.insert(0, str(_ROOT / "kernels"))

try:
    import triton  # noqa: F401
    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and _HAVE_TRITON), reason="needs CUDA + Triton"
)

try:
    import flashinfer  # noqa: F401
    _HAVE_FLASHINFER = True
except Exception:       # a wheel built for another CUDA fails with more than ImportError
    _HAVE_FLASHINFER = False

N_HEADS, N_KV, D = 32, 8, 64
SCALE = 1.0 / D ** 0.5
DEV = "cuda:0"
PAGE = 16
PIN = {"BLOCK_N": 32, "num_warps": 4, "num_stages": 2}   # small tile: boundaries are cheap to hit


def _inputs(B, L, seed, lens=None, n_heads=N_HEADS, n_kv=N_KV, d=D, amp=0.1):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(B, n_heads, d, generator=g) * amp).half().to(DEV)
    k = (torch.randn(B, n_kv, L, d, generator=g) * amp).half().to(DEV)
    v = (torch.randn(B, n_kv, L, d, generator=g) * 0.1).half().to(DEV)
    if lens is None:
        lens = torch.randint(1, L + 1, (B,), generator=g)
    return q, k, v, torch.as_tensor(lens, dtype=torch.int32).to(DEV)


def _paged(k, v, lens, **kw):
    """(k_pool, v_pool, kv_indptr, kv_indices, kv_last_page_len): shuffled pages, NaN elsewhere."""
    from attn_paged_emulation import build_paged_cache
    return build_paged_cache(k, v, lens.tolist(), **kw)


def _attn(max_batch=8, n_heads=N_HEADS, n_kv=N_KV, d=D, **kw):
    from attn_triton_paged import TritonPagedDecodeAttention
    kw.setdefault("config", PIN)
    return TritonPagedDecodeAttention(n_heads, n_kv, d, max_batch, device=DEV, **kw)


def _ref(q, k, v, lens, scale=SCALE):
    from attn_reference import attention_decode_batched_reference
    return attention_decode_batched_reference(q, k, v, lens, scale)


def _diff(a, b):
    return (a.float() - b.float()).abs().max().item()


@pytest.mark.parametrize("L", [1, 7, 16, 64, 333, 2048])
@pytest.mark.parametrize("n_splits", [1, 2, 4, 16])
def test_matches_reference(L, n_splits):
    q, k, v, lens = _inputs(3, L, seed=L)
    got = _attn()(q, *_paged(k, v, lens, seed=L), SCALE, n_splits=n_splits)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_hard_gate_100_random_inputs():
    attn, worst = _attn(), 0.0
    for seed in range(100):
        L = 1 + (seed * 37) % 512
        q, k, v, lens = _inputs(1 + seed % 4, L, seed=1000 + seed)
        d = _diff(attn(q, *_paged(k, v, lens, seed=seed), SCALE), _ref(q, k, v, lens))
        worst = max(worst, d)
        assert d < 1e-3, f"seed={seed} L={L}: diff {d:.2e}"
    print(f"\n  worst diff across 100 inputs: {worst:.2e}")


@pytest.mark.parametrize("L", [1, 7, 64, 333, 2048])
@pytest.mark.parametrize("n_splits", [1, 4])
def test_parity_with_kernel_a(L, n_splits):
    """
    Same logical inputs, same tile size, same split width (max_len = the padded
    L): the two kernels run the same arithmetic on the same tiles and differ
    only in addressing. Allowed to differ by one fp16 rounding step, no more.
    """
    from attn_triton import TritonDecodeAttention
    q, k, v, lens = _inputs(3, L, seed=L)
    a = TritonDecodeAttention(N_HEADS, N_KV, D, 8, device=DEV, config=PIN)(
        q, k, v, lens, SCALE, n_splits=n_splits)
    b = _attn()(q, *_paged(k, v, lens, seed=L), SCALE, n_splits=n_splits, max_len=L)
    d = _diff(a, b)
    print(f"\n  kernel A vs kernel B, L={L} n_splits={n_splits}: diff {d:.2e}")
    assert d < 1e-4


@pytest.mark.skipif(not _HAVE_FLASHINFER, reason="flashinfer not installed")
@pytest.mark.parametrize("lens", [[64], [1, 16, 17, 333], [2048, 5, 700, 1024]])
def test_parity_with_flashinfer_paged_decode(lens):
    """
    Both read the SAME pool tensors through the SAME page table. The unused
    slots hold 0 here, not NaN: this test compares two kernels' answers and
    should not depend on how FlashInfer treats memory outside the table.
    """
    import flashinfer
    B = len(lens)
    q, k, v, lens = _inputs(B, max(lens), seed=B, lens=lens)
    k_pool, v_pool, indptr, indices, last = _paged(k, v, lens, fill=0.0, seed=B)
    ws = torch.empty(128 * 2**20, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    w.plan(indptr, indices, last, N_HEADS, N_KV, D, PAGE,
           q_data_type=torch.float16, kv_data_type=torch.float16)
    want = w.run(q, (k_pool, v_pool))        # FlashInfer's default scale is 1/sqrt(head_dim)
    got = _attn()(q, k_pool, v_pool, indptr, indices, last, SCALE)
    assert _diff(want, _ref(q, k, v, lens)) < 1e-3, "FlashInfer itself is off: check the pool builder"
    assert _diff(got, want) < 1e-3


def test_gqa_mapping():
    """V is a distinct constant per KV head, so the output names the head read."""
    B, L = 2, 20
    q = torch.zeros(B, N_HEADS, D, dtype=torch.float16, device=DEV)
    k = torch.zeros(B, N_KV, L, D, dtype=torch.float16, device=DEV)
    v = torch.empty(B, N_KV, L, D, dtype=torch.float16, device=DEV)
    for kvh in range(N_KV):
        v[:, kvh] = float(kvh + 1)
    lens = torch.full((B,), L, dtype=torch.int32, device=DEV)
    out = _attn()(q, *_paged(k, v, lens), SCALE).float()
    for h in range(N_HEADS):
        assert torch.allclose(out[:, h], torch.full_like(out[:, h], h // (N_HEADS // N_KV) + 1.0), atol=1e-2)


@pytest.mark.parametrize("length", [1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49,
                                    63, 64, 65, 127, 128, 129, 255, 256])
def test_page_tile_and_split_boundaries(length):
    """One below, at and one above page (16), tile (32) and split (64) edges."""
    q, k, v, lens = _inputs(1, 256, seed=length, lens=[length])
    got = _attn()(q, *_paged(k, v, lens, seed=length), SCALE, n_splits=4, max_len=256)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("n_splits", [1, 4])
def test_last_page_full_and_partial_in_one_batch(n_splits):
    q, k, v, lens = _inputs(5, 96, seed=11, lens=[16, 96, 95, 81, 1])
    paged = _paged(k, v, lens, seed=11)
    assert paged[4].tolist() == [16, 16, 15, 1, 1]
    got = _attn()(q, *paged, SCALE, n_splits=n_splits)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("fill", [float("nan"), float("inf"), 6.0e4])
@pytest.mark.parametrize("n_splits", [1, 4])
def test_unused_slots_and_unused_pages_do_not_leak(fill, n_splits):
    q, k, v, lens = _inputs(4, 200, seed=1, lens=[1, 50, 130, 200])
    paged = _paged(k, v, lens, extra_pages=5, fill=fill, seed=1)
    got = _attn()(q, *paged, SCALE, n_splits=n_splits)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("n_splits", [1, 4])
def test_page_zero_may_be_garbage(n_splits):
    """A masked token's page id is 0; page 0 (unused, NaN) must not be read through it."""
    q, k, v, lens = _inputs(3, 90, seed=3, lens=[3, 40, 90])
    k_pool, v_pool, indptr, indices, last = _paged(k, v, lens, seed=3)
    poison = torch.full_like(k_pool[:1], float("nan"))
    k_pool, v_pool = torch.cat([poison, k_pool]), torch.cat([poison, v_pool])
    got = _attn()(q, k_pool, v_pool, indptr, indices + 1, last, SCALE, n_splits=n_splits)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_page_assignment_does_not_change_the_answer():
    q, k, v, lens = _inputs(3, 200, seed=4)
    attn = _attn()
    base = attn(q, *_paged(k, v, lens, shuffle=False), SCALE, n_splits=4).clone()
    for seed in (0, 1, 2):
        got = attn(q, *_paged(k, v, lens, shuffle=True, seed=seed), SCALE, n_splits=4)
        assert _diff(got, base) < 1e-5


def test_two_sequences_may_share_pages():
    """Prefix sharing: sequence 1's page list points at sequence 0's first three pages."""
    q, k, v, _ = _inputs(2, 100, seed=5)
    k[1], v[1] = k[0], v[0]
    lens = torch.tensor([100, 40], dtype=torch.int32, device=DEV)
    k_pool, v_pool, _, indices, _ = _paged(k[:1], v[:1], lens[:1], seed=5)
    indptr = torch.tensor([0, 7, 10], dtype=torch.int32, device=DEV)
    indices = torch.cat([indices, indices[:3]])
    last = torch.tensor([4, 8], dtype=torch.int32, device=DEV)
    for n_splits in (1, 4):
        got = _attn()(q, k_pool, v_pool, indptr, indices, last, SCALE, n_splits=n_splits)
        assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_sequence_shorter_than_one_split():
    q, k, v, lens = _inputs(2, 1024, seed=2, lens=[3, 70])
    got = _attn()(q, *_paged(k, v, lens), SCALE, n_splits=16, max_len=1024)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_large_scores_stay_finite():
    q, k, v, lens = _inputs(2, 300, seed=3, amp=4.0)
    got = _attn()(q, *_paged(k, v, lens), SCALE, n_splits=4)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 2e-3


def test_batch_rows_are_independent():
    q, k, v, lens = _inputs(5, 300, seed=4)
    k_pool, v_pool, indptr, indices, last = _paged(k, v, lens, seed=4)
    attn = _attn()
    full = attn(q, k_pool, v_pool, indptr, indices, last, SCALE, n_splits=2, max_len=300).clone()
    for b in range(5):
        # A one-row table over the same pool: indptr restarts at 0, the page ids do not move.
        row = indices[indptr[b]:indptr[b + 1]].contiguous()
        ip = torch.tensor([0, row.numel()], dtype=torch.int32, device=DEV)
        one = attn(q[b:b + 1], k_pool, v_pool, ip, row, last[b:b + 1], SCALE, n_splits=2, max_len=300)
        assert _diff(one[0], full[b]) < 1e-5


def test_split_count_does_not_change_the_answer():
    q, k, v, lens = _inputs(2, 2048, seed=5)
    paged = _paged(k, v, lens, seed=5)
    attn = _attn()
    base = attn(q, *paged, SCALE, n_splits=1).clone()
    for s in (2, 4, 8, 16):
        assert _diff(attn(q, *paged, SCALE, n_splits=s), base) < 5e-4


def test_max_len_defaults_to_the_longest_sequence():
    q, k, v, lens = _inputs(3, 300, seed=8, lens=[10, 170, 44])
    paged = _paged(k, v, lens)
    attn = _attn()
    assert attn.longest(paged[2], paged[4]) == 170
    auto = attn(q, *paged, SCALE, n_splits=4).clone()
    assert _diff(attn(q, *paged, SCALE, n_splits=4, max_len=170), auto) < 1e-5
    assert _diff(auto, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("dot_mode", [0, 1, 2])
def test_dot_modes(dot_mode):
    """Manual fp32, tl.dot fp16 (4-row tile on tensor cores), tl.dot fp32."""
    q, k, v, lens = _inputs(3, 700, seed=6)
    got = _attn(dot_mode=dot_mode)(q, *_paged(k, v, lens, seed=6), SCALE, n_splits=2)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("block_n", [8, 16, 128])
def test_tile_size_is_independent_of_the_page_size(block_n):
    """8 is smaller than a page and not a multiple of it; a tile may start mid-page."""
    q, k, v, lens = _inputs(2, 150, seed=block_n, lens=[150, 41])
    pin = {"BLOCK_N": block_n, "num_warps": 4, "num_stages": 2}
    # tl.dot needs an inner dimension of at least 16, so a tile of 8 tokens is
    # only possible with the manual product (dot_mode 0).
    mode = 0 if block_n < 16 else 1
    for s in (1, 3):
        got = _attn(config=pin, dot_mode=mode)(q, *_paged(k, v, lens, seed=1), SCALE, n_splits=s)
        assert _diff(got, _ref(q, k, v, lens)) < 1e-3, f"BLOCK_N={block_n} n_splits={s}"


def test_dot_modes_reject_a_tile_smaller_than_16():
    with pytest.raises(AssertionError, match="BLOCK_N >= 16"):
        _attn(config={"BLOCK_N": 8, "num_warps": 4, "num_stages": 2}, dot_mode=1)


def test_every_autotune_config_is_correct():
    """Autotuning picks by speed only, so each candidate must be right."""
    from attn_triton_paged import AUTOTUNE_CONFIGS
    q, k, v, lens = _inputs(2, 600, seed=7)
    paged = _paged(k, v, lens, seed=7)
    ref = _ref(q, k, v, lens)
    for cfg in AUTOTUNE_CONFIGS:
        pin = {**cfg.kwargs, "num_warps": cfg.num_warps, "num_stages": cfg.num_stages}
        for s in (1, 4):
            d = _diff(_attn(config=pin)(q, *paged, SCALE, n_splits=s), ref)
            assert d < 1e-3, f"{pin} n_splits={s}: diff {d:.2e}"


def test_autotuned_path_and_default_splits():
    q, k, v, lens = _inputs(2, 1500, seed=8)
    attn = _attn(config=None)
    assert _diff(attn(q, *_paged(k, v, lens, seed=8), SCALE), _ref(q, k, v, lens)) < 1e-3
    print(f"\n  autotune picked: {attn.best_config()}")


@pytest.mark.parametrize("n_heads,n_kv,d", [(32, 32, 64), (32, 8, 128), (64, 8, 64)])
def test_other_head_layouts(n_heads, n_kv, d):
    q, k, v, lens = _inputs(2, 300, seed=9, n_heads=n_heads, n_kv=n_kv, d=d)
    got = _attn(n_heads=n_heads, n_kv=n_kv, d=d)(q, *_paged(k, v, lens, seed=9), 1.0 / d ** 0.5, n_splits=2)
    assert _diff(got, _ref(q, k, v, lens, 1.0 / d ** 0.5)) < 1e-3


@pytest.mark.parametrize("page_size", [4, 5, 64])
def test_other_page_sizes(page_size):
    """PAGE_SIZE is a compile-time constant; 5 shows it need not be a power of two."""
    q, k, v, lens = _inputs(3, 130, seed=page_size, lens=[130, 64, 9])
    paged = _paged(k, v, lens, page_size=page_size, seed=6)
    got = _attn(page_size=page_size)(q, *paged, SCALE, n_splits=2)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3
