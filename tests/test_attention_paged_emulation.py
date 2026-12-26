"""
CPU tests for the paged tile/split algorithm the Triton kernel B implements.

These run anywhere (no CUDA, no Triton). They pin the paged algorithm's edge
cases — page boundaries, partial last pages, shuffled and shared pages, garbage
outside the page table — before the real kernel is run on a GPU;
tests/test_attention_triton_paged.py then holds the kernel to the same cases.

The gold standard is the padded batched reference: paging changes where the
bytes live, never the answer.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kernels"))

from attn_paged_emulation import (  # noqa: E402
    attention_decode_paged_emulated, build_paged_cache, paged_lens,
)
from attn_reference import attention_decode_batched_reference  # noqa: E402
from attn_tile_emulation import attention_decode_emulated  # noqa: E402

N_HEADS, N_KV, D = 32, 8, 64
SCALE = 1.0 / D ** 0.5
PAGE = 16


def _inputs(B, L, seed, lens=None, n_heads=N_HEADS, n_kv=N_KV, d=D, amp=0.1):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(B, n_heads, d, generator=g) * amp).half()
    k = (torch.randn(B, n_kv, L, d, generator=g) * amp).half()
    v = (torch.randn(B, n_kv, L, d, generator=g) * 0.1).half()
    if lens is None:
        lens = torch.randint(1, L + 1, (B,), generator=g)
    return q, k, v, torch.as_tensor(lens)


def _diff(a, b):
    return (a.float() - b.float()).abs().max().item()


def _ref(q, k, v, lens, scale=SCALE):
    return attention_decode_batched_reference(q, k, v, lens, scale)


# ----------------------------------------------------------------------------
# The pool builder itself: a wrong builder would make every test below vacuous.
# ----------------------------------------------------------------------------

def test_builder_round_trips_and_poisons_everything_else():
    q, k, v, lens = _inputs(4, 100, seed=0, lens=[1, 16, 33, 100])
    k_pool, v_pool, indptr, indices, last = build_paged_cache(k, v, lens, seed=3)

    assert indptr.dtype == indices.dtype == last.dtype == torch.int32
    assert indptr.tolist() == [0, 1, 2, 5, 12]               # 1, 1, 3, 7 pages
    assert last.tolist() == [1, 16, 1, 4]                    # a full last page is 16, never 0
    assert paged_lens(indptr, last).tolist() == lens.tolist()
    assert len(set(indices.tolist())) == indices.numel()     # no page handed out twice
    assert indices.tolist() != sorted(indices.tolist())      # really shuffled

    used = torch.zeros(k_pool.shape[:2], dtype=torch.bool)
    for b, n in enumerate(lens.tolist()):
        pages = indices[indptr[b]:indptr[b + 1]].long()
        for pool, src in ((k_pool, k), (v_pool, v)):
            dense = pool[pages].reshape(-1, N_KV, D)[:n]     # the serving layer's _gather
            assert torch.equal(dense, src[b, :, :n].transpose(0, 1))
        flat_used = used[pages].reshape(-1)
        flat_used[:n] = True
        used[pages] = flat_used.reshape(-1, PAGE)
    assert not torch.isnan(k_pool[used]).any()
    assert torch.isnan(k_pool[~used]).all() and torch.isnan(v_pool[~used]).all()
    assert (~used).any(dim=1).sum() >= 3                     # unused pages and partial tails exist


# ----------------------------------------------------------------------------
# Against the reference
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("L", [1, 7, 16, 64, 333])
@pytest.mark.parametrize("n_splits", [1, 2, 4, 16])
@pytest.mark.parametrize("block_n", [32, 64])
def test_matches_reference(L, n_splits, block_n):
    q, k, v, lens = _inputs(3, L, seed=L)
    got = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens, seed=L),
                                          SCALE, n_splits, block_n)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("block_n", [1, 4, 8, 24, 40, 128])
@pytest.mark.parametrize("n_splits", [1, 3])
def test_tile_size_is_independent_of_the_page_size(block_n, n_splits):
    """
    The page id is looked up per token, so a tile may start and end anywhere
    inside a page: BLOCK_N need not be a multiple of 16. (The real kernel adds
    one restriction of its own — BLOCK_N must be a power of two for tl.arange —
    so of these it can run 1, 4, 8 and 128; 24 and 40 are emulation-only.)
    """
    q, k, v, lens = _inputs(2, 150, seed=block_n, lens=[150, 41])
    got = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens, seed=1),
                                          SCALE, n_splits, block_n)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("length", [1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49,
                                    63, 64, 65, 127, 128, 129, 255, 256])
def test_page_tile_and_split_boundaries(length):
    """Lengths one below, at and one above page (16), tile (32) and split (64) edges."""
    q, k, v, lens = _inputs(1, 256, seed=length, lens=[length])
    paged = build_paged_cache(k, v, lens, seed=length)
    assert paged[4].item() == (length - 1) % PAGE + 1        # last page: 1..16
    # max_len=256 keeps the split width at 64 whatever the length, as kernel A's padded L does.
    got = attention_decode_paged_emulated(q, *paged, SCALE, n_splits=4, block_n=32, max_len=256)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("n_splits", [1, 4])
def test_last_page_full_and_partial_in_one_batch(n_splits):
    q, k, v, lens = _inputs(5, 96, seed=11, lens=[16, 96, 95, 81, 1])
    paged = build_paged_cache(k, v, lens, seed=11)
    assert paged[4].tolist() == [16, 16, 15, 1, 1]
    got = attention_decode_paged_emulated(q, *paged, SCALE, n_splits, block_n=32)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_length_one():
    """One token: softmax over a single score is 1, so the output is that token's V."""
    q, k, v, lens = _inputs(2, 1, seed=12, lens=[1, 1])
    for n_splits in (1, 16):
        got = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens), SCALE, n_splits, 64)
        assert _diff(got, v[:, :, 0].repeat_interleave(N_HEADS // N_KV, dim=1)) < 1e-6


# ----------------------------------------------------------------------------
# Nothing outside the page table may be read
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("fill", [float("nan"), float("inf"), 6.0e4])
@pytest.mark.parametrize("n_splits", [1, 4])
def test_unused_slots_and_unused_pages_do_not_leak(fill, n_splits):
    """
    NaN and inf poison the output if they are read at all; a large finite value
    would not, but it would move the answer, so it catches a leak that a
    NaN-only test could miss behind a `where`.
    """
    q, k, v, lens = _inputs(4, 200, seed=1, lens=[1, 50, 130, 200])
    paged = build_paged_cache(k, v, lens, extra_pages=5, fill=fill, seed=1)
    got = attention_decode_paged_emulated(q, *paged, SCALE, n_splits, block_n=32)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_padded_region_of_the_source_never_reaches_the_pool():
    """NaN past lens[b] in the padded source: the builder must not copy it."""
    q, k, v, lens = _inputs(3, 100, seed=2, lens=[5, 48, 100])
    ref = _ref(q, k, v, lens)
    for b, n in enumerate(lens.tolist()):
        k[b, :, n:] = float("nan")
        v[b, :, n:] = float("nan")
    got = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens, fill=0.0), SCALE, 2, 32)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, ref) < 1e-3


def test_page_zero_may_be_garbage():
    """
    A masked token's page-id load returns 0 (other=0), so its pool offset
    points into page 0. That offset must never be read through: here page 0 is
    an unused page full of NaN.
    """
    q, k, v, lens = _inputs(3, 90, seed=3, lens=[3, 40, 90])
    k_pool, v_pool, indptr, indices, last = build_paged_cache(k, v, lens, seed=3)
    poison = torch.full_like(k_pool[:1], float("nan"))
    k_pool, v_pool = torch.cat([poison, k_pool]), torch.cat([poison, v_pool])
    indices = indices + 1
    assert 0 not in indices.tolist()
    for n_splits in (1, 4):
        got = attention_decode_paged_emulated(q, k_pool, v_pool, indptr, indices, last,
                                              SCALE, n_splits, block_n=64)
        assert torch.isfinite(got.float()).all()
        assert _diff(got, _ref(q, k, v, lens)) < 1e-3


# ----------------------------------------------------------------------------
# The page assignment must not matter
# ----------------------------------------------------------------------------

def test_shuffled_pages_give_the_identity_layout_answer_exactly():
    q, k, v, lens = _inputs(3, 200, seed=4)
    ident = build_paged_cache(k, v, lens, shuffle=False)
    assert ident[3].tolist() == list(range(ident[3].numel()))
    base = attention_decode_paged_emulated(q, *ident, SCALE, n_splits=4, block_n=32)
    for seed in (0, 1, 2):
        shuf = build_paged_cache(k, v, lens, shuffle=True, seed=seed)
        got = attention_decode_paged_emulated(q, *shuf, SCALE, n_splits=4, block_n=32)
        assert torch.equal(got, base)        # same values in the same order: bit-identical


def test_two_sequences_may_share_pages():
    """
    Prefix sharing, the reason a serving layer pages at all: sequence 1 is a
    prefix of sequence 0 and its page list points at sequence 0's own pages.
    Its last page (40 = 2 * 16 + 8) is a page sequence 0 uses in full.
    """
    q, k, v, _ = _inputs(2, 100, seed=5)
    k[1], v[1] = k[0], v[0]
    lens = torch.tensor([100, 40])
    k_pool, v_pool, indptr, indices, last = build_paged_cache(k[:1], v[:1], lens[:1], seed=5)
    indptr = torch.tensor([0, 7, 10], dtype=torch.int32)
    indices = torch.cat([indices, indices[:3]])
    last = torch.tensor([4, 8], dtype=torch.int32)
    for n_splits in (1, 4):
        got = attention_decode_paged_emulated(q, k_pool, v_pool, indptr, indices, last,
                                              SCALE, n_splits, block_n=32)
        assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("page_size", [1, 4, 5, 64])
def test_other_page_sizes(page_size):
    """The kernel takes PAGE_SIZE as a compile-time constant; nothing assumes 16."""
    q, k, v, lens = _inputs(3, 130, seed=page_size, lens=[130, 64, 9])
    paged = build_paged_cache(k, v, lens, page_size=page_size, seed=6)
    got = attention_decode_paged_emulated(q, *paged, SCALE, n_splits=2, block_n=32, page_size=page_size)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


# ----------------------------------------------------------------------------
# Kernel A's cases, through the page table
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("n_splits", [1, 4, 16])
def test_same_arithmetic_as_the_contiguous_emulation(n_splits):
    """
    With the same split width and tile size, kernels A and B see the same
    tokens in the same tiles and differ only in where they were loaded from.
    """
    q, k, v, lens = _inputs(3, 300, seed=7)
    a = attention_decode_emulated(q, k, v, lens, SCALE, n_splits, block_n=32)
    b = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens, seed=7),
                                        SCALE, n_splits, block_n=32, max_len=300)
    assert torch.equal(a, b)


def test_sequence_shorter_than_one_split():
    """Most splits are empty: they must contribute weight 0, not NaN."""
    q, k, v, lens = _inputs(2, 1024, seed=2, lens=[3, 70])
    got = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens), SCALE,
                                          n_splits=16, block_n=64, max_len=1024)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_max_len_defaults_to_the_longest_sequence():
    q, k, v, lens = _inputs(3, 300, seed=8, lens=[10, 170, 44])
    paged = build_paged_cache(k, v, lens)
    auto = attention_decode_paged_emulated(q, *paged, SCALE, n_splits=4, block_n=32)
    explicit = attention_decode_paged_emulated(q, *paged, SCALE, n_splits=4, block_n=32, max_len=170)
    assert torch.equal(auto, explicit)
    with pytest.raises(AssertionError):      # a bound that is too small would drop context
        attention_decode_paged_emulated(q, *paged, SCALE, n_splits=4, block_n=32, max_len=169)


def test_large_scores_stay_finite():
    """Scores far outside exp()'s fp32 range: online softmax must not overflow."""
    q, k, v, lens = _inputs(2, 300, seed=3, amp=4.0)
    got = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens), SCALE, 4, 64)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 2e-3


@pytest.mark.parametrize("n_heads,n_kv,d", [(32, 32, 64), (32, 8, 128), (64, 8, 64)])
def test_other_head_layouts(n_heads, n_kv, d):
    q, k, v, lens = _inputs(2, 100, seed=4, n_heads=n_heads, n_kv=n_kv, d=d)
    got = attention_decode_paged_emulated(q, *build_paged_cache(k, v, lens), 1.0 / d ** 0.5,
                                          n_splits=2, block_n=32)
    assert _diff(got, _ref(q, k, v, lens, 1.0 / d ** 0.5)) < 1e-3
