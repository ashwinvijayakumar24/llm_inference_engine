"""
CPU tests for the tile/split algorithm the Triton kernel implements.

These run anywhere (no CUDA, no Triton). They pin the algorithm's edge cases
before the real kernel is run on a GPU; tests/test_attention_triton.py then
holds the kernel itself to the same cases.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kernels"))

from attn_reference import attention_decode_batched_reference  # noqa: E402
from attn_tile_emulation import attention_decode_emulated  # noqa: E402

N_HEADS, N_KV, D = 32, 8, 64
SCALE = 1.0 / D ** 0.5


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


@pytest.mark.parametrize("L", [1, 7, 64, 333])
@pytest.mark.parametrize("n_splits", [1, 2, 4, 16])
@pytest.mark.parametrize("block_n", [32, 64])
def test_matches_reference(L, n_splits, block_n):
    q, k, v, lens = _inputs(3, L, seed=L)
    ref = attention_decode_batched_reference(q, k, v, lens, SCALE)
    got = attention_decode_emulated(q, k, v, lens, SCALE, n_splits, block_n)
    assert _diff(got, ref) < 1e-3


@pytest.mark.parametrize("length", [1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256])
def test_tile_and_split_boundaries(length):
    """Lengths one below, at and one above tile (32) and split (64) edges."""
    q, k, v, lens = _inputs(1, 256, seed=length, lens=[length])
    ref = attention_decode_batched_reference(q, k, v, lens, SCALE)
    got = attention_decode_emulated(q, k, v, lens, SCALE, n_splits=4, block_n=32)
    assert _diff(got, ref) < 1e-3


def test_padding_is_never_read():
    """NaN in the padded region must not reach the output."""
    q, k, v, lens = _inputs(4, 200, seed=1, lens=[1, 50, 130, 200])
    ref = attention_decode_batched_reference(q, k, v, lens, SCALE)
    for b, n in enumerate(lens.tolist()):
        k[b, :, n:] = float("nan")
        v[b, :, n:] = float("nan")
    got = attention_decode_emulated(q, k, v, lens, SCALE, n_splits=4, block_n=32)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, ref) < 1e-3


def test_sequence_shorter_than_one_split():
    """Most splits are empty: they must contribute weight 0, not NaN."""
    q, k, v, lens = _inputs(2, 1024, seed=2, lens=[3, 70])
    ref = attention_decode_batched_reference(q, k, v, lens, SCALE)
    got = attention_decode_emulated(q, k, v, lens, SCALE, n_splits=16, block_n=64)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, ref) < 1e-3


def test_large_scores_stay_finite():
    """Scores far outside exp()'s fp32 range: online softmax must not overflow."""
    q, k, v, lens = _inputs(2, 300, seed=3, amp=4.0)
    ref = attention_decode_batched_reference(q, k, v, lens, SCALE)
    got = attention_decode_emulated(q, k, v, lens, SCALE, n_splits=4, block_n=64)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, ref) < 2e-3


@pytest.mark.parametrize("n_heads,n_kv,d", [(32, 32, 64), (32, 8, 128), (64, 8, 64)])
def test_other_head_layouts(n_heads, n_kv, d):
    q, k, v, lens = _inputs(2, 100, seed=4, n_heads=n_heads, n_kv=n_kv, d=d)
    ref = attention_decode_batched_reference(q, k, v, lens, 1.0 / d ** 0.5)
    got = attention_decode_emulated(q, k, v, lens, 1.0 / d ** 0.5, n_splits=2, block_n=32)
    assert _diff(got, ref) < 1e-3
