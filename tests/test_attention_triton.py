"""
Triton decode-attention kernel tests (kernel A: batched, contiguous, padded).

Runs on a Linux GPU node only: needs CUDA and Triton. Skips cleanly elsewhere.
The same edge cases are pinned on CPU by tests/test_attention_tile_emulation.py.

Gate: max-abs-diff < 1e-3 against the fp32 torch reference, the same bar the
CUDA kernels are held to. Parity with the CUDA kernels themselves is checked
when engine_kernels is built.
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
    import engine_kernels  # noqa: F401
    _HAVE_CUDA_KERNELS = True
except ImportError:
    _HAVE_CUDA_KERNELS = False

N_HEADS, N_KV, D = 32, 8, 64
SCALE = 1.0 / D ** 0.5
DEV = "cuda:0"
PIN = {"BLOCK_N": 32, "num_warps": 4, "num_stages": 2}   # small tile: boundaries are cheap to hit


def _inputs(B, L, seed, lens=None, n_heads=N_HEADS, n_kv=N_KV, d=D, amp=0.1):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(B, n_heads, d, generator=g) * amp).half().to(DEV)
    k = (torch.randn(B, n_kv, L, d, generator=g) * amp).half().to(DEV)
    v = (torch.randn(B, n_kv, L, d, generator=g) * 0.1).half().to(DEV)
    if lens is None:
        lens = torch.randint(1, L + 1, (B,), generator=g)
    return q, k, v, torch.as_tensor(lens, dtype=torch.int32).to(DEV)


def _attn(max_batch=8, n_heads=N_HEADS, n_kv=N_KV, d=D, **kw):
    from attn_triton import TritonDecodeAttention
    kw.setdefault("config", PIN)
    return TritonDecodeAttention(n_heads, n_kv, d, max_batch, device=DEV, **kw)


def _ref(q, k, v, lens, scale=SCALE):
    from attn_reference import attention_decode_batched_reference
    return attention_decode_batched_reference(q, k, v, lens, scale)


def _diff(a, b):
    return (a.float() - b.float()).abs().max().item()


@pytest.mark.parametrize("L", [1, 7, 64, 333, 2048])
@pytest.mark.parametrize("n_splits", [1, 2, 4, 16])
def test_matches_reference(L, n_splits):
    q, k, v, lens = _inputs(3, L, seed=L)
    got = _attn()(q, k, v, lens, SCALE, n_splits=n_splits)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_hard_gate_100_random_inputs():
    attn, worst = _attn(), 0.0
    for seed in range(100):
        L = 1 + (seed * 37) % 512
        q, k, v, lens = _inputs(1 + seed % 4, L, seed=1000 + seed)
        d = _diff(attn(q, k, v, lens, SCALE), _ref(q, k, v, lens))
        worst = max(worst, d)
        assert d < 1e-3, f"seed={seed} L={L}: diff {d:.2e}"
    print(f"\n  worst diff across 100 inputs: {worst:.2e}")


@pytest.mark.skipif(not _HAVE_CUDA_KERNELS, reason="engine_kernels not built")
@pytest.mark.parametrize("version", ["v1", "v3"])
@pytest.mark.parametrize("L", [1, 7, 64, 333, 2048])
def test_parity_with_cuda_kernel(version, L):
    """Batch 1, full length: the exact case the CUDA kernels handle."""
    from attn_reference import attention_decode
    q, k, v, lens = _inputs(1, L, seed=L, lens=[L])
    cuda = attention_decode(q[0], k[0], v[0], SCALE, version=version)
    got = _attn()(q, k, v, lens, SCALE)[0]
    assert _diff(got, cuda) < 1e-3


@pytest.mark.skipif(not _HAVE_CUDA_KERNELS, reason="engine_kernels not built")
@pytest.mark.parametrize("L", [1, 64, 333, 2048, 5000])
def test_fair_v3_matches_original_v3(L):
    """The scratch-owning, non-synchronizing v3 must equal the published v3."""
    from attn_reference import FairV3, attention_decode
    q, k, v, _ = _inputs(1, L, seed=L)
    want = attention_decode(q[0], k[0], v[0], SCALE, version="v3")
    got = FairV3(N_HEADS, D, DEV)(q[0], k[0], v[0], SCALE)
    torch.cuda.synchronize()
    assert torch.equal(got, want)


def test_gqa_mapping():
    """V is a distinct constant per KV head, so the output names the head read."""
    B, L = 2, 4
    q = torch.zeros(B, N_HEADS, D, dtype=torch.float16, device=DEV)
    k = torch.zeros(B, N_KV, L, D, dtype=torch.float16, device=DEV)
    v = torch.empty(B, N_KV, L, D, dtype=torch.float16, device=DEV)
    for kvh in range(N_KV):
        v[:, kvh] = float(kvh + 1)
    lens = torch.full((B,), L, dtype=torch.int32, device=DEV)
    out = _attn()(q, k, v, lens, SCALE).float()
    for h in range(N_HEADS):
        assert torch.allclose(out[:, h], torch.full_like(out[:, h], h // (N_HEADS // N_KV) + 1.0), atol=1e-2)


@pytest.mark.parametrize("length", [1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256])
def test_tile_and_split_boundaries(length):
    q, k, v, lens = _inputs(1, 256, seed=length, lens=[length])
    got = _attn()(q, k, v, lens, SCALE, n_splits=4)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


@pytest.mark.parametrize("n_splits", [1, 4])
def test_padding_is_never_read(n_splits):
    q, k, v, lens = _inputs(4, 200, seed=1, lens=[1, 50, 130, 200])
    ref = _ref(q, k, v, lens)
    for b, n in enumerate(lens.tolist()):
        k[b, :, n:] = float("nan")
        v[b, :, n:] = float("nan")
    got = _attn()(q, k, v, lens, SCALE, n_splits=n_splits)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, ref) < 1e-3


def test_sequence_shorter_than_one_split():
    q, k, v, lens = _inputs(2, 1024, seed=2, lens=[3, 70])
    got = _attn()(q, k, v, lens, SCALE, n_splits=16)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_large_scores_stay_finite():
    q, k, v, lens = _inputs(2, 300, seed=3, amp=4.0)
    got = _attn()(q, k, v, lens, SCALE, n_splits=4)
    assert torch.isfinite(got.float()).all()
    assert _diff(got, _ref(q, k, v, lens)) < 2e-3


def test_batch_rows_are_independent():
    q, k, v, lens = _inputs(5, 300, seed=4)
    attn = _attn()
    full = attn(q, k, v, lens, SCALE, n_splits=2).clone()
    for b in range(5):
        one = attn(q[b:b + 1], k[b:b + 1], v[b:b + 1], lens[b:b + 1], SCALE, n_splits=2)
        assert _diff(one[0], full[b]) < 1e-5


def test_split_count_does_not_change_the_answer():
    q, k, v, lens = _inputs(2, 2048, seed=5)
    attn = _attn()
    base = attn(q, k, v, lens, SCALE, n_splits=1).clone()
    for s in (2, 4, 8, 16):
        assert _diff(attn(q, k, v, lens, SCALE, n_splits=s), base) < 5e-4


@pytest.mark.parametrize("dot_mode", [0, 1, 2])
def test_dot_modes(dot_mode):
    """Manual fp32, tl.dot fp16 (4-row tile on tensor cores), tl.dot fp32."""
    q, k, v, lens = _inputs(3, 700, seed=6)
    got = _attn(dot_mode=dot_mode)(q, k, v, lens, SCALE, n_splits=2)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3


def test_every_autotune_config_is_correct():
    """Autotuning picks by speed only, so each candidate must be right."""
    from attn_triton import AUTOTUNE_CONFIGS
    q, k, v, lens = _inputs(2, 600, seed=7)
    ref = _ref(q, k, v, lens)
    for cfg in AUTOTUNE_CONFIGS:
        pin = {**cfg.kwargs, "num_warps": cfg.num_warps, "num_stages": cfg.num_stages}
        for s in (1, 4):
            d = _diff(_attn(config=pin)(q, k, v, lens, SCALE, n_splits=s), ref)
            assert d < 1e-3, f"{pin} n_splits={s}: diff {d:.2e}"


def test_autotuned_path_and_default_splits():
    q, k, v, lens = _inputs(2, 1500, seed=8)
    attn = _attn(config=None)
    assert _diff(attn(q, k, v, lens, SCALE), _ref(q, k, v, lens)) < 1e-3
    print(f"\n  autotune picked: {attn.best_config()}")


def test_short_context_is_not_split_in_fp16_mode():
    # Measured: the combine launch costs more than splitting saves below 16,384 tokens
    # in DOT_FP16 mode. The manual mode gains from splitting at every length measured.
    from attn_triton import DOT_FP16, DOT_MANUAL, MIN_SPLIT_CONTEXT_FP16
    fp16, manual = _attn(dot_mode=DOT_FP16), _attn(dot_mode=DOT_MANUAL)
    assert fp16.choose_splits(1, MIN_SPLIT_CONTEXT_FP16 - 1) == 1
    assert fp16.choose_splits(1, MIN_SPLIT_CONTEXT_FP16) > 1
    assert manual.choose_splits(1, 2048) > 1
    assert fp16.choose_splits(8, 1 << 17) >= 1 and fp16.choose_splits(64, 1 << 17) == 1


@pytest.mark.parametrize("n_heads,n_kv,d", [(32, 32, 64), (32, 8, 128), (64, 8, 64)])
def test_other_head_layouts(n_heads, n_kv, d):
    q, k, v, lens = _inputs(2, 300, seed=9, n_heads=n_heads, n_kv=n_kv, d=d)
    got = _attn(n_heads=n_heads, n_kv=n_kv, d=d)(q, k, v, lens, 1.0 / d ** 0.5, n_splits=2)
    assert _diff(got, _ref(q, k, v, lens, 1.0 / d ** 0.5)) < 1e-3


def test_nhd_layout_reads_the_engine_cache_order_without_a_copy():
    """(B, L, n_kv, D) is the engine cache's order; only the strides change."""
    q, k, v, lens = _inputs(2, 300, seed=10)
    k_nhd, v_nhd = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    got = _attn(kv_layout="NHD")(q, k_nhd, v_nhd, lens, SCALE, n_splits=2)
    assert _diff(got, _ref(q, k, v, lens)) < 1e-3
