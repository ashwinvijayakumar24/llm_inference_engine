"""
Run ONE decode-attention implementation at ONE size a few times, so that a
profiler (Nsight Compute, `ncu`) attached to the process sees a short, known
sequence of kernel launches. Not a benchmark: under a profiler every launch is
replayed many times and the wall time means nothing.

    python -m bench.profile_attn_triton --impl triton_a_dot16 --B 16 --L 8192

Triton arms run with a PINNED configuration (no autotuning), otherwise the
profiler would also see the autotuner's timing launches.
See scripts/cluster/ncu_attn.sbatch for how it is driven.
"""

import argparse
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from bench import bench_attn_triton as H   # noqa: E402  (reuses the benchmark's inputs and baselines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--L", type=int, default=8192)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--block-n", type=int, default=64)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--stages", type=int, default=2)
    a = ap.parse_args()

    n_heads, n_kv, d = 32, 8, 64
    inp = H.make_inputs(a.B, a.L, n_heads, n_kv, d, False, 0)
    q, k, v, lens = inp
    scale = 1.0 / d ** 0.5

    if a.impl.startswith("triton_a"):
        from attn_triton import TritonDecodeAttention
        mode = {"triton_a": 0, "triton_a_dot16": 1, "triton_a_dot32": 2}[a.impl]
        cfg = {"BLOCK_N": a.block_n, "num_warps": a.warps, "num_stages": a.stages}
        attn = TritonDecodeAttention(n_heads, n_kv, d, a.B, H.DEV, dot_mode=mode, config=cfg)
        out = torch.empty_like(q)
        fn = lambda: attn(q, k, v, lens, scale, out=out)
        print(f"{a.impl} config {cfg} n_splits {attn.choose_splits(a.B, a.L)}")
    else:
        fn, _ = H.build_impl(a.impl, inp, (a.B, n_heads, n_kv, d, a.L, False), {})

    for _ in range(a.calls):
        fn()
    torch.cuda.synchronize()
    print(f"{a.impl} B={a.B} L={a.L}: {a.calls} calls done, kv_bytes={2 * k.numel() * 2}")


if __name__ == "__main__":
    main()
