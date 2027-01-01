"""
Split-count sweep for kernel A: does cutting the context into slices help, and
up to what batch size?

    python -m bench.bench_splits --smoke
    python -m bench.bench_splits

The main sweep (bench_attn_triton.py) lets the wrapper pick the split count with
choose_splits(), so it cannot say whether that rule is right. This script fixes
the size and forces every split count in turn.

The prediction under test (P6 in docs/triton/FINDINGS.md): splitting helps only
while the launch has fewer programs than the GPU has streaming multiprocessors
(SMs), that is while B x n_kv is below the SM count. With n_kv = 8 that is about
B = 13 on an A100 (108 SMs) and B = 16 or 17 on the others (132 or 142).

METHOD: the same as the main sweep. One CUDA event before and after each call,
200 timed calls after 50 warmup calls (the warmup absorbs compilation and
autotuning), three trials, median reported. Each split count gets its own
autotuner, as in the wrapper. The output of every split count is diffed against
the single-split output before timing. Rows are appended as cells finish.
"""

import argparse
import csv
import json
import math
import sys
import traceback
from datetime import datetime
from pathlib import Path

import torch

from bench.bench_attn_triton import DEV, bandwidth_ceiling, gpu_health, make_inputs, metadata, time_calls

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "kernels"))

MODES = {"dot16": 1, "manual": 0}
FIELDS = ["mode", "B", "L", "n_splits", "programs", "n_sm", "rule_splits", "trial",
          "median_us", "p10_us", "p90_us", "host_launch_us", "GBps", "max_abs_diff_vs_1", "config"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--L", type=int, nargs="+", default=[2048, 8192, 32768])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(_ROOT / "bench" / "results" / "triton_attn" / "splits"))
    a = ap.parse_args()
    if a.smoke:
        a.B, a.L, a.splits, a.reps, a.warmup, a.trials = [1, 16], [2048], [1, 4], 20, 10, 1

    from attn_triton import TritonDecodeAttention

    n_heads, n_kv, d = 32, 8, 64
    scale = 1.0 / math.sqrt(d)
    meta = metadata()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = meta["gpu"].split()[-1].lower()
    stem = f"{datetime.now():%Y%m%d_%H%M%S}_{meta['host'].split('.')[0]}_{tag}" + ("_smoke" if a.smoke else "")
    csv_path, json_path = out_dir / f"{stem}.csv", out_dir / f"{stem}.json"
    meta["ceiling"] = bandwidth_ceiling(1.0 if a.smoke else 4.0)
    print("ceiling:", meta["ceiling"])
    errors, health = [], [gpu_health("start")]

    def save_meta():
        with open(json_path, "w") as f:
            json.dump({"meta": meta, "errors": errors, "health": health}, f, indent=1)

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for mode in a.modes:
            for B in a.B:
                attn = TritonDecodeAttention(n_heads, n_kv, d, B, DEV, dot_mode=MODES[mode])
                meta["n_sm"] = attn.n_sm
                for L in a.L:
                    q, k, v, lens = make_inputs(B, L, n_heads, n_kv, d, False, seed=B * 1000003 + L)
                    kv_bytes = 2 * k.numel() * 2
                    ref = attn(q, k, v, lens, scale, n_splits=1).float()
                    for S in a.splits:
                        if S > -(-L // 16):
                            continue
                        try:
                            out = torch.empty_like(q)
                            fn = lambda: attn(q, k, v, lens, scale, n_splits=S, out=out)
                            diff = (fn().float() - ref).abs().max().item()
                            for trial in range(a.trials):
                                med, p10, p90, host = time_calls([fn], a.reps, a.warmup)
                                tuner = attn._tuners.get((B, L, S))
                                cfg = getattr(tuner, "best_config", None)
                                w.writerow({
                                    "mode": mode, "B": B, "L": L, "n_splits": S, "programs": B * n_kv * S,
                                    "n_sm": attn.n_sm, "rule_splits": attn.choose_splits(B, L), "trial": trial,
                                    "median_us": f"{med:.1f}", "p10_us": f"{p10:.1f}", "p90_us": f"{p90:.1f}",
                                    "host_launch_us": f"{host:.1f}",
                                    "GBps": f"{kv_bytes / (med * 1e-6) / 1e9:.0f}",
                                    "max_abs_diff_vs_1": f"{diff:.3e}", "config": str(cfg)})
                                f.flush()
                            print(f"{mode:7s} B={B:<3d} L={L:<6d} S={S:<2d} programs={B * n_kv * S:<5d} "
                                  f"{med:9.1f} us  diff {diff:.1e}  rule {attn.choose_splits(B, L)}", flush=True)
                        except Exception as e:
                            errors.append({"mode": mode, "B": B, "L": L, "S": S, "error": repr(e),
                                           "trace": traceback.format_exc()})
                            print(f"ERROR {mode} B={B} L={L} S={S}: {e!r}", flush=True)
                    health.append(gpu_health(f"{mode} B={B} L={L}"))
                    save_meta()
                    del q, k, v, lens, ref
                    torch.cuda.empty_cache()
    save_meta()
    print(f"\nWrote {csv_path}   ({len(errors)} errors)")


if __name__ == "__main__":
    main()
