"""
Decode-attention benchmark for the Triton study: kernel A against the CUDA
kernel, PyTorch scaled_dot_product_attention and FlashInfer, plus the measured
memory-bandwidth ceiling the roofline analysis needs.

    python -m bench.bench_attn_triton --smoke          # 2 small cells, seconds
    python -m bench.bench_attn_triton                  # full sweep
    python -m bench.bench_attn_triton --resume PATH.csv

METHOD (docs/triton/FINDINGS.md has the reasoning)
- Every implementation is asynchronous here; nothing synchronizes inside a call.
- Per call: one CUDA event before and one after, so the time is GPU-stream time
  for exactly that call. 200 timed calls after 50 warmup calls; the warmup also
  absorbs compilation and autotuning. Median, p10 and p90 are reported.
- Host launch time (how long the Python call takes to return) is timed
  separately, to split fixed overhead into a CPU part and a GPU part.
- "warm": the same tensors every call. "cold": calls rotate over enough distinct
  input sets to exceed the GPU's L2 cache several times over. Cold is measured
  only for cells small enough that the cache could hide memory traffic.
- A row is appended to the CSV as soon as its cell finishes, so an interrupted
  job loses one cell, and --resume skips cells already present.
- Each implementation's output is diffed against the fp32 reference before it
  is timed; the diff is recorded, not asserted, so one bad arm cannot hide the rest.
- Failures are recorded in the JSON next to the CSV, never swallowed.
"""

import argparse
import csv
import json
import math
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "build"))
sys.path.insert(0, str(_ROOT / "kernels"))

DEV = "cuda:0"
PAGE = 16                              # FlashInfer page size (the serving layer's block size)
COLD_BELOW_BYTES = 100e6               # measure "cold" for cells smaller than this
COLD_TOTAL_BYTES = 200e6               # rotate over at least this much distinct data
FIELDS = ["impl", "n_heads", "n_kv", "head_dim", "B", "L", "ragged", "cache", "trial",
          "kv_bytes", "flops", "median_us", "p10_us", "p90_us", "host_launch_us",
          "max_abs_diff", "n_splits", "config"]


# ----------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------

def time_calls(fns, reps, warmup):
    """fns: list of zero-arg callables, used round-robin (one => warm cache)."""
    n = len(fns)
    for i in range(warmup):
        fns[i % n]()
    torch.cuda.synchronize()

    pairs = []
    for i in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fns[i % n]()
        e.record()
        pairs.append((s, e))
    torch.cuda.synchronize()
    us = sorted(s.elapsed_time(e) * 1000.0 for s, e in pairs)

    host = []
    for i in range(min(reps, 100)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fns[i % n]()
        host.append((time.perf_counter() - t0) * 1e6)
    torch.cuda.synchronize()
    host.sort()
    q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]
    return q(us, 0.5), q(us, 0.1), q(us, 0.9), q(host, 0.5)


def bandwidth_ceiling(gib=4.0, reps=20):
    """Large-tensor copy and read: the bandwidth a kernel could at best reach."""
    n = int(gib * 2**30)
    src = torch.randint(0, 255, (n,), dtype=torch.uint8, device=DEV)
    dst = torch.empty_like(src)
    wide = src.view(torch.int64)
    med_copy, *_ = time_calls([lambda: dst.copy_(src)], reps, 5)
    med_read, *_ = time_calls([lambda: wide.sum()], reps, 5)
    out = {"bytes": n,
           "copy_us": med_copy, "copy_GBps": 2 * n / (med_copy * 1e-6) / 1e9,   # read + write
           "read_us": med_read, "read_GBps": n / (med_read * 1e-6) / 1e9}
    del src, dst, wide
    torch.cuda.empty_cache()
    return out


# The first two H200 sweeps disagreed by 2.5 to 4 times at large sizes on the
# same node (see docs/triton/FINDINGS.md, 2026-12-26). A ceiling measured once
# at the start cannot show that. So each cell also records the GPU's state and
# times a fixed 1 GiB read: if that sentinel moves, the GPU changed, not the code.
_HEALTH_FIELDS = ["temperature.gpu", "power.draw", "enforced.power.limit", "clocks.sm", "clocks.mem",
                  "utilization.gpu", "clocks_event_reasons.active", "clocks_throttle_reasons.active"]
_sentinel = {}


def gpu_health(label):
    out = {"at": label, "time": datetime.now().isoformat(timespec="seconds")}
    for field in _HEALTH_FIELDS:
        try:
            v = subprocess.check_output(
                f"nvidia-smi --query-gpu={field} --format=csv,noheader,nounits -i 0",
                shell=True, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
            out[field] = v
        except Exception:
            pass                                    # field not known to this driver
    if "src" not in _sentinel:
        _sentinel["src"] = torch.randint(0, 255, (2**30,), dtype=torch.uint8, device=DEV).view(torch.int64)
    src = _sentinel["src"]
    med, p10, p90, _ = time_calls([lambda: src.sum()], 20, 5)
    out["sentinel_read_GBps"] = round(2**30 / (med * 1e-6) / 1e9, 1)
    out["sentinel_p10_p90_us"] = [round(p10, 1), round(p90, 1)]
    return out


# ----------------------------------------------------------------------------
# Inputs and implementations
# ----------------------------------------------------------------------------

def make_inputs(B, L, n_heads, n_kv, d, ragged, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = (torch.randn(B, n_heads, d, generator=g, device=DEV) * 0.1).half()
    k = (torch.randn(B, n_kv, L, d, generator=g, device=DEV) * 0.1).half()
    v = (torch.randn(B, n_kv, L, d, generator=g, device=DEV) * 0.1).half()
    if ragged:
        lens = torch.randint(max(1, L // 4), L + 1, (B,), generator=g, device=DEV, dtype=torch.int32)
    else:
        lens = torch.full((B,), L, dtype=torch.int32, device=DEV)
    return q, k, v, lens


class Skip(Exception):
    """This implementation does not apply to this cell."""


def paged_inputs(inp, shape, state):
    """
    The padded K/V of one input set as a page pool plus a CSR page table:
    (pool, indptr, indices, last), pool = (k_pool, v_pool).

    Built once per input set and kept in `state` until the cell ends, so every
    paged arm reads the SAME pool tensors. Sequence b owns pages
    [b * pages, b * pages + ceil(lens[b] / PAGE)) in order, which for full
    lengths is the identity page table.
    """
    q, k, v, lens = inp
    B, n_heads, n_kv, d, L, ragged = shape
    cache = state.setdefault("paged_inputs", {})
    hit = cache.get(id(k))
    if hit is not None and hit[0] is k:
        return hit[1]
    pages = L // PAGE
    # (B, n_kv, L, d) -> (B * pages, PAGE, n_kv, d): NHD inside a page.
    to_pool = lambda t: t.permute(0, 2, 1, 3).reshape(B * pages, PAGE, n_kv, d).contiguous()
    pool = (to_pool(k), to_pool(v))
    if not ragged:
        indptr = torch.arange(0, B + 1, dtype=torch.int32, device=DEV) * pages
        indices = torch.arange(B * pages, dtype=torch.int32, device=DEV)
        last = torch.full((B,), PAGE, dtype=torch.int32, device=DEV)
    else:
        used = (lens + (PAGE - 1)) // PAGE                       # pages each sequence needs
        indptr = torch.zeros(B + 1, dtype=torch.int32, device=DEV)
        indptr[1:] = torch.cumsum(used, 0)
        col = torch.arange(pages, dtype=torch.int32, device=DEV)[None, :]
        row = torch.arange(B, dtype=torch.int32, device=DEV)[:, None] * pages
        indices = (row + col)[col < used[:, None]].contiguous()
        last = (lens - (used - 1) * PAGE).to(torch.int32)
    cache[id(k)] = (k, (pool, indptr, indices, last))
    return cache[id(k)][1]


def build_impl(name, inp, shape, state):
    """Return (fn, extra) where fn() -> output of shape (B, n_heads, d)."""
    q, k, v, lens = inp
    B, n_heads, n_kv, d, L, ragged = shape
    scale = 1.0 / math.sqrt(d)
    groups = n_heads // n_kv
    full = not ragged

    if name.startswith("triton_a"):
        from attn_triton import TritonDecodeAttention
        mode = {"triton_a": 0, "triton_a_dot16": 1, "triton_a_dot32": 2}[name]
        key = (name, n_heads, n_kv, d, B)
        if key not in state:
            state[key] = TritonDecodeAttention(n_heads, n_kv, d, B, DEV, dot_mode=mode)
        attn = state[key]
        out = torch.empty_like(q)
        return (lambda: attn(q, k, v, lens, scale, out=out)), {
            "n_splits": attn.choose_splits(B, L), "config_of": attn}

    if name in ("cuda_v3", "cuda_v3_fair"):
        if B != 1 or not full or d not in (64, 128):
            raise Skip("CUDA kernel: batch 1, full length, head_dim 64 or 128 only")
        from attn_reference import FairV3, attention_decode
        q0, k0, v0 = q[0].contiguous(), k[0].contiguous(), v[0].contiguous()
        if name == "cuda_v3":      # as published: syncs and allocates inside the call
            return (lambda: attention_decode(q0, k0, v0, scale, version="v3")[None]), {}
        if ("fair", n_heads, d) not in state:
            state[("fair", n_heads, d)] = FairV3(n_heads, d, DEV)
        fair = state[("fair", n_heads, d)]
        out = torch.empty_like(q0)
        return (lambda: fair(q0, k0, v0, scale, out=out)[None]), {}

    if name == "sdpa_expanded":    # K, V repeated to one copy per query head (4x the bytes)
        if k.numel() * 2 * 2 * groups > 12e9:
            raise Skip("expanded K/V would exceed 12 GB")
        qe = q[:, :, None, :]
        ke, ve = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        mask = None if full else (torch.arange(L, device=DEV)[None, :] < lens[:, None])[:, None, None, :]
        return (lambda: F.scaled_dot_product_attention(qe, ke, ve, attn_mask=mask)[:, :, 0]), {}

    if name == "sdpa_grouped":     # the 4 query heads of a group act as 4 query rows
        qg = q.view(B, n_kv, groups, d)
        mask = None if full else (torch.arange(L, device=DEV)[None, :] < lens[:, None])[:, None, None, :]
        return (lambda: F.scaled_dot_product_attention(qg, k, v, attn_mask=mask).reshape(B, n_heads, d)), {}

    if name == "flashinfer_single":
        if B != 1 or not full:
            raise Skip("single decode: batch 1, full length only")
        import flashinfer
        q0, k0, v0 = q[0].contiguous(), k[0].contiguous(), v[0].contiguous()
        return (lambda: flashinfer.single_decode_with_kv_cache(q0, k0, v0, kv_layout="HND")[None]), {}

    if name == "flashinfer_paged":
        if L % PAGE or not full:
            raise Skip("paged: L must be a multiple of the page size, full length")
        import flashinfer
        pool, indptr, indices, last = paged_inputs(inp, shape, state)
        ws = state.setdefault("fi_workspace", torch.empty(128 * 2**20, dtype=torch.uint8, device=DEV))
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
        w.plan(indptr, indices, last, n_heads, n_kv, d, PAGE,
               q_data_type=torch.float16, kv_data_type=torch.float16)
        return (lambda: w.run(q, pool)), {}

    if name.startswith("triton_b"):    # kernel B: same pool and page table as flashinfer_paged
        if L % PAGE:
            raise Skip("paged: L must be a multiple of the page size")
        from attn_triton_paged import TritonPagedDecodeAttention
        mode = {"triton_b": 0, "triton_b_dot16": 1, "triton_b_dot32": 2}[name]
        pool, indptr, indices, last = paged_inputs(inp, shape, state)
        key = (name, n_heads, n_kv, d, B)
        if key not in state:
            state[key] = TritonPagedDecodeAttention(n_heads, n_kv, d, B, DEV, dot_mode=mode, page_size=PAGE)
        attn = state[key]
        out = torch.empty_like(q)
        # max_len=L: the split width kernel A gets from its padded length, and no sync in the call.
        return (lambda: attn(q, pool[0], pool[1], indptr, indices, last, scale, out=out, max_len=L)), {
            "n_splits": attn.choose_splits(B, L), "config_of": attn}

    raise ValueError(name)


IMPLS = ["triton_a", "triton_a_dot16", "triton_a_dot32", "cuda_v3", "cuda_v3_fair",
         "sdpa_grouped", "sdpa_expanded", "flashinfer_single", "flashinfer_paged",
         "triton_b", "triton_b_dot16", "triton_b_dot32"]


# ----------------------------------------------------------------------------
# Sweep
# ----------------------------------------------------------------------------

def metadata():
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    import importlib.metadata as md
    pkgs = {}
    for p in ("torch", "triton", "flashinfer-python"):
        try:
            pkgs[p] = md.version(p)
        except Exception:
            pkgs[p] = None
    return {"host": socket.gethostname(), "time": datetime.now().isoformat(timespec="seconds"),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
            "driver": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
            "clocks": sh("nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader | head -1"),
            "commit": sh(f"git -C {_ROOT} rev-parse HEAD"), "dirty": bool(sh(f"git -C {_ROOT} status --porcelain -uno")),
            "torch_cuda": torch.version.cuda, "packages": pkgs,
            "job": sh("echo $SLURM_JOB_ID"), "argv": sys.argv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, nargs="+", default=[128, 512, 2048, 8192, 32768, 131072])
    ap.add_argument("--B", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    ap.add_argument("--layouts", nargs="+", default=["32,8,64"],
                    help="n_heads,n_kv,head_dim; e.g. 32,32,64 32,8,128 64,8,64")
    ap.add_argument("--impls", nargs="+", default=IMPLS)
    ap.add_argument("--ragged-cells", nargs="*", default=["16,2048", "64,2048", "64,8192"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-kv-bytes", type=float, default=4.4e9)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-ceiling", action="store_true")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(_ROOT / "bench" / "results" / "triton_attn"))
    a = ap.parse_args()
    if a.smoke:
        a.L, a.B, a.reps, a.warmup, a.trials, a.ragged_cells = [512, 2048], [1, 16], 20, 10, 1, []

    meta = metadata()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(meta["gpu"].split()[-1:]).lower()
    stem = f"{datetime.now():%Y%m%d_%H%M%S}_{meta['host'].split('.')[0]}_{tag}" + ("_smoke" if a.smoke else "")
    csv_path = Path(a.resume) if a.resume else out_dir / f"{stem}.csv"
    json_path = csv_path.with_suffix(".json")

    done = set()
    if a.resume and csv_path.exists():
        with open(csv_path) as f:
            done = {tuple(r[c] for c in FIELDS[:9]) for r in csv.DictReader(f)}
    errors, skips, health = [], [], []
    meta["ceiling"] = None if a.no_ceiling else bandwidth_ceiling(1.0 if a.smoke else 4.0)
    print("ceiling:", meta["ceiling"])

    def save_meta():
        json_path.write_text(json.dumps({**meta, "health": health, "errors": errors, "skips": skips}, indent=1))
    save_meta()

    f = open(csv_path, "a", newline="")
    wr = csv.DictWriter(f, fieldnames=FIELDS)
    if not done:
        wr.writeheader()

    from attn_reference import attention_decode_batched_reference
    ragged = {tuple(map(int, c.split(","))) for c in a.ragged_cells}
    state = {}
    for layout in a.layouts:
        n_heads, n_kv, d = map(int, layout.split(","))
        for L in a.L:
            for B in a.B:
                kv_bytes = 2 * B * n_kv * L * d * 2
                if kv_bytes > a.max_kv_bytes:
                    continue
                for rag in ([False, True] if (B, L) in ragged else [False]):
                    n_sets = 1
                    if kv_bytes < COLD_BELOW_BYTES:
                        n_sets = min(64, math.ceil(COLD_TOTAL_BYTES / kv_bytes))
                    sets = [make_inputs(B, L, n_heads, n_kv, d, rag, seed) for seed in range(n_sets)]
                    eff_bytes = 2 * int(sets[0][3].sum()) * n_kv * d * 2
                    flops = 4 * int(sets[0][3].sum()) * n_heads * d
                    ref = attention_decode_batched_reference(*sets[0], 1.0 / math.sqrt(d)) if B * L <= 2**21 else None
                    shape = (B, n_heads, n_kv, d, L, rag)
                    health.append(gpu_health(f"before B={B} L={L} ragged={int(rag)}"))
                    print("health:", health[-1])
                    for trial in range(a.trials):
                        for name in a.impls:        # interleaved: drift hits every arm alike
                            for cache in (["warm", "cold"] if n_sets > 1 else ["warm"]):
                                keyrow = tuple(map(str, (name, n_heads, n_kv, d, B, L, int(rag), cache, trial)))
                                if keyrow in done:
                                    continue
                                where = f"{name} {layout} B={B} L={L} ragged={int(rag)} {cache} t{trial}"
                                try:
                                    use = sets if cache == "cold" else sets[:1]
                                    built = [build_impl(name, s, shape, state) for s in use]
                                    fns, extra = [b[0] for b in built], built[0][1]
                                    got = fns[0]()
                                    torch.cuda.synchronize()
                                    diff = float((got.float() - ref.float()).abs().max()) if ref is not None else float("nan")
                                    med, p10, p90, host = time_calls(fns, a.reps, a.warmup)
                                    cfg = extra["config_of"].best_config() if "config_of" in extra else ""
                                    wr.writerow(dict(zip(FIELDS, [
                                        name, n_heads, n_kv, d, B, L, int(rag), cache, trial, eff_bytes, flops,
                                        round(med, 3), round(p10, 3), round(p90, 3), round(host, 3),
                                        f"{diff:.3e}", extra.get("n_splits", ""), str(cfg)])))
                                    f.flush()
                                    print(f"{where:70s} {med:10.1f} us  host {host:7.1f}  diff {diff:.1e}")
                                except Skip as e:
                                    if trial == 0:
                                        skips.append({"cell": where, "why": str(e)})
                                except Exception as e:
                                    errors.append({"cell": where, "error": repr(e), "trace": traceback.format_exc()[-1500:]})
                                    print(f"{where:70s} ERROR {e!r}")
                                    torch.cuda.empty_cache()
                                save_meta()
                    del sets, ref
                    state.pop("paged_inputs", None)     # the cell's page pools go with its inputs
                    torch.cuda.empty_cache()
    f.close()
    health.append(gpu_health("end"))
    if not a.no_ceiling:
        meta["ceiling_end"] = bandwidth_ceiling(1.0 if a.smoke else 4.0)
        print("ceiling at end:", meta["ceiling_end"])
    save_meta()
    # Verdict. A short read does NOT expose thermal throttling (it showed 4,400 GB/s
    # on a GPU that was running the sweep 2.5x slow), so the verdict rests on the
    # driver's throttle flags and on the ceiling measured after the sustained load.
    THERMAL = 0x8 | 0x20 | 0x40 | 0x80      # hw slowdown, sw thermal, hw thermal, hw power brake
    flags = 0
    for h in health:
        for key in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
            try:
                flags |= int(h.get(key, "0x0"), 16)
            except ValueError:
                pass
    temps = [float(h["temperature.gpu"]) for h in health if h.get("temperature.gpu", "").replace(".", "").isdigit()]
    drop = (meta["ceiling_end"]["read_GBps"] / meta["ceiling"]["read_GBps"]
            if meta.get("ceiling") and meta.get("ceiling_end") else 1.0)
    bad = bool(flags & THERMAL) or drop < 0.9
    meta["verdict"] = {"throttle_flags_seen": hex(flags), "max_temp_c": max(temps) if temps else None,
                       "ceiling_end_over_start": round(drop, 3), "throttled": bad}
    save_meta()
    print("run verdict:", meta["verdict"],
          "=> THROTTLED: do not use the large cells of this run" if bad else "=> clean")
    print(f"\nWrote {csv_path}\n      {json_path}   ({len(errors)} errors, {len(skips)} skips)")


if __name__ == "__main__":
    main()
