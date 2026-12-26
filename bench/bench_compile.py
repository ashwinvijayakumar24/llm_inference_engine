"""
What does torch.compile do to a batch-1 decode step? Per-step latency of the
engine's eager step against the static-shape step of engine/compile_utils.py,
uncompiled, compiled, and compiled with CUDA graphs (mode="reduce-overhead").

    python -m bench.bench_compile --smoke --random-weights     # one small cell
    python -m bench.bench_compile --random-weights             # full sweep, no weight files needed
    python -m bench.bench_compile                              # real weights from ./weights
    python -m bench.bench_compile --resume bench/results/compile/<file>.json
    python -m bench.bench_compile --dump-code --L 128          # also save the generated Inductor code
    python -m bench.bench_compile --tiny --device cpu --smoke  # script check on a machine with no GPU

ARMS (engine/compile_utils.py explains each)
    eager            LlamaModelGPU.decode_step_device, the published path
    static           the static-shape step, not compiled (control: rewrite without compiler)
    default          torch.compile(static step)
    reduce-overhead  torch.compile(static step, mode="reduce-overhead")
    eager_recheck    eager again after the other arms, to show drift over the cell

METHOD
- A cell is one context length L. L random tokens are prefilled with the eager
  engine, so every arm starts from the same K/V rows.
- Every timed step feeds the same token at position L: the position is rewound
  before each call, so the context length is exactly L for all reps.
- Per call: one CUDA event before and one after (GPU-stream time for exactly
  that call), 200 timed calls after 50 warmup calls, `--trials` times. Median,
  p10, p90. Separately, host clock: how long the Python call takes to return
  (host_launch_ms) and until the GPU has finished (wall_sync_ms).
- The step is timed at the device boundary: logits stay on the GPU. The
  published 12.6 ms includes a copy of the logits to the host on top of this.
- Compile time is the first call, timed alone; calls 2 and 3 are also recorded
  because reduce-overhead records its CUDA graph on a later call. Warm-up and
  steady state never include them.
- Recompiles: graphs compiled after the first calls (torch._dynamo's counters),
  across timing AND a run of `--growth` steps with the position advancing (the
  case that makes a naive compiled step recompile every token).
- Graph breaks: torch._dynamo.explain on the static step, once per cell.
- CUDA kernel launches per step: torch.profiler, counting events on the GPU.
  Under CUDA graphs the step is one graph launch; whether the profiler still
  lists the kernels inside it is not known in advance, so both counts are kept.
  Profiling runs last in an arm, after its row is on disk (--profile-steps 0
  skips it).
- Correctness: max |logits - eager logits| at position L and over the growth
  run. Recorded and compared with --tol, never asserted.
- The static step attends over max_seq rows whatever L is. max_seq defaults to
  L + growth + 1 rounded up to 64, so each cell pays for about L rows; pass
  --max-seq to study a fixed capacity.
- One JSON file, rewritten after every arm. An arm that raises leaves a row
  with the error and traceback; --resume reruns only missing and failed arms.
"""

import argparse
import gc
import json
import logging
import os
import random
import re
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from engine.compile_utils import (  # noqa: E402
    COMPILE_MODES, LLAMA_3_2_1B_CONFIG, compile_decoder, compile_kwargs, random_weights,
)

TINY_CONFIG = dict(LLAMA_3_2_1B_CONFIG, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                   num_attention_heads=8, num_key_value_heads=2, head_dim=8, vocab_size=97,
                   max_position_embeddings=4096)


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(f * len(xs)))]


def sync(cuda):
    if cuda:
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------

def time_steps(step, reset, reps, warmup, cuda):
    """step() runs one decode step; reset() rewinds the position first."""
    for _ in range(warmup):
        reset()
        step()
    sync(cuda)

    out = {}
    if cuda:
        pairs = []
        for _ in range(reps):
            reset()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            step()
            e.record()
            pairs.append((s, e))
        torch.cuda.synchronize()
        ms = [s.elapsed_time(e) for s, e in pairs]
        out.update(median_ms=q(ms, 0.5), p10_ms=q(ms, 0.1), p90_ms=q(ms, 0.9))

    launch, wall = [], []
    for _ in range(min(reps, 100)):
        reset()
        sync(cuda)
        t0 = time.perf_counter()
        step()
        t1 = time.perf_counter()
        sync(cuda)
        t2 = time.perf_counter()
        launch.append((t1 - t0) * 1e3)
        wall.append((t2 - t0) * 1e3)
    out.update(host_launch_ms=q(launch, 0.5), wall_sync_ms=q(wall, 0.5),
               wall_sync_p10_ms=q(wall, 0.1), wall_sync_p90_ms=q(wall, 0.9))
    if not cuda:                                   # no GPU stream to time: the host clock is the time
        out.update(median_ms=out["wall_sync_ms"], p10_ms=out["wall_sync_p10_ms"], p90_ms=out["wall_sync_p90_ms"])
    return {k: round(v, 4) for k, v in out.items()}


# ----------------------------------------------------------------------------
# Compiler bookkeeping. Everything here reads private torch state, so every
# function is guarded and returns what it could get.
# ----------------------------------------------------------------------------

_GPU_STATE_FIELDS = ["temperature.gpu", "power.draw", "clocks.sm",
                     "clocks_event_reasons.active", "clocks_throttle_reasons.active"]
_THERMAL_FLAGS = 0x8 | 0x20 | 0x40 | 0x80      # hw slowdown, sw thermal, hw thermal, hw power brake


def gpu_state(cuda):
    """
    Temperature, power, clock and throttle flags right after an arm ran. A
    thermally throttled GPU ran the attention sweep 2.5 to 4 times slow (see
    docs/triton/FINDINGS.md, 2026-12-26), so every row carries this.
    """
    if not cuda:
        return {}
    out = {}
    for field in _GPU_STATE_FIELDS:
        try:
            out[field] = subprocess.check_output(
                f"nvidia-smi --query-gpu={field} --format=csv,noheader,nounits -i 0",
                shell=True, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        except Exception:
            pass                                    # field not known to this driver
    flags = 0
    for key in _GPU_STATE_FIELDS[3:]:
        try:
            flags |= int(out.get(key, "0x0"), 16)
        except ValueError:
            pass
    out["thermal_throttle"] = bool(flags & _THERMAL_FLAGS)
    return out


def dynamo_counters():
    try:
        from torch._dynamo.utils import counters
        return {"frames_total": int(counters["frames"]["total"]),
                "frames_ok": int(counters["frames"]["ok"]),
                "unique_graphs": int(counters["stats"]["unique_graphs"]),
                "graph_breaks": int(sum(counters["graph_break"].values())),
                "cudagraph_skips": int(counters["inductor"]["cudagraph_skips"])}
    except Exception as e:
        return {"error": repr(e)}


def counter_delta(after, before, key):
    try:
        return after[key] - before[key]
    except Exception:
        return None


def inductor_counters():
    try:
        from torch._dynamo.utils import counters
        return {k: int(v) for k, v in counters["inductor"].items()}
    except Exception as e:
        return {"error": repr(e)}


def reset_compiler(cuda):
    """Drop compiled code and CUDA graphs so the next arm starts clean."""
    try:
        torch.compiler.reset()
    except Exception:
        try:
            torch._dynamo.reset()
        except Exception:
            pass
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()


def explain_step(dec, token, pos):
    """Graph and graph-break counts for the static step. Resets compiled state."""
    try:
        ids = torch.tensor([token], dtype=torch.long, device=dec.device)
        positions = torch.tensor([pos], dtype=torch.long, device=dec.device)
        with torch.no_grad():
            ex = torch._dynamo.explain(dec.static)(ids, positions)
        return {"graph_count": int(ex.graph_count), "graph_break_count": int(ex.graph_break_count),
                "op_count": getattr(ex, "op_count", None),
                "break_reasons": [str(r)[:400] for r in list(getattr(ex, "break_reasons", []))[:10]]}
    except Exception as e:
        return {"error": repr(e), "trace": traceback.format_exc()[-1000:]}


class CodeDump:
    """
    Save the code Inductor generates. Two independent routes, because neither can
    be tested without a GPU: (1) the `output_code` log artifact, captured by a
    file handler per arm; (2) Inductor's own debug trace folder, which also holds
    the IR before and after fusion.
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.status = {}
        try:
            torch._logging.set_logs(output_code=True, recompiles=True)
            self.status["output_code_log"] = True
        except Exception as e:
            self.status["output_code_log"] = repr(e)
        try:
            import torch._dynamo.config as dcfg
            import torch._inductor.config as icfg
            dcfg.debug_dir_root = str(self.folder / "inductor_trace")
            icfg.trace.enabled = True
            self.status["trace_dir"] = dcfg.debug_dir_root
        except Exception as e:
            self.status["trace_dir"] = repr(e)

    def open(self, name):
        try:
            h = logging.FileHandler(self.folder / f"{name}.log", mode="w")
            h.setLevel(logging.DEBUG)
            logging.getLogger("torch._inductor").addHandler(h)
            return h
        except Exception:
            return None

    def close(self, h):
        if h is not None:
            logging.getLogger("torch._inductor").removeHandler(h)
            h.close()


# ----------------------------------------------------------------------------
# Kernel launches per step
# ----------------------------------------------------------------------------

def profile_steps(step, reset, n, cuda):
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    with profile(activities=acts):                 # throwaway: the first session pays one-off setup
        reset()
        step()
        sync(cuda)
    with profile(activities=acts) as prof:
        for _ in range(n):
            reset()
            step()
        sync(cuda)

    events = list(prof.events())
    on_gpu = [e for e in events if getattr(e, "device_type", None) == DeviceType.CUDA]
    on_cpu = [e for e in events if getattr(e, "device_type", None) != DeviceType.CUDA]
    cpu_names = {e.name for e in on_cpu}

    kernels, memops, annotations, runtime, aten = Counter(), Counter(), Counter(), Counter(), Counter()
    busy_us = 0.0
    for e in on_gpu:
        if e.name.startswith(("Memcpy", "Memset")):
            memops[e.name] += 1
        elif e.name in cpu_names:                  # a CPU-side span mirrored onto the GPU track, not a kernel
            annotations[e.name] += 1
        else:
            kernels[e.name] += 1
            try:
                busy_us += e.time_range.elapsed_us()
            except Exception:
                pass
    for e in on_cpu:
        if e.name.startswith("aten::"):
            aten[e.name] += 1
        elif re.match(r"cu(da)?[A-Z]", e.name):     # CUDA runtime / driver calls: cudaLaunchKernel, cuLaunchKernel
            runtime[e.name] += 1

    per = lambda c: round(sum(c.values()) / n, 2)
    top = lambda c, k: [[name[:120], round(cnt / n, 2)] for name, cnt in c.most_common(k)]
    launches = sum(v for name, v in runtime.items() if "LaunchKernel" in name)
    graph_launches = sum(v for name, v in runtime.items() if "GraphLaunch" in name)
    return {"profiled_steps": n,
            "kernels_per_step": per(kernels), "distinct_kernels": len(kernels),
            "memops_per_step": per(memops),
            "kernel_busy_ms_per_step": round(busy_us / n / 1e3, 4),
            "launch_calls_per_step": round(launches / n, 2),
            "graph_launches_per_step": round(graph_launches / n, 2),
            "aten_ops_per_step": per(aten),
            "top_kernels": top(kernels, 30), "runtime_calls": top(runtime, 15),
            "top_aten_ops": top(aten, 15), "gpu_annotations": top(annotations, 10)}


# ----------------------------------------------------------------------------
# One arm of one cell
# ----------------------------------------------------------------------------

def run_arm(row, model, mode, cell, a, cuda, compile_options, dump, checkpoint):
    """
    Fills `row` in place, so whatever was measured before an exception survives.
    cell: dict with the shared cache, tokens and eager reference logits.
    checkpoint(): writes the row to disk as it stands.
    """
    L, cache, tokens = cell["L"], cell["cache"], cell["tokens"]
    handle = None
    if dump is not None and compile_kwargs(mode) is not None:
        handle = dump.open(f"L{L}_{mode}")
        row["code_dump"] = True                    # compile time below includes writing the dump
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    dec = compile_decoder(model, mode, max_seq=cell["max_seq"], **compile_options)
    try:
        step  = lambda: dec.decode_step_device(tokens[0], cache)
        reset = lambda: dec.rewind(cache, L)

        # First calls, each timed alone. Call 1 compiles (and, for the static arms,
        # copies the prompt's K/V into the static buffers).
        c0 = dynamo_counters()
        first = []
        for _ in range(3):
            reset()
            sync(cuda)
            t0 = time.perf_counter()
            out = step()
            sync(cuda)
            first.append(round(time.perf_counter() - t0, 4))
        row.update(compile_s=first[0], first_calls_s=first)
        c1 = dynamo_counters()
        row["graphs_first_calls"] = counter_delta(c1, c0, "unique_graphs")

        # Correctness at position L. Compared at once: under CUDA graphs the
        # output is overwritten by the next step.
        ref = cell["ref"][0]
        diff = float((out.float() - ref.float()).abs().max())
        row.update(max_abs_diff=diff, ref_abs_max=float(ref.float().abs().max()),
                   argmax_match=bool(int(out.argmax()) == int(ref.argmax())),
                   finite=bool(torch.isfinite(out).all()))

        trials = [time_steps(step, reset, a.reps, a.warmup, cuda) for _ in range(a.trials)]
        row["trials"] = trials
        for k in trials[0]:
            row[k] = q([t[k] for t in trials], 0.5)

        # Position advancing, as in real generation: must not recompile, must
        # keep matching eager.
        reset()
        grow = []
        for j, tok in enumerate(tokens):
            out = dec.decode_step_device(tok, cache)
            grow.append(float((out.float() - cell["ref"][j].float()).abs().max()))
        reset()
        row.update(growth_steps=len(tokens), growth_max_abs_diff=max(grow), growth_last_abs_diff=grow[-1])
        row["within_tol"] = bool(max(diff, max(grow)) <= a.tol)

        c2 = dynamo_counters()
        # Two counters, because neither is documented: graphs compiled (counted on
        # every compile) and frames converted (not counted under fullgraph=True
        # in some versions). A recompile raises at least one of them.
        new = [d for d in (counter_delta(c2, c1, "unique_graphs"), counter_delta(c2, c1, "frames_total"))
               if d is not None]
        row.update(recompiles=max(new) if new else None,
                   unique_graphs=counter_delta(c2, c0, "unique_graphs"),
                   frames_compiled=counter_delta(c2, c0, "frames_total"),
                   graph_breaks=counter_delta(c2, c0, "graph_breaks"),
                   cudagraph_skips=counter_delta(c2, c0, "cudagraph_skips"))
        if compile_kwargs(mode) is not None:
            row["inductor_counters"] = inductor_counters()
        if cuda:
            row["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)

        # Profiled last, and the row is saved first: the profiler tracing a CUDA
        # graph is the step most likely to take the whole process down, and a
        # crash here must not cost the timings above.
        if a.profile_steps > 0:
            row["profile"] = {"status": "started, not finished"}
            checkpoint()
            try:
                row["profile"] = profile_steps(step, reset, a.profile_steps, cuda)
            except Exception as e:
                row["profile"] = {"error": repr(e), "trace": traceback.format_exc()[-1000:]}
        else:
            row["profile"] = {"status": "skipped"}
    finally:
        if dump is not None:
            dump.close(handle)
        del dec


def build_cell(model, L, a, cuda):
    """Prefill L random tokens and record the eager logits every arm is compared with."""
    max_seq = a.max_seq or -(-(L + a.growth + 1) // 64) * 64
    if L + a.growth + 1 > max_seq:
        raise ValueError(f"L={L} plus {a.growth} growth steps does not fit --max-seq {max_seq}")
    vocab = model.config["vocab_size"]
    rng = random.Random(a.seed + L)
    prompt = [rng.randrange(vocab) for _ in range(L)]
    tokens = [rng.randrange(vocab) for _ in range(max(1, a.growth))]

    cache = model.make_cache(max_seq)
    for i in range(0, L, a.prefill_chunk):         # chunked: the (heads, chunk, history) scores stay small
        model.prefill(prompt[i:i + a.prefill_chunk], cache)
    assert cache.pos == L

    ref = [model.decode_step_device(t, cache).clone() for t in tokens]
    cache.pos = L
    sync(cuda)
    return {"L": L, "max_seq": max_seq, "cache": cache, "tokens": tokens, "ref": ref}


# ----------------------------------------------------------------------------
# Sweep
# ----------------------------------------------------------------------------

def metadata(a, cuda):
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    def cfg(path):
        try:
            obj = torch
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except Exception as e:
            return f"unavailable: {e!r}"

    import importlib.metadata as md
    pkgs = {}
    for p in ("torch", "triton"):
        try:
            pkgs[p] = md.version(p)
        except Exception:
            pkgs[p] = None
    import torch._dynamo, torch._inductor.config  # noqa: F401  (make the config modules reachable below)
    meta = {"host": socket.gethostname(), "time": datetime.now().isoformat(timespec="seconds"),
            "device": a.device,
            "commit": sh(f"git -C '{_ROOT}' rev-parse HEAD"),
            "dirty": bool(sh(f"git -C '{_ROOT}' status --porcelain -uno")),
            "torch_cuda": torch.version.cuda, "packages": pkgs,
            "job": os.environ.get("SLURM_JOB_ID"), "argv": sys.argv,
            "inductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "compiler_config": {
                "cudagraphs": cfg("_inductor.config.triton.cudagraphs"),
                "cudagraph_trees": cfg("_inductor.config.triton.cudagraph_trees"),
                "cudagraph_support_input_mutation": cfg("_inductor.config.triton.cudagraph_support_input_mutation"),
                "fx_graph_cache": cfg("_inductor.config.fx_graph_cache"),
                "force_disable_caches": cfg("_inductor.config.force_disable_caches"),
                "inline_inbuilt_nn_modules": cfg("_dynamo.config.inline_inbuilt_nn_modules"),
            }}
    if cuda:
        meta.update(
            gpu=torch.cuda.get_device_name(0),
            gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
            driver=sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
            clocks=sh("nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader | head -1"))
    return meta


def load_model(a):
    from engine.model_gpu import LlamaModelGPU
    if a.tiny:
        config, source = TINY_CONFIG, f"tiny random (seed {a.seed})"
        weights = random_weights(config, a.device, a.seed)
    elif a.random_weights:
        config, source = LLAMA_3_2_1B_CONFIG, f"random (seed {a.seed})"
        weights = random_weights(config, a.device, a.seed)
    else:
        from engine.loader import load_config, load_weights_gpu
        if not (Path(a.weights) / "model.safetensors").exists():
            raise SystemExit(f"No weights in {a.weights}/. Pass --random-weights to run without them.")
        config, source = load_config(a.weights), str(a.weights)
        weights = load_weights_gpu(a.weights, config, a.device)
    return LlamaModelGPU(weights, config, device=a.device), source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, nargs="+", default=[16, 128, 512, 2048], help="context lengths")
    ap.add_argument("--modes", nargs="+", default=list(COMPILE_MODES), choices=list(COMPILE_MODES))
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--growth", type=int, default=16, help="steps with the position advancing (recompile check)")
    # Off by default: once torch.profiler has run in a process, every later eager
    # step in that process is about 3 ms slower (9.4 -> 12.6 ms measured), so
    # kernel counts come from a SEPARATE run whose timings are not used.
    ap.add_argument("--profile-steps", type=int, default=0,
                    help="steps under torch.profiler; 0 (default) skips profiling. A run with profiling "
                         "is for kernel COUNTS only: its timings are inflated")
    ap.add_argument("--max-seq", type=int, default=0, help="static cache rows for every cell; 0 = about L")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--tol", type=float, default=0.1, help="allowed max |logit difference| against eager")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", type=str, default=str(_ROOT / "weights"))
    ap.add_argument("--random-weights", action="store_true", help="random weights from the built-in config")
    ap.add_argument("--tiny", action="store_true", help="tiny random model: checks this script, measures nothing")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--fullgraph", action="store_true", help="make a graph break an error")
    ap.add_argument("--backend", type=str, default=None, help="torch.compile backend (default: inductor)")
    ap.add_argument("--cold-compile", action="store_true", help="disable the compiler's on-disk caches")
    ap.add_argument("--dump-code", action="store_true", help="save generated Inductor code under the results folder")
    ap.add_argument("--no-recheck", action="store_true", help="skip the eager_recheck arm")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(_ROOT / "bench" / "results" / "compile"))
    a = ap.parse_args()
    if a.smoke:
        a.L, a.reps, a.warmup, a.trials, a.growth, a.profile_steps = [64], 20, 5, 1, 4, 2

    cuda = a.device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. For a script check without a GPU: --tiny --device cpu")

    meta = metadata(a, cuda)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = meta["gpu"].split()[-1].lower() if cuda else "cpu"
    stem = f"{datetime.now():%Y%m%d_%H%M%S}_{meta['host'].split('.')[0]}_{tag}" + ("_smoke" if a.smoke else "")
    json_path = Path(a.resume) if a.resume else out_dir / f"{stem}.json"

    rows, errors, runs = [], [], []
    if a.resume and json_path.exists():
        old = json.loads(json_path.read_text())
        rows, runs = old.get("rows", []), old.get("runs", [])
    runs.append(meta)
    done = {(r["L"], r["mode"]) for r in rows if "error" not in r}

    def save():
        tmp = json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"meta": runs[0], "runs": runs, "rows": rows, "errors": errors}, indent=1))
        os.replace(tmp, json_path)

    if a.cold_compile:
        try:
            torch._inductor.config.force_disable_caches = True
            meta["cold_compile"] = True
        except Exception as e:
            meta["cold_compile"] = repr(e)
    try:
        torch._logging.set_logs(recompiles=True)           # recompile reasons go to the job log
    except Exception:
        pass
    dump = None
    if a.dump_code:
        dump = CodeDump(json_path.with_name(json_path.stem + "_code"))
        meta["code_dump"] = dump.status

    compile_options = {}
    if a.fullgraph:
        compile_options["fullgraph"] = True
    if a.backend:
        compile_options["backend"] = a.backend

    try:
        meta["profiled_run"] = a.profile_steps > 0      # True => timings in this file are inflated
        model, meta["weights"] = load_model(a)
        meta["config"] = {k: v for k, v in model.config.items() if not isinstance(v, (list, dict))}
    except Exception as e:
        errors.append({"cell": "load_model", "error": repr(e), "trace": traceback.format_exc()[-1500:]})
        save()
        raise
    save()

    arms = list(a.modes)
    if "eager" in arms and len(arms) > 1 and not a.no_recheck:
        arms.append("eager_recheck")

    for L in a.L:
        todo = [arm for arm in arms if (L, arm) not in done]
        if not todo:
            continue
        try:
            cell = build_cell(model, L, a, cuda)
        except Exception as e:
            errors.append({"cell": f"L={L} build", "error": repr(e), "trace": traceback.format_exc()[-1500:]})
            print(f"L={L:<6d} BUILD ERROR {e!r}")
            save()
            reset_compiler(cuda)
            continue

        explain = None
        if any(compile_kwargs(arm.replace("eager_recheck", "eager")) is not None for arm in todo):
            probe = compile_decoder(model, "static", max_seq=cell["max_seq"])
            probe.static.load_cache(cell["cache"])
            explain = explain_step(probe, cell["tokens"][0], L)     # before any arm: explain resets the compiler
            del probe
            reset_compiler(cuda)

        for arm in todo:
            mode = "eager" if arm == "eager_recheck" else arm
            row = {"L": L, "mode": arm, "max_seq": cell["max_seq"], "reps": a.reps, "warmup": a.warmup}
            if compile_kwargs(mode) is not None:
                row["explain"] = explain

            def checkpoint(row=row, key=(L, arm)):
                rows[:] = [r for r in rows if (r["L"], r["mode"]) != key] + [row]    # replaces a failed row on rerun
                save()

            try:
                run_arm(row, model, mode, cell, a, cuda, compile_options, dump, checkpoint)
                print(f"L={L:<6d} {arm:16s} {row['median_ms']:9.3f} ms  (p10 {row['p10_ms']:.3f}, p90 {row['p90_ms']:.3f})"
                      f"  compile {row['compile_s']:7.2f} s  recompiles {row['recompiles']}"
                      f"  kernels/step {row['profile'].get('kernels_per_step')}"
                      f"  diff {row['growth_max_abs_diff']:.1e}")
            except Exception as e:
                row.update(error=repr(e), trace=traceback.format_exc()[-2000:])
                errors.append({"cell": f"L={L} {arm}", "error": repr(e)})
                print(f"L={L:<6d} {arm:16s} ERROR {e!r}")
            row["gpu_state"] = gpu_state(cuda)
            if row["gpu_state"].get("thermal_throttle"):
                print(f"   THROTTLED after this arm: {row['gpu_state']}")
            checkpoint()
            cell["cache"].pos = L
            reset_compiler(cuda)

        del cell
        reset_compiler(cuda)

    save()
    print(f"\nWrote {json_path}   ({len(rows)} rows, {len(errors)} errors)")


if __name__ == "__main__":
    main()
