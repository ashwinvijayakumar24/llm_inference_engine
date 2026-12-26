"""
Opt-in torch.compile support (engine/compile_utils.py) and its benchmark.

Most of this runs on CPU with a tiny random model and no weight files: mode
selection, the random-weights builder, the decode_step hook, and that the
static-shape decode step agrees with the engine's eager step. The compiler
itself is exercised on CPU only through the cheap "aot_eager" backend (graph
capture and the in-place-write rewrite, no code generation). The Inductor and
CUDA-graph tests need a GPU and skip cleanly without one.

    pytest tests/test_compile_utils.py -v
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from engine.compile_utils import (
    COMPILE_MODES, LLAMA_3_2_1B_CONFIG, StaticDecodeStep,
    compile_decoder, compile_kwargs, random_weights, resolve_mode,
    static_decode_attention, uses_cuda_graphs,
)
from engine.model_gpu import LlamaModelGPU

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

ROOT   = Path(__file__).resolve().parent.parent
PROMPT = [1, 5, 7, 9, 11]
STEPS  = [3, 96, 0, 42, 17, 8]          # fed in order, whatever the logits say
ATOL   = 5e-3                           # fp16 logits of magnitude ~1; observed difference ~3e-4

TINY = dict(LLAMA_3_2_1B_CONFIG, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=8, num_key_value_heads=2, head_dim=8, vocab_size=97,
            max_position_embeddings=256)


def tiny_model(device="cpu", seed=0):
    return LlamaModelGPU(random_weights(TINY, device, seed), TINY, device=device)


def run_steps(dec, max_seq=32):
    """Prefill PROMPT, feed STEPS; returns (logits (len(STEPS), vocab) fp32, cache)."""
    cache = dec.make_cache(max_seq)
    dec.prefill(PROMPT, cache)
    outs = [dec.decode_step_device(t, cache).clone() for t in STEPS]
    return torch.stack(outs).float().cpu(), cache


def graphs_compiled():
    """Graphs torch.compile has built since the last counters.clear(); a recompile adds one."""
    from torch._dynamo.utils import counters
    return counters["stats"]["unique_graphs"]


# ---------------------------------------------------------------------------
# Mode selection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("given, expected", [
    (None, "eager"), ("eager", "eager"), ("none", "eager"), ("off", "eager"),
    ("static", "static"),
    ("default", "default"), ("compile", "default"), (" Default ", "default"),
    ("reduce-overhead", "reduce-overhead"), ("reduce_overhead", "reduce-overhead"),
    ("cudagraphs", "reduce-overhead"),
])
def test_resolve_mode(given, expected):
    assert resolve_mode(given) == expected
    assert expected in COMPILE_MODES


@pytest.mark.parametrize("bad", ["max-autotune", "", 3, ["default"]])
def test_resolve_mode_rejects_unknown(bad):
    with pytest.raises(ValueError, match="Unknown compile mode"):
        resolve_mode(bad)


def test_compile_kwargs():
    assert compile_kwargs("eager") is None
    assert compile_kwargs("static") is None
    assert compile_kwargs("default") == {"dynamic": False}
    assert compile_kwargs("reduce-overhead") == {"dynamic": False, "mode": "reduce-overhead"}
    assert [m for m in COMPILE_MODES if uses_cuda_graphs(m)] == ["reduce-overhead"]


def test_eager_and_static_modes_never_call_torch_compile(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("torch.compile must not be called")
    monkeypatch.setattr(torch, "compile", boom)
    model = tiny_model()
    assert compile_decoder(model).mode == "eager"              # eager is the default
    assert compile_decoder(model).static is None
    assert isinstance(compile_decoder(model, "static", max_seq=32).static, StaticDecodeStep)
    with pytest.raises(AssertionError):
        compile_decoder(model, "default", max_seq=32)


def test_compile_options_reach_torch_compile(monkeypatch):
    seen = {}
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: seen.update(kw) or fn)
    compile_decoder(tiny_model(), "reduce-overhead", max_seq=32, fullgraph=True)
    assert seen == {"dynamic": False, "mode": "reduce-overhead", "fullgraph": True}


# ---------------------------------------------------------------------------
# Random-weights builder
# ---------------------------------------------------------------------------

def test_random_weights_keys_shapes_and_tie():
    from engine.loader import _expected_shapes
    w = random_weights(TINY, "cpu", seed=0)
    expected = _expected_shapes(TINY)
    assert set(w) == set(expected) | {"lm_head.weight"}
    for name, shape in expected.items():
        assert tuple(w[name].shape) == shape, name
        assert w[name].dtype == torch.float16
        assert torch.isfinite(w[name]).all()
    assert w["lm_head.weight"] is w["model.embed_tokens.weight"]
    assert torch.all(w["model.norm.weight"] == 1)
    std = float(w["model.layers.0.mlp.gate_proj.weight"].float().std())
    assert 0.015 < std < 0.025


def test_random_weights_seeded_and_untied():
    a, b, c = (random_weights(TINY, "cpu", seed=s) for s in (0, 0, 1))
    key = "model.layers.1.self_attn.q_proj.weight"
    assert torch.equal(a[key], b[key])
    assert not torch.equal(a[key], c[key])

    untied = random_weights(dict(TINY, tie_word_embeddings=False), "cpu")
    assert untied["lm_head.weight"] is not untied["model.embed_tokens.weight"]
    assert untied["lm_head.weight"].shape == (TINY["vocab_size"], TINY["hidden_size"])


def test_builtin_config_matches_weights_folder():
    path = ROOT / "weights" / "config.json"
    if not path.exists():
        pytest.skip("no weights/config.json to compare with")
    real = json.loads(path.read_text())
    for key, value in LLAMA_3_2_1B_CONFIG.items():
        assert real[key] == value, key


def test_random_weights_build_a_working_model():
    model = tiny_model()
    cache = model.make_cache(16)
    logits = model.prefill(PROMPT, cache)
    assert logits.shape == (TINY["vocab_size"],)
    assert np.all(np.isfinite(logits))
    assert np.abs(logits).max() > 0.05          # not a degenerate all-zero model


# ---------------------------------------------------------------------------
# The hook in model_gpu.py and the eager mode: nothing may change
# ---------------------------------------------------------------------------

def test_decode_step_is_decode_step_device_plus_host_copy():
    model = tiny_model()
    a, b = model.make_cache(16), model.make_cache(16)
    model.prefill(PROMPT, a)
    model.prefill(PROMPT, b)
    host = model.decode_step(3, a)
    dev  = model.decode_step_device(3, b)
    assert isinstance(host, np.ndarray) and host.dtype == np.float32
    assert dev.dtype == torch.float16 and dev.shape == (TINY["vocab_size"],)
    assert np.array_equal(host, dev.float().numpy())
    assert a.pos == b.pos == len(PROMPT) + 1


def test_eager_mode_is_bit_identical_to_the_model():
    model = tiny_model()
    ref, ref_cache = run_steps(model)
    got, got_cache = run_steps(compile_decoder(model, "eager"))
    assert torch.equal(ref, got)
    assert torch.equal(ref_cache.k, got_cache.k) and torch.equal(ref_cache.v, got_cache.v)
    assert ref_cache.pos == got_cache.pos == len(PROMPT) + len(STEPS)


def test_decoder_works_with_generate():
    from engine.sampler import greedy
    from engine.scheduler import generate
    model = tiny_model()
    ref = list(generate(model, PROMPT, greedy, max_tokens=6, max_seq=32))
    got = list(generate(compile_decoder(model, "static", max_seq=32), PROMPT, greedy, max_tokens=6, max_seq=32))
    assert len(ref) >= 1 and got == ref


# ---------------------------------------------------------------------------
# The static-shape step
# ---------------------------------------------------------------------------

def test_static_attention_matches_engine_attention():
    """Same projections fed to both: the masked fixed-size form equals the sliced form."""
    g = torch.Generator().manual_seed(0)
    n_heads, n_kv, d, max_seq, pos = 8, 2, 8, 24, 9
    q = (torch.randn(1, n_heads, d, generator=g) * 0.5).half()
    k = (torch.randn(max_seq, n_kv, d, generator=g) * 0.5).half()     # rows past pos hold junk on purpose
    v = (torch.randn(max_seq, n_kv, d, generator=g) * 0.5).half()
    visible = torch.arange(max_seq) <= pos
    got = static_decode_attention(q, k, v, visible, n_heads, n_kv, d)

    groups = n_heads // n_kv
    kf = k[:pos + 1].repeat_interleave(groups, dim=1).transpose(0, 1).float()
    vf = v[:pos + 1].repeat_interleave(groups, dim=1).transpose(0, 1)
    scores = torch.softmax(q.transpose(0, 1).float() @ kf.transpose(1, 2) / d ** 0.5, dim=-1).half()
    ref = (scores @ vf).transpose(0, 1).reshape(1, n_heads * d)
    assert torch.allclose(got.float(), ref.float(), atol=2e-3)


@pytest.mark.parametrize("max_seq", [len(PROMPT) + len(STEPS), 32, 200])
def test_static_mode_matches_eager(max_seq):
    model = tiny_model()
    ref, _ = run_steps(model, max_seq)
    got, cache = run_steps(compile_decoder(model, "static", max_seq=max_seq), max_seq)
    assert ref.abs().max() > 0.05
    assert torch.allclose(got, ref, atol=ATOL), float((got - ref).abs().max())
    assert torch.equal(got.argmax(-1), ref.argmax(-1))
    assert cache.pos == len(PROMPT) + len(STEPS)


def test_static_step_shares_weights_and_does_not_copy_them():
    model = tiny_model()
    step = StaticDecodeStep(model, 32)
    w = model.weights
    assert step.w_model_embed_tokens_weight.data_ptr() == w["model.embed_tokens.weight"].data_ptr()
    assert step._lm_head == step._embed                       # tied: one buffer, not two
    assert step.cos.data_ptr() == model.cos.data_ptr()
    names = [n for n, _ in step.named_buffers()]
    assert len(names) == len(set(names)) == 5 + TINY["num_hidden_layers"] * 11
    assert step.state_dict() == {}                            # nothing persistent
    assert step.k_cache_0.shape == (32, TINY["num_key_value_heads"], TINY["head_dim"])


def test_static_step_leaves_engine_cache_alone_until_export():
    model = tiny_model()
    ref, ref_cache = run_steps(model)
    dec = compile_decoder(model, "static", max_seq=32)
    _, cache = run_steps(dec)
    n = len(PROMPT)
    assert torch.equal(cache.k[:, :n], ref_cache.k[:, :n])    # prefill rows: written by the engine
    assert torch.all(cache.k[:, n:] == 0)                     # decode rows: only in the static buffers
    dec.export_cache(cache)
    assert torch.allclose(cache.k.float(), ref_cache.k.float(), atol=ATOL)
    assert torch.allclose(cache.v.float(), ref_cache.v.float(), atol=ATOL)


def test_rewind_repeats_a_step_without_reloading(monkeypatch):
    model = tiny_model()
    dec = compile_decoder(model, "static", max_seq=32)
    cache = dec.make_cache()
    dec.prefill(PROMPT, cache)
    first = dec.decode_step_device(3, cache).clone()

    loads = []
    monkeypatch.setattr(dec.static, "load_cache", lambda c: loads.append(c))
    for _ in range(3):
        dec.rewind(cache, len(PROMPT))
        assert cache.pos == len(PROMPT)
        assert torch.equal(dec.decode_step_device(3, cache), first)
    assert loads == [] and cache.pos == len(PROMPT) + 1


def test_new_request_reloads_the_static_buffers():
    model = tiny_model()
    dec = compile_decoder(model, "static", max_seq=32)
    run_steps(dec)                                            # request 1 leaves its rows behind
    other = [2, 4, 6, 8, 10, 12, 14]
    ref_cache, cache = model.make_cache(32), dec.make_cache()
    model.prefill(other, ref_cache)
    dec.prefill(other, cache)
    ref = model.decode_step_device(3, ref_cache)
    got = dec.decode_step_device(3, cache)
    assert torch.allclose(got.float(), ref.float(), atol=ATOL)


def test_static_step_refuses_what_it_cannot_do():
    from engine.quant import QuantWeight, quantize_int8_perchannel
    model = tiny_model()
    dec = compile_decoder(model, "static", max_seq=len(PROMPT))
    cache = dec.make_cache(16)
    dec.prefill(PROMPT, cache)
    with pytest.raises(ValueError, match="does not fit"):
        dec.decode_step_device(3, cache)
    assert cache.pos == len(PROMPT)                           # a refused step advances nothing

    with pytest.raises(ValueError, match="RoPE table"):
        StaticDecodeStep(model, TINY["max_position_embeddings"] + 1)

    key = "model.layers.0.mlp.up_proj.weight"
    weights = dict(model.weights)
    weights[key] = QuantWeight(*quantize_int8_perchannel(weights[key]), "int8")
    with pytest.raises(TypeError, match="QuantWeight"):
        StaticDecodeStep(LlamaModelGPU(weights, TINY, device="cpu"), 32)


# ---------------------------------------------------------------------------
# The compiler on CPU, through the cheap aot_eager backend (no code generation)
# ---------------------------------------------------------------------------

def _compiled_or_skip(model, mode, **options):
    """Build a compiled decoder and run one step, or skip where this platform cannot compile."""
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    dec = compile_decoder(model, mode, max_seq=32, **options)
    cache = dec.make_cache()
    dec.prefill(PROMPT, cache)
    try:
        dec.decode_step_device(STEPS[0], cache)
    except Exception as e:                                    # e.g. a Python version torch.compile rejects
        pytest.skip(f"torch.compile unavailable here: {e!r}"[:200])
    return dec


def test_static_step_captures_as_one_graph_and_never_recompiles():
    model = tiny_model()
    ref, _ = run_steps(model)
    dec = _compiled_or_skip(model, "default", backend="aot_eager", fullgraph=True)
    assert graphs_compiled() == 1                             # the first step compiled one graph
    got, _ = run_steps(dec)                                   # new request, six advancing positions
    assert graphs_compiled() == 1, "the position changing must not recompile"
    assert torch.allclose(got, ref, atol=ATOL), float((got - ref).abs().max())
    torch._dynamo.reset()


def test_explain_reports_no_graph_breaks():
    model = tiny_model()
    step = StaticDecodeStep(model, 32)
    try:
        ex = torch._dynamo.explain(step)(torch.tensor([3]), torch.tensor([5]))
    except Exception as e:
        pytest.skip(f"torch._dynamo.explain unavailable here: {e!r}"[:200])
    assert ex.graph_count == 1 and ex.graph_break_count == 0
    torch._dynamo.reset()


def test_bench_script_end_to_end_on_cpu(tmp_path):
    """The whole benchmark, tiny model, aot_eager backend: rows, errors, resume."""
    cmd = [sys.executable, "-m", "bench.bench_compile", "--tiny", "--device", "cpu", "--smoke",
           "--backend", "aot_eager", "--out-dir", str(tmp_path)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-2000:]
    (path,) = tmp_path.glob("*.json")
    data = json.loads(path.read_text())
    if any("error" in row for row in data["rows"]) and sys.platform != "linux":
        pytest.skip("torch.compile unavailable here: " + json.dumps(data["errors"])[:200])
    assert data["errors"] == []
    assert [row["mode"] for row in data["rows"]] == [*COMPILE_MODES, "eager_recheck"]
    for row in data["rows"]:
        assert row["L"] == 64 and row["within_tol"] and row["recompiles"] == 0
        assert row["median_ms"] > 0 and "error" not in row["profile"]
    compiled = [row for row in data["rows"] if row["mode"] in ("default", "reduce-overhead")]
    assert all(row["explain"]["graph_break_count"] == 0 and row["graphs_first_calls"] == 1 for row in compiled)

    # Resume: one failed row is rerun, finished rows are kept as they are.
    data["rows"][1] = {"L": 64, "mode": "static", "error": "simulated"}
    path.write_text(json.dumps(data))
    r = subprocess.run(cmd + ["--resume", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-2000:]
    again = json.loads(path.read_text())
    assert sorted(row["mode"] for row in again["rows"]) == sorted([*COMPILE_MODES, "eager_recheck"])
    assert all("error" not in row for row in again["rows"])
    assert len(again["runs"]) == 2
    kept = {row["mode"]: row for row in again["rows"]}
    assert kept["default"] == data["rows"][2]


# ---------------------------------------------------------------------------
# GPU: Inductor and CUDA graphs on the tiny model
# ---------------------------------------------------------------------------

@cuda_only
@pytest.mark.parametrize("mode", ["static", "default", "reduce-overhead"])
def test_gpu_modes_match_eager_without_recompiling(mode):
    from torch._dynamo.utils import counters
    model = tiny_model("cuda:0")
    ref, _ = run_steps(model)

    torch._dynamo.reset()
    counters.clear()
    dec = compile_decoder(model, mode, max_seq=32)
    cache = dec.make_cache()
    dec.prefill(PROMPT, cache)
    for _ in range(3):                                        # compile, then CUDA-graph record, then replay
        dec.rewind(cache, len(PROMPT))
        dec.decode_step_device(STEPS[0], cache)
    after_warm = graphs_compiled()

    got, _ = run_steps(dec)
    print(f"\n  {mode}: max diff {float((got - ref).abs().max()):.2e}, graphs {graphs_compiled()}, "
          f"cudagraph_skips {counters['inductor']['cudagraph_skips']}")
    assert torch.allclose(got, ref, atol=ATOL), float((got - ref).abs().max())
    assert graphs_compiled() == after_warm == (0 if mode == "static" else 1)
    if mode == "reduce-overhead":
        assert counters["inductor"]["cudagraph_skips"] == 0, "CUDA graphs were skipped: see the warning above"
    torch._dynamo.reset()
