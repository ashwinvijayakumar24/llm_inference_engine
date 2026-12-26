"""
Opt-in torch.compile support for the batch-1 GPU decode step.

Nothing imports this module unless asked to, so the engine's default behaviour
is unchanged: LlamaModelGPU.decode_step() is the same eager code it always was.

    from engine.compile_utils import compile_decoder
    dec = compile_decoder(model, mode="reduce-overhead", max_seq=2048)
    for tok in generate(dec, prompt_ids, greedy):      # same interface as the model
        ...

MODES
    "eager"            the engine's own decode step, untouched (the default)
    "static"           the static-shape step below, NOT compiled. A control: it
                       separates "the step was rewritten" from "the step was compiled"
    "default"          torch.compile(step)
    "reduce-overhead"  torch.compile(step, mode="reduce-overhead"): Inductor plus
                       CUDA graphs (the whole step is replayed as one launch)

WHY THE COMPILED STEP IS A SEPARATE FUNCTION AND NOT torch.compile(model.decode_step)
Each item is something in the eager step that the compiler handles badly.

1. The KV history grows by one row per step. The eager step reads
   `kv_cache.k[layer, :pos + 1]`, and `pos` is a Python int on the cache object.
   The compiler bakes a Python int into the graph as a constant and guards on
   it, so every step fails the guard and recompiles (then gives up at the
   recompile limit and runs eagerly). `torch._dynamo.mark_dynamic` would make the
   length symbolic and fix that for the default mode, but CUDA graphs record
   fixed shapes: reduce-overhead would record one graph per distinct length.
   So the compiled step uses STATIC shapes instead: attention runs over the
   whole preallocated buffer (`max_seq` rows) and a mask hides the rows past
   the current position. The position is a tensor input, so its value is data
   and never a guard. One graph serves every step; nothing needs mark_dynamic.
   The cost is honest and visible: attention work scales with `max_seq`, not
   with the current length, so size `max_seq` to the request, not to 131072.

2. Python-side state mutation. `kv_cache.advance(1)` mutates a Python object.
   Inside a compiled region that is a side effect to be replayed and guarded;
   here it stays outside, in CompiledDecoder, in plain Python.

3. In-place cache writes under CUDA graphs. A CUDA graph copies every input
   that is not at a fixed address into its own memory on each replay, and it
   refuses to run at all ("skipping cudagraphs due to mutated inputs") when the
   function writes into such an input. Tensors that are parameters or buffers of
   an nn.Module are treated as fixed-address ("static") inputs: no copy, and
   writes into them are allowed. So the weights (2.5 GB that must not be copied
   per step) and the K/V buffers (written every step) are all registered buffers
   of StaticDecodeStep. They share storage with model.weights; nothing is copied.

4. One buffer per layer, not one stacked `(n_layers, max_seq, ...)` tensor.
   The compiler first rewrites every in-place write as "build a new tensor,
   copy it back at the end", then a later pass turns that back into a true
   in-place write when the pattern is simple. A write straight into a whole
   input (`buf.index_put_`) is the simple pattern. A write into a slice of a
   stacked tensor is not guaranteed to be recovered, and the fallback would copy
   the whole stacked cache once per layer per step.

5. The custom CUDA kernel (`use_cuda_attn=True`) is a nanobind call the compiler
   cannot see into: it would split the graph in 16 places and CUDA graphs could
   not capture it. The compiled step is pure PyTorch and never calls it, whatever
   the model was built with.

6. QuantWeight linears dequantize on every call; compiling that is a different
   study. The static step refuses them with a clear error.

The static step's attention is mathematically the eager attention (same fp32
scores, same softmax, same fp16 weighted sum) but not bit-identical: it keeps
the 8 KV heads grouped instead of repeating them to 32, and it sums over masked
rows that contribute exactly zero. bench/bench_compile.py records the difference.
"""

import torch
import torch.nn.functional as F

from engine.components_gpu import apply_rope_gpu, linear, rms_norm_gpu, swiglu_ffn_gpu
from engine.quant import QuantWeight

__all__ = [
    "COMPILE_MODES", "LLAMA_3_2_1B_CONFIG", "resolve_mode", "uses_cuda_graphs",
    "compile_kwargs", "random_weights", "static_decode_attention",
    "StaticDecodeStep", "CompiledDecoder", "compile_decoder",
]

COMPILE_MODES = ("eager", "static", "default", "reduce-overhead")

_MODE_ALIASES = {
    None: "eager", "none": "eager", "off": "eager", "eager": "eager",
    "static": "static", "static-eager": "static",
    "default": "default", "compile": "default",
    "reduce-overhead": "reduce-overhead", "reduce_overhead": "reduce-overhead",
    "cudagraphs": "reduce-overhead",
}

# Llama 3.2 1B, the fields the engine reads (copied from the model's config.json).
# Lets a model be built with random weights where the gated weights are absent.
LLAMA_3_2_1B_CONFIG = {
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-05,
    "rope_theta": 500000.0,
    "rope_scaling": {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    },
    "initializer_range": 0.02,
    "tie_word_embeddings": True,
}


def resolve_mode(mode) -> str:
    """Normalise a mode name (or None) to one of COMPILE_MODES."""
    key = mode.strip().lower() if isinstance(mode, str) else mode
    try:
        return _MODE_ALIASES[key]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown compile mode {mode!r}. Known: {', '.join(COMPILE_MODES)}") from None


def uses_cuda_graphs(mode) -> bool:
    return resolve_mode(mode) == "reduce-overhead"


def compile_kwargs(mode) -> dict | None:
    """
    Keyword arguments for torch.compile, or None when the mode does not compile.

    dynamic=False: every shape in the static step is fixed, so tell the compiler
    not to look for symbolic dimensions (and never to recompile "as dynamic").
    """
    mode = resolve_mode(mode)
    if mode in ("eager", "static"):
        return None
    kw = {"dynamic": False}
    if mode == "reduce-overhead":
        kw["mode"] = "reduce-overhead"
    return kw


def random_weights(config: dict, device: str = "cuda:0", seed: int = 0) -> dict:
    """
    Random fp16 weights with the engine's key scheme, built from the config alone
    (no weight files, no download). Linears and the embedding are N(0, std) with
    the config's initializer_range; RMSNorm weights are ones. Good for timing and
    for eager-vs-compiled agreement; the text it generates is noise.
    """
    from engine.loader import _expected_shapes

    std = float(config.get("initializer_range", 0.02))
    g   = torch.Generator(device=device).manual_seed(seed)
    weights: dict = {}
    for name, shape in _expected_shapes(config).items():
        if len(shape) == 1:
            weights[name] = torch.ones(shape, dtype=torch.float16, device=device)
        else:
            w = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
            weights[name] = w.mul_(std).half()
            del w

    if config.get("tie_word_embeddings", False):
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    else:
        shape = (config["vocab_size"], config["hidden_size"])
        w = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
        weights["lm_head.weight"] = w.mul_(std).half()
    return weights


def static_decode_attention(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    visible: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """
    One query token against a fixed-size K/V buffer, rows past the current
    position masked out.

    q:       (1, n_heads, head_dim) fp16, RoPE applied
    k_buf:   (max_seq, n_kv_heads, head_dim) fp16, this step's row already written
    v_buf:   same shape
    visible: (max_seq,) bool, True for rows [0, pos]
    returns  (1, n_heads * head_dim) fp16

    Query head h reads KV head h // groups, so reshaping the 32 query heads to
    (8, 4, head_dim) puts each group next to its KV head and no K/V copy per
    query head is needed (the eager path makes one with repeat_interleave).
    """
    groups = n_heads // n_kv_heads
    scale  = 1.0 / (head_dim ** 0.5)

    qg = q.reshape(n_kv_heads, groups, head_dim).float()       # (n_kv, groups, head_dim)
    kt = k_buf.permute(1, 2, 0).float()                        # (n_kv, head_dim, max_seq)

    scores = torch.matmul(qg, kt) * scale                      # fp32, (n_kv, groups, max_seq)
    scores = scores.masked_fill(~visible, float("-inf"))       # exp(-inf) == 0: masked rows add nothing
    probs  = F.softmax(scores, dim=-1).half()

    out = torch.matmul(probs, v_buf.transpose(0, 1))           # (n_kv, groups, head_dim)
    return out.reshape(1, n_heads * head_dim)


class StaticDecodeStep(torch.nn.Module):
    """
    One batch-1 decode step with every shape fixed: the function that gets compiled.

    forward(ids, positions) -> logits (vocab,) fp16 on device
        ids:       (1,) int64, the token to feed
        positions: (1,) int64, its position == number of tokens already cached

    It writes the token's K/V into row `positions` of its own per-layer buffers
    and attends over rows [0, positions]. It does not advance anything: the caller
    owns the position (see CompiledDecoder). See the module docstring for why the
    weights and the cache are buffers of an nn.Module.
    """

    _PER_LAYER = (
        "input_layernorm.weight",
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    )

    def __init__(self, model, max_seq: int = 2048):
        super().__init__()
        w = model.weights
        if max_seq > model.cos.shape[0]:
            raise ValueError(f"max_seq={max_seq} exceeds the RoPE table ({model.cos.shape[0]} positions)")

        self.max_seq  = int(max_seq)
        self.n_heads  = model.n_heads
        self.n_kv     = model.n_kv
        self.head_dim = model.head_dim
        self.n_layers = model.n_layers
        self.eps      = model.eps

        # Buffers share storage with model.weights (register_buffer does not copy).
        # persistent=False: nothing here belongs in a state_dict.
        self._attr_of: dict[int, str] = {}          # id(tensor) -> buffer name; keeps a tied lm_head one buffer
        self._embed   = self._share(w["model.embed_tokens.weight"], "model.embed_tokens.weight")
        self._norm    = self._share(w["model.norm.weight"], "model.norm.weight")
        self._lm_head = self._share(w["lm_head.weight"], "lm_head.weight")
        self.register_buffer("cos", model.cos, persistent=False)
        self.register_buffer("sin", model.sin, persistent=False)

        device = w["model.embed_tokens.weight"].device
        self.register_buffer("slot_ix", torch.arange(self.max_seq, device=device), persistent=False)

        self._layers: list[tuple[str, ...]] = []    # per layer: 9 weight names, then k and v buffer names
        for i in range(self.n_layers):
            names = [self._share(w[f"model.layers.{i}.{s}"], f"model.layers.{i}.{s}") for s in self._PER_LAYER]
            for kv in ("k", "v"):
                buf = torch.zeros((self.max_seq, self.n_kv, self.head_dim), dtype=torch.float16, device=device)
                self.register_buffer(f"{kv}_cache_{i}", buf, persistent=False)
                names.append(f"{kv}_cache_{i}")
            self._layers.append(tuple(names))

    def _share(self, t, key: str) -> str:
        if isinstance(t, QuantWeight):
            raise TypeError(f"{key} is a QuantWeight: the static decode step supports fp16 weights only")
        if id(t) not in self._attr_of:
            name = "w_" + key.replace(".", "_")
            self.register_buffer(name, t, persistent=False)
            self._attr_of[id(t)] = name
        return self._attr_of[id(t)]

    def load_cache(self, kv_cache) -> None:
        """Copy rows [0, kv_cache.pos) of an engine KVCacheGPU into the static buffers."""
        pos = kv_cache.pos
        if pos > self.max_seq:
            raise ValueError(f"cache holds {pos} tokens but the static step was built with max_seq={self.max_seq}")
        with torch.no_grad():
            for i, names in enumerate(self._layers):
                getattr(self, names[-2])[:pos].copy_(kv_cache.k[i, :pos])
                getattr(self, names[-1])[:pos].copy_(kv_cache.v[i, :pos])

    def export_cache(self, kv_cache, upto: int) -> None:
        """Copy rows [0, upto) of the static buffers back into an engine KVCacheGPU."""
        with torch.no_grad():
            for i, names in enumerate(self._layers):
                kv_cache.k[i, :upto].copy_(getattr(self, names[-2])[:upto])
                kv_cache.v[i, :upto].copy_(getattr(self, names[-1])[:upto])

    def forward(self, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x       = getattr(self, self._embed)[ids]              # (1, hidden) fp16
        cos_pos = self.cos[positions]                          # (1, head_dim) fp32
        sin_pos = self.sin[positions]
        visible = self.slot_ix <= positions                    # (max_seq,) bool

        for names in self._layers:
            ln1    = getattr(self, names[0])
            q_w    = getattr(self, names[1])
            k_w    = getattr(self, names[2])
            v_w    = getattr(self, names[3])
            o_w    = getattr(self, names[4])
            ln2    = getattr(self, names[5])
            gate_w = getattr(self, names[6])
            up_w   = getattr(self, names[7])
            down_w = getattr(self, names[8])
            k_buf  = getattr(self, names[9])
            v_buf  = getattr(self, names[10])

            h = rms_norm_gpu(x, ln1, self.eps)
            q = linear(h, q_w).reshape(1, self.n_heads, self.head_dim)
            k = linear(h, k_w).reshape(1, self.n_kv,    self.head_dim)
            v = linear(h, v_w).reshape(1, self.n_kv,    self.head_dim)
            q = apply_rope_gpu(q, cos_pos, sin_pos)
            k = apply_rope_gpu(k, cos_pos, sin_pos)

            # Write before attend, so the token attends to itself. A write into a
            # whole buffer, indexed by a tensor: see points 1 and 4 in the module
            # docstring.
            k_buf.index_put_((positions,), k)
            v_buf.index_put_((positions,), v)

            h = static_decode_attention(q, k_buf, v_buf, visible, self.n_heads, self.n_kv, self.head_dim)
            x = x + linear(h, o_w)
            h = rms_norm_gpu(x, ln2, self.eps)
            x = x + swiglu_ffn_gpu(h, gate_w, up_w, down_w)

        x = rms_norm_gpu(x, getattr(self, self._norm), self.eps)
        return (x @ getattr(self, self._lm_head).T)[0]         # (vocab,) fp16


class CompiledDecoder:
    """
    LlamaModelGPU's make_cache / prefill / decode_step interface, with the decode
    step optionally replaced by the static (and optionally compiled) one. Drop-in
    for engine.scheduler.generate().

    Prefill always runs the engine's eager code: a prompt has a different length
    every request, which is exactly the shape variation a compiled graph cannot
    absorb, and it runs once per request so there is little to win.

    HAND-OFF. The engine's KVCacheGPU stays the request's cache object and its
    `.pos` stays the one source of truth for the position. On the first decode
    step after a prefill the prompt's K/V rows are copied once into the static
    buffers; from then on decode steps write ONLY to the static buffers, so the
    KVCacheGPU's rows past the prompt are stale until export_cache() is called.
    One decoder serves one request at a time.
    """

    def __init__(self, model, mode="eager", max_seq: int = 2048, **compile_options):
        self.model    = model
        self.mode     = resolve_mode(mode)
        self.max_seq  = int(max_seq)
        self.config   = model.config
        self.device   = model.device
        self.n_layers = model.n_layers
        self.n_kv     = model.n_kv
        self.head_dim = model.head_dim

        self.static = None           # StaticDecodeStep, or None in eager mode
        self._step  = None           # what a decode step calls: the module or its compiled wrapper
        self._graphs = uses_cuda_graphs(self.mode)
        self._synced_cache = None    # the KVCacheGPU the static buffers mirror ...
        self._synced_pos   = -1      # ... and the position they mirror it up to

        if self.mode != "eager":
            self.static = StaticDecodeStep(model, self.max_seq)
            self._step  = self.static
            kw = compile_kwargs(self.mode)
            if kw is not None:
                # Lazy: nothing is compiled until the first decode step.
                self._step = torch.compile(self.static, **{**kw, **compile_options})

    def make_cache(self, max_seq: int | None = None):
        return self.model.make_cache(self.max_seq if max_seq is None else max_seq)

    def prefill(self, token_ids: list[int], kv_cache):
        return self.model.prefill(token_ids, kv_cache)

    def rewind(self, kv_cache, pos: int) -> None:
        """
        Move the position back to `pos` without re-copying the cache. Rows below
        `pos` are untouched by later steps, so they are still valid. Used by the
        benchmark to time many steps at one context length.
        """
        if kv_cache is self._synced_cache and pos <= self._synced_pos:
            self._synced_pos = pos
        kv_cache.pos = pos

    def export_cache(self, kv_cache) -> None:
        """Copy the decoded rows back into the engine cache (no-op in eager mode)."""
        if self.static is not None and kv_cache is self._synced_cache:
            self.static.export_cache(kv_cache, kv_cache.pos)

    def decode_step_device(self, token_id: int, kv_cache) -> torch.Tensor:
        """
        One decode step; logits (vocab,) fp16 on device. Under reduce-overhead the
        returned tensor lives in memory the CUDA graph reuses: it is overwritten
        by the next step, so read or clone it before calling again.
        """
        if self.static is None:
            return self.model.decode_step_device(token_id, kv_cache)

        pos = kv_cache.pos
        if pos >= self.max_seq:
            raise ValueError(f"position {pos} does not fit the static step (max_seq={self.max_seq})")
        if kv_cache is not self._synced_cache or pos != self._synced_pos:
            self.static.load_cache(kv_cache)
            self._synced_cache = kv_cache

        # Same two small host->device copies the eager step makes. As tensors, the
        # token and the position are data to the compiled graph, never guards.
        ids       = torch.tensor([token_id], dtype=torch.long, device=self.device)
        positions = torch.tensor([pos], dtype=torch.long, device=self.device)

        if self._graphs:
            # Tells the CUDA-graph runtime that outputs of earlier steps are dead,
            # so it may reuse their memory instead of keeping every step alive.
            torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad():
            logits = self._step(ids, positions)

        # Python-side state changes stay out here, outside the compiled region.
        kv_cache.advance(1)
        self._synced_pos = pos + 1
        return logits

    def decode_step(self, token_id: int, kv_cache):
        """One decode step. Returns logits (vocab,) as CPU numpy, like the engine."""
        return self.decode_step_device(token_id, kv_cache).cpu().float().numpy()


def compile_decoder(model, mode="eager", max_seq: int = 2048, **compile_options) -> CompiledDecoder:
    """
    Wrap `model` for decoding in `mode` (see COMPILE_MODES). Extra keyword
    arguments go to torch.compile (for example fullgraph=True, backend="aot_eager").
    """
    return CompiledDecoder(model, mode=mode, max_seq=max_seq, **compile_options)
