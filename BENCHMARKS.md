# Benchmarks

Every measured number in this project, with the methodology and the command that produces it.
Source of record for all figures quoted in `README.md`.

**Hardware:** NVIDIA A100 40GB on Georgia Tech's PACE Phoenix cluster, CUDA 12.9.1, fp16 unless stated. The one exception is node `-11-0`, which has an 80GB A100; it was used for the confirmation run in Benchmark 1 and the repeat perplexity run in Benchmark 4.
Correctness development on Apple M4 (CPU/NumPy); all performance numbers on A100.

**Artifacts:** every figure below is backed by a committed file in `bench/results/` — CSV and JSON, stamped with hostname, GPU, and library versions. [`docs/BUILD_LOG.md`](docs/BUILD_LOG.md) is the per-phase build log with the original reasoning and the bugs hit along the way.

---

## Before reading the numbers

Two caveats that apply to everything below. They are here rather than in a footnote because they change how the numbers should be read.

**1. Cross-session absolute throughput is not comparable.** The same code ran at different speeds on different PACE A100 nodes, and I did not isolate why. The Phase 3 baselines (~79 tok/s) ran on node `-33-0`; the kernel off/on pair (59.5 → 62.0 tok/s) ran on `-31-0`. The node ID is in every result filename, so this is checkable rather than asserted. Only same-node comparisons are used, and each table marks which comparison it supports.

**2. Everything is batch 1, single request.** No claim here describes behaviour under concurrent load.

---

## Benchmark 1 — Engine vs. baselines (decode throughput, fp16)

**Question:** how close does a from-scratch engine get to a mature one on identical hardware?

| Backend | Decode tok/s | p99 ITL | Notes |
|---------|-------------|---------|-------|
| **This engine** | ~79 | ~13 ms | from-scratch reference |
| HuggingFace `transformers` | ~84 | ~12 ms | **~6% faster** |
| `llama.cpp` (CUDA) | ~390 | n/a | mature hand-optimized C++ (~5×) |

Per-prompt detail:

| Prompt | Tokens | This engine | HF | llama.cpp |
|--------|--------|------------|-----|-----------|
| short  | 40 | ~79 tok/s (p50 12.6 / p99 13.2 ms) | ~83 tok/s (p99 12.8 ms) | ~393 tok/s |
| medium | 46 | ~79 tok/s (p50 12.6 / p99 12.8 ms) | ~84 tok/s (p99 12.1 ms) | ~390 tok/s |
| long   | 57 | ~80 tok/s (p50 12.5 / p99 12.8 ms) | ~84 tok/s (p99 12.0 ms) | ~395 tok/s |

`llama-bench` reports average throughput only. The llama.cpp files in `bench/results/` fill the p50 and p99 columns with that average, so they are not percentiles.

TTFT was ~0.01 s for all three prompts — the prompts are short, so prefill is not the interesting quantity here.

### Confirmation run, with the attention implementation pinned

The June 5 run left `attn_implementation` to the library default and recorded neither it nor the `transformers` version. A later run on node `-11-0` pins it explicitly and verifies what actually loaded (`Active attention implementation: sdpa`, transformers 5.10.2 / torch 2.12.0+cu130):

| Backend | Decode tok/s | p99 ITL | Node |
|---------|-------------|---------|------|
| This engine | 60.8 | 16.5 ms | `-11-0` |
| HuggingFace (SDPA, pinned) | 63.8 | 15.7 ms | `-11-0` |
| **Gap** | **4.8%** | | |

Absolute throughput is far below the `-33-0` numbers (60.8 vs ~79), which is why only same-node comparisons are used. This node also has a different card, the 80GB A100. **The relative gap was similar on both: 5.6% on `-33-0`, 4.8% on `-11-0`.** "Within 6%" therefore holds on two nodes, once with the attention implementation confirmed rather than assumed.

### Methodology

- **Batch size 1.** The engine has no batch dimension; this is a single-request latency benchmark, not a throughput-under-load benchmark.
- **Greedy decoding**, 128 max new tokens, 3 prompts (40/46/57 tokens after the chat template), 1 warmup run discarded, 3 measured runs per prompt.
- **`decode_tok_s` excludes prefill** — it is `(n_tokens − 1) / Σ(inter-token latencies)`, so TTFT does not contaminate it (`bench/harness.py:135`).
- **Timing:** `time.perf_counter()` on the host around each yielded token. Valid here because both sides force a device synchronise every step — this engine at `engine/model_gpu.py:243` (`.cpu().float().numpy()`), HF at `bench/baseline_hf.py:88` (`int(...argmax())`). Neither side can hide work behind an async queue, so the host clock misses nothing on either.
- **The HF baseline is deliberately not `model.generate()`.** It hand-rolls the decode loop with `past_key_values` and `argmax` (`bench/baseline_hf.py:82-92`) so it mirrors this engine's loop structure. Timing `generate()` would measure its wrapper overhead and flatter this engine unfairly.
- **HF attention implementation:** pinned to `sdpa` via `--attn-impl` (`bench/baseline_hf.py`); the loaded implementation is read back after construction and written into the results row. The June 5 run predates this and recorded neither — closed by the confirmation run above.
- **llama.cpp** uses `llama-bench` with synthetic prompts of matching token lengths (40/46/57) and fp16 GGUF weights. tok/s depends on sequence length rather than content, so this is a fair throughput comparison even though the prompt text differs.

### Reproduce

```bash
python bench/harness.py     --backend gpu --max-tokens 128 --n-runs 3
python -m bench.baseline_hf --max-tokens 128 --n-runs 3 --attn-impl sdpa
python bench/baseline_llamacpp.py --gguf-path weights/model.gguf \
    --llama-bench-bin ../llama.cpp/build/bin/llama-bench   # GGUF conversion steps are in the script header
```

### What this shows

The gap to HF is about 6%: this engine calls separate matmuls, with RoPE, softmax and RMSNorm as distinct ops, while HF uses PyTorch's built-in SDPA. The gap showed up on both nodes, so it is not noise. The 5× gap to llama.cpp is expected and is not the point — llama.cpp has custom fused CUDA kernels, quantization-aware GEMM, and years of tuning. The value here is the **relative deltas of this engine's own optimizations**, each measured against its own baseline.

---

## Benchmark 2 — Custom CUDA decode-attention kernel (latency)

**Question:** how close does a hand-written decode-attention kernel get to PyTorch's SDPA?

Per-call latency in microseconds, batch 1, 32 query heads / 8 KV heads / head_dim 64 — the real Llama-3.2-1B decode shape.

| kv_seq | v1 (serial) | v2 (shared-mem) | v3 (split-KV) | PyTorch SDPA | **v3 vs SDPA** |
|--------|------------|----------------|--------------|--------------|-----------|
| 128  | 726  | 176  | 300 | 184 | **0.61×** *(v3 loses)* |
| 512  | 1569 | 365  | 189 | 185 | 0.98× |
| 1024 | 3120 | 714  | 189 | 185 | 0.98× |
| 2048 | 6225 | 1412 | 191 | 189 | 0.99× |

The last column is SDPA latency divided by v3 latency, so a value below 1 means v3 is slower. **v3 is slower than SDPA in every row**, by 1 to 2.3% from 512 tokens up.

**v3 is flat in sequence length** — 189 / 189 / 191 µs across 512 → 2048 — while v2 grows from 365 to 1412 µs. Splitting the KV cache across more blocks is the main change between them.

SDPA is also flat, at 184 to 189 µs from 128 to 2048 tokens. That suggests fixed per-call overhead accounts for much of both timings in this range. I did not measure longer contexts, so these numbers do not show which one scales better.

**At kv_seq=128, v3 takes 63% longer than SDPA (300 vs 184 µs).** I have not explained this. I first blamed the two kernel launches and the scratch allocation, but the 512-token case pays the same overhead, does more work, and finishes in 189 µs. It was also the first v3 case timed in the process, so a warmup effect is possible. Rerunning the lengths in a different order would test that.

### What "33× over naive" means, precisely

`6225 / 191 = 32.6×` at kv_seq=2048, comparing **v3 against v1**.

**v1 is not a naive-but-reasonable kernel. It launches `<<<n_heads, 1>>>` — 32 blocks of one thread each** (`kernels/attention_decode.cu:91`), occupying ~32 of an A100's 6912 CUDA cores. It is the CPU reference transcribed to a single CUDA thread, written deliberately as the first rung of a three-stage learning progression. The 33× measures how much parallelism was left on the table by construction, not a win over a real implementation.

**The useful comparison is against SDPA: v3 is within 3% of it at 512 to 2048 tokens, and well behind at 128.**

### The three stages

| Version | Structure | What it taught |
|---|---|---|
| v1 | 1 block/head, 1 thread; streaming (online) softmax | Flash-Attention's core insight in serial form — O(head_dim) state, not O(kv_seq) |
| v2 | 1 block/head, head_dim threads; shared-memory tree reduction | `__shared__`, `__syncthreads()`, parallel reduction. 4–8× over v1, but still scales with kv_seq — only 32 blocks on 108 SMs |
| v3 | (n_heads × n_splits) blocks; warp-shuffle reduction + flash-decoding combine | Occupancy is the lever. `__shfl_down_sync` in registers, no shared memory inside a warp |

The v2 → v3 win came from **launching more blocks**, not from a tighter inner loop. That is the transferable lesson.

### Methodology

- **CUDA events** around a 200-iteration loop, after 20 warmup iterations, divided by the count (`bench/bench_attn_kernel.py:32-44`). Events record on the GPU stream, so this is GPU time, not host time.
- **Mean, not median or p99** — a single outlier would inflate it.
- Inputs `randn * 0.1`, fp16 in/out with fp32 accumulation, matching the kernel's precision policy.
- **The custom kernels sync after every call** (`kernels/bindings.cpp:39,52,65`) while SDPA queues asynchronously — this biases the comparison *against* the custom kernel. The SDPA timing also leaves out the step that expands 8 KV heads to 32, which happens once before the timer starts.
- **Known unfixed inefficiency:** the v3 launcher calls `cudaMalloc`/`cudaFree` for its scratch buffers on every invocation (`kernels/attention_decode.cu:298-300, 310`), inside the timed path. A persistent buffer sized at construction would remove it. Left in place because the end-to-end measurement below showed attention was not the bottleneck.

### Reproduce

```bash
bash scripts/build_kernels.sh          # needs CUDA 12.x, sm_80
python -m bench.bench_attn_kernel      # -> bench/results/attn_kernel_microbench.csv
```

---

## Benchmark 3 — Kernel end-to-end (Amdahl)

**Question:** what does the v3 kernel buy in real generation?

The "off" case is this engine's own PyTorch attention (`engine/components_gpu.py:190-207`), which expands the KV heads and calls `matmul`, `softmax` and `matmul`. It is not SDPA, and it is not v1. The prompts were 40 to 57 tokens with up to 128 generated, so the cache never passed 185 tokens.

Same A100 node, back-to-back, kernel off vs on — **this is a valid same-session comparison.**

| Config | Decode tok/s | p50 ITL |
|--------|-------------|---------|
| kernel off (PyTorch attention) | 59.5 | 16.8 ms |
| kernel on (v3) | 62.0 | 16.1 ms |
| **Delta** | **+4.1%** | −0.7 ms |

*(These absolute values are lower than Benchmark 1's ~79 tok/s because they come from a different node. The +4.1% delta is the meaningful figure; the absolutes are not comparable across sessions.)*

### Why only 4%

Both causes below come from reading the code and counting bytes. Neither was profiled.

**Cause 1 — Amdahl.** At these context lengths attention is a minor fraction of a decode step. The step is dominated by the linear GEMMs: Q/K/V/O projections plus the 2048 → 8192 → 2048 FFN, roughly 60.8 M parameters of weight read *per layer*, 16 layers deep. Attention at kv_seq=2048 reads ~4.2 MB of KV cache by comparison. Decode at batch 1 is weight-bandwidth-bound. The smaller attention's share of a step, the less a faster kernel can save.

**Cause 2 — the kernel's layout requirement adds a copy the baseline does not pay.** The KV cache is stored `(kv_seq, n_kv_heads, head_dim)` (`engine/cache.py:28`); the kernel requires `(n_kv_heads, kv_seq, head_dim)` (`kernels/attention_decode.cu:31`). So `engine/components_gpu.py:182-183` calls `.transpose(0,1).contiguous()` on the **full K and V cache, every layer, every decode step** — roughly 67 MB of copy traffic per token at kv_seq=2048, and up to about 6 MB at the lengths measured here. The PyTorch path skips this copy but makes a different one, when it expands the KV heads.

The split between the two causes has **not** been measured; isolating it would require storing the cache in kernel layout. The fix for cause 2 is cheap (store transposed, or teach the kernel a stride) and is the natural next step if this were pursued.

---

## Benchmark 4 — Quantization (memory and quality)

**Question:** how much weight memory does int8/int4 save, and what does it cost in quality?

| Mode | Weight memory | Δ memory | WikiText-2 ppl | Δ ppl | Decode tok/s |
|------|--------------|----------|-----------|-------------|-------------|
| fp16 | 2357.1 MB | — | 14.3695 | — | ~79 |
| **int8** (per-channel) | 1429.8 MB | **−39%** | 14.4134 | **+0.044** | ~45 |
| int4 (group-128) | 979.6 MB | −58% | 18.8194 | +4.450 | ~22 |

Perplexity measured on the **WikiText-2 raw test split**, sliding window 512 / stride 256, first 100,000 tokens, A100, transformers 5.10.2 / torch 2.12.0+cu130. Artifact: `bench/results/perplexity.csv`.

I have no published figure for this model under the same protocol, so 14.37 is a baseline for the quantized modes and not an external check on the forward pass. That check is the comparison with HuggingFace under [correctness gates](#correctness-gates-measured-before-any-speed-number).

**All three values replicated bit-identically on a second, different A100 node** (`-31-0` and `-11-0`; both runs are in `perplexity.csv`). Perplexity is a deterministic function of the weights and the eval protocol, so this is the expected result — but it confirms there is no hidden nondeterminism in the forward pass, and it is the one number here that node contention cannot move.

### Memory — verified independently

These recompute exactly from `weights/config.json` (hidden 2048, 16 layers, FFN 8192, vocab 128256, `tie_word_embeddings: true`):

- Quantized linears — the 7 per-layer projections only (`engine/loader.py:111-119`): **973 M params**
- Embedding, tied to `lm_head` (`engine/loader.py:99-100`), deliberately left fp16: **262.7 M params**
- fp16: (973 + 262.7) M × 2 B = **2357 MB** ✓
- int8: 973 M × 1 B + 262.7 M × 2 B = **1429 MB** ✓ (−39.3%)
- int4-g128, including fp16 group scales: **980 MB** ✓ (−58%)

Measured rather than assumed: `bench/harness.py:54-66` sums actual stored bytes and de-duplicates the tied `lm_head`/`embed_tokens` alias by `id()`. Without that de-duplication fp16 would be overstated by 525 MB and the compression ratio would look better than it is.

**Why not the naive 2×/4×?** The 128k-vocab embedding stays fp16 and is 525 MB of the int8 total — disproportionately large for a 1B model. The *quantized linears themselves* drop exactly 2× and 4×. On a 7B+ model the linears dominate and the reduction approaches the theoretical limit.

### Throughput drops, and that is expected

int8 and int4 are **slower**, not faster (~79 → ~45 → ~22 tok/s). Weights are dequantized on the fly (`engine/components_gpu.py:22-24`): reconstruct the fp16 tile, then GEMM — and int4 also unpacks nibbles. The win in this phase is **memory, not speed**. Recovering the speed requires a fused int8/int4 GEMM that multiplies directly in low precision; deliberately out of scope. The quantization *math* is what was validated here.

### The earlier synthetic-text measurement, and what changed

An earlier run measured perplexity on `bench/computing_history.txt` — ~450 words of original prose, single window, no stride — in a file then misnamed `wikitext_sample.txt`. It gave fp16 16.28 / int8 16.42 / int4 22.23, i.e. **+0.14** and **+5.95**.

Both measurements agree on every conclusion: int8 is near-free, int4-g128 is unusable at 1B. But two things moved, and the direction of one is worth recording because it contradicts the reasoning used to justify the rerun:

- **The absolute perplexity fell** (16.28 → 14.37). WikiText-2 is *more* predictable for this model than the synthetic paragraph — encyclopedic prose is closer to its training distribution.
- **The int8 penalty shrank by 3×** (+0.14 → +0.044). The prediction going in was that smooth, low-entropy synthetic text would *understate* quantization damage, since quantization noise is least likely to flip a token the model is already confident about. The opposite happened: the real corpus shows *less* damage. The synthetic number was pessimistic, not optimistic — most likely because a ~600-token sample gives a noisy delta, not because of any property of the text.

The lesson is about sample size rather than text difficulty. Quote **+0.04 on WikiText-2**, and treat the earlier number as superseded.

### Reproduce

```bash
pip install -e '.[bench]'
python scripts/fetch_wikitext2.py                       # login node — compute nodes may lack internet
for m in fp16 int8 int4; do
  python -m bench.perplexity --mode $m --text bench/wikitext2_test.txt \
      --window 512 --stride 256 --max-tokens 100000
done                                                    # -> bench/results/perplexity.csv
```

### Why int4 fails at 1B and int8 does not

Three compounding effects. **Levels:** int8 symmetric gives 255 levels, int4 gives 15 — about 17× coarser. **Outliers:** both use symmetric absmax scaling, so one large weight sets the scale for its whole row or group; with 7 positive levels a single outlier can push most of a group into 1–2 levels, while int8 has levels to spare. **Model size:** a 1B model has far less redundancy than a 70B, so per-weight error propagates instead of averaging out. This is why int4 is routine at 70B and destructive here. A finer group size (32) would narrow the gap at ~12% scale overhead instead of ~3%; untested.

---

## Correctness gates (measured before any speed number)

Every optimization was validated against a correct reference *before* it was timed.

| Check | Result |
|-------|--------|
| CPU path: final logits vs fp32 HuggingFace oracle (2 prompts, all positions) | **max-abs diff < 1e-3** |
| Argmax vs oracle, every position | **exact match, zero mismatches** |
| CPU path: 32 greedy tokens vs HF `generate(do_sample=False)` | **bit-identical** |
| KV-cache generation vs no-cache generation | **identical tokens** |
| CUDA kernel vs torch reference, 100 random inputs, kv_seq 1–512 | **max-abs diff < 1e-3, all versions** |
| CUDA kernel end-to-end, on vs off, real weights | **identical greedy tokens** |
| GQA routing (constructed inputs, distinct value per KV head) | **each query head reads head // 4** |
| int8 model first-token argmax vs fp16 | **match** |

The HuggingFace comparisons in this table ran on the CPU fp32 path, while the speed numbers come from the GPU fp16 path. `tests/test_gpu_oracle.py` was added later to close that gap: it requires the first 16 greedy GPU tokens to match the fp32 HuggingFace output. Its run log is not committed here.

Tolerances are max-absolute, not mean. GPU-vs-CPU component tests use `atol=1e-2`, which is appropriate for fp16 — its relative epsilon is ~1e-3, so on activations of magnitude ~10 the representational error alone is ~1e-2. The sensitive operations deliberately do not run in fp16: RMSNorm computes in fp32 (`engine/components_gpu.py:28-31`), attention scores are fp32 before softmax (`:198`), RoPE tables are fp32, and the CUDA kernel accumulates in fp32 with fp16 only at the boundaries.

```bash
python3 tests/oracle.py                        # regenerate HF fixtures
pytest -m "not slow"                           # fast CPU tests
pytest tests/test_attention_kernel.py -v       # kernel correctness (needs CUDA)
pytest -m slow -v                              # end-to-end identity, real weights
```

---

## Known gaps

Stated here rather than discovered by a reader.

1. **`bench/harness.py` reports host RSS as `peak_mem_mb` while `bench/baseline_hf.py` reports `torch.cuda.max_memory_allocated()`** — same column name, different quantity. Do not compare those two rows. The weight-memory figures in Benchmark 4 are a separate, reliable measurement.
2. **Everything here is batch 1.** There is no batch dimension in the tensors, the KV cache, the causal mask, or the CUDA kernel. No claim in this document describes behaviour under concurrent load.
3. **The kernel end-to-end split is unmeasured.** Benchmark 3 names two causes for the ~4% gain but does not quantify their relative contribution.
