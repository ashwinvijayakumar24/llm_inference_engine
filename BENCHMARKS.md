# Benchmarks

Every measured number in this project, with the methodology and the command that produces it.
Source of record for all figures quoted in `README.md`.

**Hardware:** NVIDIA A100 40GB on a shared Slurm GPU cluster, CUDA 12.9.1, fp16 unless stated. The one exception is node `-11-0`, which has an 80GB A100; it was used for the confirmation run in Benchmark 1 and the repeat perplexity run in Benchmark 4.
Correctness development on Apple M4 (CPU/NumPy); performance numbers for Benchmarks 1 to 4 on A100.

Benchmarks 5 and 6 are the exception: they ran on H200, H100, A100 (80GB) and L40S nodes of the same cluster, PyTorch 2.16.0 (CUDA 13.2 build), Triton 3.9.0, FlashInfer 0.7.8. Benchmark 6's A100 run landed on a 40GB A100, a slower-memory variant than the 80GB one used in Benchmark 5.

**Artifacts:** every figure below is backed by a committed file in `bench/results/` — CSV and JSON, stamped with hostname, GPU, and library versions. Result files from before 2027-01-01 record their commit under an older ID; `bench/results/COMMIT_MAP.txt` maps each one to the current ID. [`docs/BUILD_LOG.md`](docs/BUILD_LOG.md) is the per-phase build log with the original reasoning and the bugs hit along the way.

---

## Before reading the numbers

Two caveats that apply to everything below. They are here rather than in a footnote because they change how the numbers should be read.

**1. Cross-session absolute throughput is not comparable.** The same code ran at different speeds on different A100 nodes of the cluster, and I did not isolate why. The Phase 3 baselines (~79 tok/s) ran on node `-33-0`; the kernel off/on pair (59.5 → 62.0 tok/s) ran on `-31-0`. The node ID is in every result filename, so this is checkable rather than asserted. Only same-node comparisons are used, and each table marks which comparison it supports.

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

## Benchmark 5 — Triton decode attention, and what limits it

**Question:** rewritten in Triton, how fast is the decode-attention kernel against PyTorch, FlashInfer and the CUDA kernel above, and what limits each one?

Triton here is the Python GPU-kernel language (triton-lang), not the NVIDIA inference server. Two kernels: kernel A reads a padded K/V tensor for a batch; kernel B reads K/V through a page table, the layout a serving layer uses. Both use the same online softmax and split-and-combine as the CUDA v3 kernel, with one program serving all four query heads of a KV head so K and V are read once. Code: `kernels/attn_triton.py`, `kernels/attn_triton_paged.py`.

The kernel has three ways to compute its two matrix products: a hand-written fp32 broadcast multiply and sum ("manual"), `tl.dot` on fp16 tiles (tensor cores), and `tl.dot` in IEEE fp32.

### Large sizes: time and share of memory bandwidth

Median per-call latency in microseconds, 32 query heads / 8 KV heads / head_dim 64, full-length sequences. In brackets: bytes of K and V divided by the time, in GB/s. The bandwidth ceiling was measured on the same node in the same job with a 4 GiB read.

| GPU (read ceiling) | B | L | A manual | A fp16 dot | A fp32 dot | B fp16 dot (paged) | PyTorch SDPA, grouped | FlashInfer paged |
|---|---|---|---|---|---|---|---|---|
| H200 (4,470 GB/s) | 16 | 8,192 | 507 (529) | **74 (3,616)** | 248 (1,081) | 77 (3,505) | 86 (3,131) | 108 (2,484) |
| H200 | 64 | 32,768 | 7,596 (565) | **1,007 (4,265)** | 3,626 (1,185) | 1,054 (4,075) | 1,545 (2,781) | 1,827 (2,351) |
| H200 | 256 | 8,192 | 7,379 (582) | **1,012 (4,242)** | 3,609 (1,190) | 1,027 (4,182) | 1,546 (2,777) | 1,876 (2,289) |
| H100 (3,177 GB/s) | 16 | 8,192 | 507 (530) | 97 (2,767) | 246 (1,092) | 97 (2,756) | 96 (2,786) | 104 (2,570) |
| H100 | 64 | 32,768 | 7,595 (565) | 1,353 (3,174) | 3,605 (1,192) | 1,360 (3,158) | 1,489 (2,885) | 1,943 (2,210) |
| H100 | 256 | 8,192 | 7,321 (587) | 1,344 (3,195) | 3,606 (1,191) | 1,403 (3,062) | 1,573 (2,730) | 1,917 (2,241) |
| A100 (1,753 GB/s) | 16 | 8,192 | 1,046 (257) | 172 (1,560) | 514 (522) | 178 (1,507) | 183 (1,464) | 198 (1,358) |
| A100 | 64 | 32,768 | 13,252 (324) | 2,485 (1,728) | 6,846 (627) | 2,573 (1,669) | 4,145 (1,036) | 3,012 (1,426) |
| A100 | 256 | 8,192 | 12,355 (348) | 2,402 (1,788) | 6,328 (679) | 2,487 (1,727) | 4,020 (1,068) | 2,928 (1,467) |
| L40S (757 GB/s) | 16 | 8,192 | 558 (481) | 366 (734) | 371 (724) | 372 (722) | 368 (730) | 421 (638) |
| L40S | 64 | 32,768 | 8,409 (511) | 5,656 (759) | 5,675 (757) | 6,048 (710) | 5,762 (745) | 6,365 (675) |
| L40S | 256 | 8,192 | 7,854 (547) | 5,665 (758) | 5,708 (752) | 6,091 (705) | 5,874 (731) | 6,368 (674) |

**On the H200 the fp16 `tl.dot` mode reaches the memory ceiling and is 1.5 times faster than grouped SDPA and 1.8 times faster than FlashInfer's paged decode at these sizes.** The manual mode is 7.5 times slower than the fp16 mode.

**On the H100 the fp16 mode is also at the ceiling, with a smaller lead**: 1.1 times over grouped SDPA and 1.4 times over FlashInfer's paged decode, because slower memory brings the baselines closer to the ceiling. The manual and fp32 `tl.dot` modes take the same time on the H100 as on the H200 to within 1% (7,595 against 7,596 µs; 3,605 against 3,626 µs). Those two GPUs share a processor design and differ in memory, so a compute-bound mode cannot tell them apart.

**On the A100 the fp16 mode is at the ceiling too.** At batch 64 and above it is 1.7 times faster than grouped SDPA and 1.2 times faster than FlashInfer's paged decode; at batch 16 the three are within 20%. The manual mode is 5.3 times slower than the fp16 mode.

**On the L40S almost everything ties at the memory ceiling.** The fp16 mode is within 2% of grouped SDPA and about 12% faster than FlashInfer's paged decode. Only the manual mode falls behind, by 1.5 times.

**The paged kernel costs 1 to 7%** against the contiguous one in fp16 mode.

### Small sizes: the Triton kernel loses

Batch 1, H200, microseconds:

| L | A fp16 dot | PyTorch SDPA, grouped | FlashInfer paged | CUDA v3 (no alloc, no sync) |
|---|---|---|---|---|
| 128 | 50 | 29 | 25 | 70 |
| 2,048 | 67 | 34 | 28 | 136 |
| 8,192 | 67 | 78 | 30 | 268 |
| 32,768 | 67 | 285 | 34 | 1,906 |
| 131,072 | 74 | 1,114 | 105 | 7,525 |

**Up to 2,048 tokens at batch 1, every Triton arm is about twice as slow as PyTorch and FlashInfer.** The time does not change with L, so it is launch overhead: about 38 µs on the host for one Triton kernel and 55 µs when the combine kernel is also launched, against about 20 µs for a PyTorch operator or a FlashInfer call. FlashInfer's paged decode is the fastest arm at batch 1 up to 32,768 tokens.

The CUDA v3 kernel from Benchmark 2 is 100 times slower than the fp16 Triton mode at 131,072 tokens. It handles one token per loop step with a thread barrier each time.

**Part of that small-size gap was a wrong split rule, since fixed.** The table above was measured while the wrapper split short contexts into 8 to 16 slices, which adds the combine launch and gains nothing. With one split the fp16 mode takes 54 µs at 2,048 tokens and 59 µs at 8,192 on the H200, not 67. The wrapper now uses one split below 16,384 tokens in fp16 mode. PyTorch and FlashInfer are still faster at these sizes.

### When splitting the context helps

A separate sweep forces 1, 2, 4, 8 and 16 splits at fixed sizes (`bench/bench_splits.py`). Gain of the best split count over one split, 32,768 tokens:

| GPU (SMs) | Mode | B = 1 | B = 4 | B = 8 | B = 16 |
|---|---|---|---|---|---|
| H200 (132) | fp16 | 3.4× | 3.1× | 1.7× | 1.08× |
| H200 | manual | 14.8× | 4.1× | 2.1× | 1.07× |
| H100 (132) | fp16 | 2.4× | 2.1× | 1.2× | none |
| H100 | manual | 14.6× | 4.1× | 2.0× | 1.04× |
| A100 40GB (108) | fp16 | 3.7× | 1.5× | 1.05× | 1.06× |
| A100 40GB | manual | 8.7× | 3.4× | 1.7× | 1.65× |
| L40S (142) | fp16 | 2.6× | none | none | none |
| L40S | manual | 15.1× | 4.2× | 2.1× | 1.17× |

**Splitting helps until one program per SM (streaming multiprocessor) or until memory is saturated, whichever comes first.** Each sequence launches 8 programs per split, so the SMs fill at about B = 16. On the H100 and H200 that is where the gain ends in both modes. In fp16 mode on slower memory the gain ends sooner: two sequences already move K and V at 706 GB/s on the L40S, whose ceiling is 757. I had predicted the SM threshold alone; it holds only where the kernel is compute-bound. One result is unexplained: the manual mode on the A100 still gains 1.65 times at B = 16.

In fp16 mode, splitting a context shorter than 16,384 tokens costs 11 to 23 µs on every GPU, because the combine step is a second kernel launch. At 16,384 tokens it wins by 1.6 to 1.8 times on the H200 up to B = 8.

Files: `bench/results/triton_attn/splits/` (one CSV and JSON per GPU; `20270101_014103_..._h200.csv` is the run that checks the changed rule).

### What limits each mode

I predicted, before any run, that the three product modes would tie within 10% because the kernel's arithmetic intensity (4 operations per byte) is far below every GPU's ridge point. **That prediction was right on the L40S and wrong on the A100, H100 and H200.**

The manual mode moves K and V at about 510 GB/s on the L40S and 565 GB/s on both the H100 and the H200. Memory gets four and then six times faster and the manual mode does not speed up, which is the signature of a compute limit. The fp16 mode moves it at 759, 3,174 and 4,265 GB/s: the ceiling each time. On the A100, an older processor, the manual mode reaches 324 GB/s and the fp16 mode 1,728 against a ceiling of 1,753. The manual mode's rate follows the processor; the fp16 mode's rate follows the memory. Nsight Compute on the H200 (B=16, L=8,192, one launch) shows why:

| | Manual fp32 | `tl.dot` fp32 | `tl.dot` fp16 |
|---|---|---|---|
| DRAM throughput, share of peak | 9.3% | 21.5% | 73.4% |
| Registers per thread | 250 | 166 | 62 |
| Theoretical occupancy | 12.5% | 18.75% | 50% |

The broadcast product holds a 4 × 64 × 64 fp32 tile in registers: 250 per thread, close to the limit of 255, so each SM runs an eighth of the threads it could. The roofline model compares a kernel against the GPU's peak arithmetic rate; it does not say the compiled code reaches that rate. On the L40S memory is slow enough that even this arithmetic nearly keeps up. On the H200 it does not.

### Methodology

- CUDA event pairs around each call, 50 warmup calls, 200 timed, **median**; three trials interleaved across implementations; the table shows the median of the three.
- Every implementation's output is compared with a PyTorch reference in the same run; the largest difference in any cell was 3.1e-5.
- Triton arms are autotuned per shape (12 candidate configurations), with one tuner per (batch, length, splits), since Triton's autotune key cannot see batch size or length.
- Fair-baseline changes: the CUDA v3 arm uses a new entry point with preallocated scratch and no synchronize; SDPA is timed both with K/V expanded to 32 heads and with Q grouped as `[B, 8, 4, 64]` (the table shows grouped). `flashinfer.single_decode_with_kv_cache` allocates a 32 MiB scratch tensor per call and is not shown here for that reason; its numbers are in the files.
- "GB/s of K and V" exceeds the ceiling in some mid-size cells. Those fit in the GPU's cache when the same inputs are reused, so the figure is not DRAM traffic there.
- **Thermal throttling.** Two of four H200 sweeps ran 2.5 to 4 times slow at large sizes with the driver reporting software thermal slowdown at 86 to 90 °C. Throttling slowed the baselines more than the Triton kernel and would have shown a false 2.5 times lead. The harness records temperature, clocks and throttle flags before every cell and measures the ceiling again at the end; only runs with no thermal flag are quoted. The two clean H200 sweeps agree within 1% on large cells. The throttled files are kept and named in `docs/triton/FINDINGS.md`.

### Reproduce

```bash
bash scripts/cluster/setup_env.sh                    # environment: torch 2.16, triton 3.9, flashinfer 0.7.8
sbatch scripts/cluster/bench.sbatch                  # build, tests, then the sweep
sbatch scripts/cluster/ncu_attn.sbatch               # hardware counters for the three modes
```

Files: `bench/results/triton_attn/20261226_025153_atl1-1-02-012-23-0_h200.csv` (H200, clean), `20261226_022011_..._h200.csv` (H200, clean, repeat), `20261228_082335_atl1-1-03-008-27-0_hbm3.csv` (H100), `20261230_151702_atl1-1-01-002-18-0_pcie.csv` (A100), `20261226_031435_atl1-1-03-004-29-0_l40s.csv` (L40S), `bench/results/triton_attn/ncu/` (counters). The full record, including eight predictions written before the runs and which were wrong, is [`docs/triton/FINDINGS.md`](docs/triton/FINDINGS.md).

---

## Benchmark 6 — torch.compile on the decode step

**Question:** one decode step takes about 12.6 ms on an A100 (Benchmark 1), but reading the 2.4 GB of weights once at the A100's vendor bandwidth would take about 1.5 ms. How much of that gap does `torch.compile` close, and what does it fuse?

**The table uses random weights**, not the Llama 3.2 1B checkpoint, at the same shapes. A repeat on the H200 with the real checkpoint gave the same times (9.4 to 9.5, 2.6 to 2.8 and 1.50 to 1.66 ms), the same top token as eager in every cell, and logits within 0.04 of eager over 16 consecutive steps (`bench/results/compile/20270101_010145_atl1-1-02-012-2-0_h200.json`). Nothing here measures output quality over a long generation. Batch 1, median milliseconds per decode step, timed with CUDA events at the device boundary (the copy of the logits to the host is not included, and the GPUs differ, so these are not comparable with the 12.6 ms in Benchmark 1).

| GPU | Context | Eager | Static step, not compiled | `torch.compile` | `torch.compile`, `reduce-overhead` |
|---|---|---|---|---|---|
| H200 | 16 | 9.4 | 9.2 | 2.62 | **1.51** |
| H200 | 512 | 9.5 | 9.4 | 2.82 | **1.55** |
| H200 | 2,048 | 9.5 | 9.0 | 2.73 | **1.67** |
| H100 | 16 | 9.5 | 9.3 | 2.67 | **1.70** |
| H100 | 512 | 9.6 | 9.5 | 2.90 | **1.74** |
| H100 | 2,048 | 9.6 | 9.2 | 2.80 | **1.87** |
| A100 (40GB) | 16 | 13.9 | 13.4 | 3.70 | **2.95** |
| A100 (40GB) | 512 | 13.8 | 13.3 | 4.02 | **3.07** |
| A100 (40GB) | 2,048 | 13.8 | 13.2 | 3.97 | **3.34** |
| L40S | 16 | 10.4 | 10.0 | 4.30 | **4.04** |
| L40S | 512 | 10.5 | 10.2 | 4.37 | **4.12** |
| L40S | 2,048 | 10.5 | 10.1 | 4.47 | **4.23** |

GPU kernels launched per step: 891 eager, 161 compiled (H200 and H100); 891 and 145 (A100); 875 and 145 (L40S). Under `reduce-overhead` the whole step is one CUDA graph launch. Zero recompiles and zero graph breaks across 16 steps with the position advancing.

**Compiling is worth 3.4 times on the H200, 3.3 times on the H100, 3.5 times on the A100 and 2.4 times on the L40S. CUDA graphs add 1.7 times on the H200, 1.6 times on the H100, about 1.3 times on the A100 and only 6% on the L40S.** A step reads about 2.4 GB of weights, which at the measured read ceilings takes about 0.54 ms on the H200, 0.76 ms on the H100 and 3.1 ms on the L40S. On the L40S the compiled step is already within 1.4 times of that floor, so there is little launch overhead left to remove. On the H200 and H100 the floor is far below and overhead is still most of the step. The A100 falls in between: the 40GB card's measured read ceiling is 1,483 GB/s, so its floor is about 1.6 ms and the 3.0 ms step is about twice its floor.

Eager takes about the same time on the H200, H100 and L40S although their memory speeds differ six-fold: it is waiting on the CPU. On the A100 node eager is slower (13.8 ms), most likely because that older node has a slower host CPU; the CPU model was not recorded. That agrees with the 12.6 ms of Benchmark 1, also measured on an A100 node.

### What had to change to compile it

The engine's own step slices the KV cache by a Python integer that grows every token. The compiler guards on that value and would recompile on every step. The compiled step (`engine/compile_utils.py`) therefore uses a fixed-size cache with a mask, takes the position as a tensor, and keeps weights and cache as module buffers so CUDA graphs neither copy them nor refuse the in-place cache writes. The "static step, not compiled" column is that rewritten step without compilation: it is no faster than eager, so the gain comes from compiling, not from the rewrite. The engine's default path is unchanged; the compiled step is opt-in.

### Methodology

- 50 warmup steps, 200 timed, three trials, median. Compile time (12 to 19 s cold, about 1.3 to 4 s with warm on-disk caches) is recorded separately and not included.
- Logits against eager: largest difference 0.019 on logits up to about 3.8, same top token in every row.
- **Timing and profiling run in separate processes.** Once `torch.profiler` has run in a process, every later eager step in it is about 3 ms slower (9.4 against 12.6 ms). An earlier version of this benchmark profiled inside the timing process and overstated the speedup; those files are kept and are superseded by the ones below.
- Every row records GPU temperature and throttle flags; no row quoted here has a thermal flag.

### Reproduce

```bash
sbatch scripts/cluster/compile_bench.sbatch          # random weights; timings, then kernel counts in a second process
```

Files: `bench/results/compile/20261226_034216_atl1-1-03-018-14-0_h200.json`, `20261226_034321_atl1-1-02-014-9-0_h200.json` (H200, two nodes, agree within 1.5%), `20261228_082529_atl1-1-03-008-27-0_hbm3.json` (H100), `20261231_050643_atl1-1-02-018-25-0_a100-pcie-40gb.json` (A100 40GB), `20261226_033938_atl1-1-01-004-33-0_l40s.json` (L40S), and `bench/results/compile/profiled/` for the kernel counts.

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
| Triton kernels (contiguous and paged) vs torch reference, 100 random inputs, every split count and autotune configuration | **max-abs diff < 1e-3** on H200, H100, A100, L40S |
| Triton kernel, any split count vs one split | **max-abs diff < 1e-5** |
| Compiled decode step vs eager, real weights, 16 consecutive steps | **same top token, logits within 0.04** |

The HuggingFace comparisons in this table ran on the CPU fp32 path, while the speed numbers come from the GPU fp16 path. `tests/test_gpu_oracle.py` was added later to close that gap: it requires the first 16 greedy GPU tokens to match the fp32 HuggingFace output. Its run log is not committed here.

Tolerances are max-absolute, not mean. GPU-vs-CPU component tests use `atol=1e-2`, which is appropriate for fp16 — its relative epsilon is ~1e-3, so on activations of magnitude ~10 the representational error alone is ~1e-2. The sensitive operations deliberately do not run in fp16: RMSNorm computes in fp32 (`engine/components_gpu.py:28-31`), attention scores are fp32 before softmax (`:198`), RoPE tables are fp32, and the CUDA kernel accumulates in fp32 with fp16 only at the boundaries.

```bash
python3 tests/oracle.py                        # regenerate HF fixtures
pytest -m "not slow"                           # fast CPU tests
pytest tests/test_attention_kernel.py -v       # kernel correctness (needs CUDA)
pytest tests/test_attention_triton.py tests/test_attention_triton_paged.py -v   # Triton kernels (needs CUDA and Triton)
pytest -m slow -v                              # end-to-end identity, real weights
```

---

## Known gaps

Stated here rather than discovered by a reader.

1. **`bench/harness.py` reports host RSS as `peak_mem_mb` while `bench/baseline_hf.py` reports `torch.cuda.max_memory_allocated()`** — same column name, different quantity. Do not compare those two rows. The weight-memory figures in Benchmark 4 are a separate, reliable measurement.
2. **Everything in Benchmarks 1 to 4 is batch 1.** There is no batch dimension in the engine's tensors, the KV cache, the causal mask, or the CUDA kernel. The Triton kernels in Benchmark 5 are batched, but they are measured standalone. No claim in this document describes behaviour under concurrent load.
3. **The kernel end-to-end split is unmeasured.** Benchmark 3 names two causes for the ~4% gain but does not quantify their relative contribution.
4. **Benchmark 6's table uses random weights**; the real checkpoint was run on the H200 only, for one decode step and 16 following steps, not a long generation. Its A100 row is from a 40GB card, not the 80GB card of Benchmark 5. The Triton kernels are not wired into the engine's decode loop; they are measured as standalone kernels.
