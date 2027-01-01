# LLM Inference Engine

[![CI](https://github.com/ashwinvijayakumar24/llm_inference_engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/llm_inference_engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

An inference engine for Llama 3.2 1B Instruct, written from scratch to learn what
happens inside `model.generate()`. I wrote the forward pass, KV cache, sampling,
int8/int4 weight quantization, and the attention step of decode three ways: as a
CUDA kernel, as a Triton kernel, and through `torch.compile`. PyTorch supplies the
tensors and matrix multiplies, and Hugging Face supplies the tokenizer.

It runs one request at a time. My
[LLM serving layer](https://github.com/ashwinvijayakumar24/llm_serving_layer) builds
on it, using this repo as a submodule and adding batching, a paged KV cache, and
multi-GPU serving.

**Short on time?** Read the [results](#results), then [the bugs](#bugs-worth-reading-about).
**Want the full story?** Read [BENCHMARKS.md](BENCHMARKS.md) and the
[Triton findings log](docs/triton/FINDINGS.md).

## Results

Each row links to its evidence. Measured on NVIDIA A100 GPUs with one request at a
time, except the Triton and `torch.compile` rows, which ran on H200, H100, A100 and
L40S GPUs. The raw output is in [bench/results](bench/results).

| What I built | What it did | Evidence |
|---|---|---|
| From-scratch forward pass | Logits within 1e-3 of Hugging Face on the CPU path, and the same 32 greedy tokens | [gates](BENCHMARKS.md#correctness-gates-measured-before-any-speed-number) |
| fp16 GPU decode | 79 tokens/s, within 6% of Hugging Face Transformers (84). llama.cpp reaches about 390 | [B1](BENCHMARKS.md#benchmark-1--engine-vs-baselines-decode-throughput-fp16) |
| CUDA attention kernel | Within 3% of PyTorch's SDPA (its built-in attention) at 512 to 2,048 cached tokens. At 128 tokens it takes 63% longer | [B2](BENCHMARKS.md#benchmark-2--custom-cuda-decode-attention-kernel-latency) |
| Same kernel in full generation | About 4% more tokens/s than this engine's own PyTorch attention (59.6 to 62.0) | [B3](BENCHMARKS.md#benchmark-3--kernel-end-to-end-amdahl) |
| Triton attention kernel | At the GPU's memory-bandwidth ceiling on all four GPUs. Against PyTorch SDPA at batch 64: 1.7× faster on an A100, 1.5× on an H200, 1.1× on an H100, level on an L40S | [B5](BENCHMARKS.md#benchmark-5--triton-decode-attention-and-what-limits-it) |
| `torch.compile` on the decode step | 9.5 → 2.7 ms on an H200, and 1.5 ms with CUDA graphs. Opt-in path; same times and same top token with the real checkpoint | [B6](BENCHMARKS.md#benchmark-6--torchcompile-on-the-decode-step) |
| int8 weights | 39% less weight memory, +0.04 perplexity, but decode drops from 79 to 45 tokens/s | [B4](BENCHMARKS.md#benchmark-4--quantization-memory-and-quality) |
| int4 weights | 58% less weight memory, but +4.45 perplexity and 22 tokens/s | [B4](BENCHMARKS.md#benchmark-4--quantization-memory-and-quality) |

The 59.6 and 79 tokens/s figures are the same fp16 code on two different cluster
nodes, so I only compare runs from the same node.

### The CUDA kernel: the gain came from launching more blocks

Decode attention compares one new token against everything in the KV cache. I wrote
the kernel three times, and checked each version against a PyTorch reference on 100
random inputs before timing it.

| Cached tokens | v1: one thread per head | v2: one block per head | v3: cache split across blocks | PyTorch SDPA |
|---:|---:|---:|---:|---:|
| 128 | 726 µs | 176 µs | 300 µs | 184 µs |
| 512 | 1,569 µs | 365 µs | 189 µs | 185 µs |
| 1,024 | 3,120 µs | 714 µs | 189 µs | 185 µs |
| 2,048 | 6,225 µs | 1,412 µs | 191 µs | 189 µs |

v2 launches only 32 blocks, so most of the GPU sits idle and time grows with the
cache. v3 splits the cache into chunks, processes them in parallel, and merges the
partial softmax results exactly. That gain came from launching more blocks, not from
a faster inner loop.

v3 is still slightly slower than SDPA from 512 tokens up, and I have not explained
the slow result at 128. v1 is a deliberately serial starting point, so the speedup
over it says little.

### The Triton kernel: what limits it depends on the GPU

I rewrote the kernel in Triton (the Python GPU-kernel language) with a batch
dimension, then a second version that reads the cache through a page table, the
layout a serving layer uses. Both are checked against the same PyTorch reference
and against the CUDA kernel.

The interesting result is about what limits the kernel. Its arithmetic is light
compared with the memory it reads, so I predicted that how the arithmetic is written
would not matter. On an L40S that held: every reasonable version runs at the speed
the memory can deliver. On an H200, whose memory is six times faster, it did not. A
hand-written fp32 product ran 7.5× slower than the same product on tensor cores
(`tl.dot` on fp16), because it needs 250 registers per thread and the GPU can then
run only an eighth of its threads.

| Batch 64, 32,768 cached tokens | H200 | H100 | A100 | L40S |
|---|---:|---:|---:|---:|
| Triton, hand-written fp32 product | 7,596 µs | 7,595 µs | 13,252 µs | 8,409 µs |
| Triton, `tl.dot` fp16 | 1,007 µs | 1,353 µs | 2,485 µs | 5,656 µs |
| Triton, paged, `tl.dot` fp16 | 1,054 µs | 1,360 µs | 2,573 µs | 6,048 µs |
| PyTorch SDPA | 1,545 µs | 1,489 µs | 4,145 µs | 5,762 µs |
| FlashInfer, paged | 1,827 µs | 1,943 µs | 3,012 µs | 6,365 µs |

The hand-written product takes the same time on the H200 and the H100, which share a
processor design and differ in memory. The tensor-core version does not, because it is
limited by memory.

For one short sequence the Triton kernel is 1.6 to 1.9× slower than PyTorch and
FlashInfer, because launching a Triton kernel from Python costs more.

Splitting the cache across more programs, the idea that made the CUDA v3 kernel
fast, helps only at small batches: up to 3.7× at batch 1, nothing by batch 16. It
stops helping once every GPU processor unit has a program or the memory is
saturated, whichever comes first. On short caches it costs time, so the kernel
no longer splits below 16,384 tokens.

### torch.compile: most of a decode step was launch overhead

One decode step launches about 890 small GPU kernels, and most of its 9.5 ms is the
gaps between them. `torch.compile` fuses them into about 160, and its
`reduce-overhead` mode replays the whole step as one CUDA graph. That needed a
rewritten step with fixed shapes, because the normal one would recompile on every
token. It is opt-in and measured with random weights; a repeat with the real
checkpoint on the H200 gave the same times and the same top token. CUDA graphs
helped 1.7× on the H200, about 1.3× on an A100 and only 6% on the L40S, where the
step is already close to the time needed just to read the weights.

| GPU | Eager | `torch.compile` | With CUDA graphs |
|---|---:|---:|---:|
| H200 | 9.5 ms | 2.7 ms | 1.5 ms |
| H100 | 9.6 ms | 2.9 ms | 1.7 ms |
| A100 (40GB) | 13.8 ms | 4.0 ms | 3.1 ms |
| L40S | 10.5 ms | 4.3 ms | 4.1 ms |

### Quantization: less memory, slower decode

Weights are stored as int8 or int4, then converted back to fp16 before every matrix
multiply. That saves memory and costs time. Getting the speed back would need a
matrix multiply that works on the small integers directly. The embedding table stays
in fp16, which is why int8 saves 39% and not 50%.

### What did not work

- **It is about 5× slower than llama.cpp**, which has fused kernels and matrix
  multiplies that work on quantized weights directly
  ([B1](BENCHMARKS.md#benchmark-1--engine-vs-baselines-decode-throughput-fp16)).
- **The CUDA kernel added only 4% to generation speed.** Attention is a small part
  of a decode step at these lengths, and the kernel needs a copy of the cache that
  the PyTorch path does not ([B3](BENCHMARKS.md#benchmark-3--kernel-end-to-end-amdahl)).
- **My main prediction for the Triton kernel was wrong on three GPUs of four.** I
  predicted that how the arithmetic is written would not matter, because the kernel
  reads far more than it computes. That held only on the GPU with the slowest memory
  ([predictions](docs/triton/FINDINGS.md#predictions-made-2026-12-25-before-any-run)).
- **Quantization made decode slower, not faster**: 45 tokens/s for int8 against 79
  for fp16 ([B4](BENCHMARKS.md#benchmark-4--quantization-memory-and-quality)).
- **The Triton kernel loses at one short sequence**, by 1.6 to 1.9× against PyTorch
  and FlashInfer, because of launch overhead
  ([B5](BENCHMARKS.md#benchmark-5--triton-decode-attention-and-what-limits-it)).
- **Two results are unexplained**: the CUDA kernel's slow time at 128 tokens, and
  why splitting still helps the hand-written Triton mode at batch 16 on an A100
  when it does not on the other three GPUs.

## Bugs worth reading about

- **A GPU that was thermally throttled.** Two of my first four H200 runs were 2.5
  to 4× slow, and I first reported the slow one as the result. A fixed read test in
  every benchmark cell, and a driver flag, showed the GPU had slowed itself down
  ([findings](docs/triton/FINDINGS.md#2026-12-26-the-slow-sweep-explained-thermal-throttling-confirmed-by-the-driver)).
- **A profiler that slowed everything after it.** My first `torch.compile` numbers
  were about 3 ms too high in every row, because `torch.profiler` had run earlier in
  the same process. Timing and profiling now run in separate processes
  ([findings](docs/triton/FINDINGS.md#2026-12-26-torchcompile-numbers-repeat-and-the-profiler-was-inflating-them)).
- **A rule that made short inputs slower.** The Triton kernel split every cache into
  slices, which adds a second kernel launch. Below 16,384 tokens that cost up to 25%
  and gained nothing. The benchmark could not see it, because it used the same rule
  ([findings](docs/triton/FINDINGS.md#2026-12-31-split-count-sweep-on-an-h200-and-the-split-rule-changed)).
- **An explanation that the next GPU contradicted.** I explained one A100 result,
  then the H100 run showed the explanation was not general. Both are recorded
  ([findings](docs/triton/FINDINGS.md#2026-12-31-split-count-sweep-on-an-h100-and-a-correction-to-the-a100-reading)).
- **A tokenizer call that returned two "tokens".** `apply_chat_template` returned a
  dictionary, and iterating over it gave its two keys instead of token ids
  ([build log](docs/BUILD_LOG.md#tokenization-bug-found-and-fixed)).

## Architecture

```mermaid
flowchart LR
    P[Prompt] --> T[Tokenizer]
    T --> F[Prefill<br/>all prompt tokens]
    F --> S[Sampler]
    S --> D[Decode step<br/>one token]
    D --> S
    F -. writes .-> C[(KV cache)]
    D <-. reads and writes .-> C
    S --> O[Streamed text]
```

Each of the 16 layers runs RMSNorm, grouped-query attention with rotary position
embeddings, and a SwiGLU feed-forward block. There are two versions of the model: a
NumPy fp32 version that is easy to check against Hugging Face, and a PyTorch fp16
version for the GPU.

| Path | Contents |
|---|---|
| [`engine/components.py`](engine/components.py), [`model.py`](engine/model.py) | NumPy reference model |
| [`engine/components_gpu.py`](engine/components_gpu.py), [`model_gpu.py`](engine/model_gpu.py) | PyTorch fp16 model |
| [`engine/quant.py`](engine/quant.py) | int8 per-channel and int4 group-wise quantization |
| [`engine/attention_backend.py`](engine/attention_backend.py) | Interface that lets the serving layer supply its own KV cache and attention |
| [`engine/cli.py`](engine/cli.py), [`server.py`](engine/server.py) | Command line and OpenAI-style HTTP server |
| [`engine/compile_utils.py`](engine/compile_utils.py) | Fixed-shape decode step for `torch.compile` (opt-in) |
| [`kernels`](kernels) | CUDA kernels and their Python bindings, and the Triton kernels |
| [`bench`](bench) | Benchmark scripts and raw results |
| [`scripts/cluster`](scripts/cluster) | Slurm job scripts for the GPU runs |
| [`tests`](tests) | Checks against Hugging Face, the NumPy model and a reference kernel |

**What is built here and what is not.** The forward pass, KV cache, sampler,
quantization, the CUDA and Triton kernels and the benchmark harness are in this
repo. Matrix multiplies come from PyTorch, the tokenizer and weight format from
Hugging Face, and [FlashInfer](https://github.com/flashinfer-ai/flashinfer) appears
only as a baseline in the Triton benchmark.

## Try it

The tests need no GPU or model weights:

```bash
git clone https://github.com/ashwinvijayakumar24/llm_inference_engine.git
cd llm_inference_engine
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" "transformers<5"
pytest -m "not slow" tests bench/test_harness.py
```

The command line and server need `transformers` 4.x. Version 5 changed what
`apply_chat_template` returns, and they fail with it.

To generate text, request access to
[Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct),
then download it:

```bash
hf auth login
hf download meta-llama/Llama-3.2-1B-Instruct --local-dir weights

llm-generate --prompt "Explain attention in one sentence." --max-tokens 80

uvicorn engine.server:app --port 8000
curl -N http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":40,"stream":true}'
```

Both commands use the NumPy model on the CPU. The GPU model is used from Python or
through the benchmark scripts:

```bash
python bench/harness.py --backend gpu                  # fp16
python bench/harness.py --backend gpu --quant int8
bash scripts/build_kernels.sh                          # needs CUDA 12 and CMake
python bench/harness.py --backend gpu --cuda-attn v3   # with the CUDA kernel
```

## Testing

CI runs the 246 tests that need neither a GPU nor weights. They cover sampling, the
KV cache, quantization, the batching interface, the benchmark timer, the fixed-shape
decode step, and plain-PyTorch copies of the Triton kernels' tile and page-table
logic. The rest are skipped there: comparisons with Hugging Face need the weights,
and the kernel tests need an NVIDIA GPU. To run them, create the reference outputs with
`python tests/oracle.py`, then run `pytest`.

## Limits

- One request at a time. The HTTP server has no queue and no batching.
- It supports Llama 3.2 1B only, and I have not tested other models.
- The CUDA kernel handles single-request decode only. The serving layer does not use it.
- The Triton kernels and the compiled decode step are measured on their own. The
  engine's default decode loop uses neither.
- The kernel needs the KV cache in a different layout, so the engine copies the
  cache for every layer and token. I have not measured how much that costs.

## Documentation

| Document | What it covers |
|---|---|
| [Benchmarks](BENCHMARKS.md) | Every number, how it was measured, the commands, and known gaps |
| [Triton findings log](docs/triton/FINDINGS.md) | The Triton and `torch.compile` study as it happened: eight predictions written before the runs, every run, and every mistake |
| [Build log](docs/BUILD_LOG.md) | Notes from each phase, including the bugs |

## License

[MIT](LICENSE). Model weights are not included and fall under Meta's Llama 3.2 license.
