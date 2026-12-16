# LLM Inference Engine

[![CI](https://github.com/ashwinvijayakumar24/llm_inference_engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/llm_inference_engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An inference engine for Llama 3.2 1B Instruct, written from scratch to learn what
happens inside `model.generate()`. I wrote the forward pass, KV cache, sampling,
int8/int4 weight quantization, and a CUDA kernel for the attention step in decode.
PyTorch supplies the tensors and matrix multiplies, and Hugging Face supplies the
tokenizer.

It runs one request at a time. My
[LLM serving layer](https://github.com/ashwinvijayakumar24/llm_serving_layer) builds
on it, using this repo as a submodule and adding batching, a paged KV cache, and
multi-GPU serving.

## Results

Measured on NVIDIA A100 GPUs with one request at a time. [BENCHMARKS.md](BENCHMARKS.md)
has the method and commands, and the raw output is in [bench/results](bench/results).

| What I measured | Result |
|---|---|
| Decode speed, fp16 | 79 tokens/s, within 6% of Hugging Face Transformers (84). llama.cpp reaches about 390. |
| Correctness against Hugging Face, CPU path | Logits within 1e-3, and the same 32 greedy tokens |
| CUDA attention kernel | Within 3% of PyTorch's SDPA (its built-in attention) at 512 to 2,048 cached tokens. At 128 tokens it takes 63% longer. |
| Same kernel in full generation | About 4% more tokens/s than this engine's own PyTorch attention (59.6 to 62.0) |
| int8 weights | 39% less weight memory, +0.04 perplexity, but decode drops from 79 to 45 tokens/s |
| int4 weights | 58% less weight memory, but +4.45 perplexity and 22 tokens/s |

The 59.6 and 79 tokens/s figures are the same fp16 code on two different cluster
nodes, so I only compare runs from the same node.

### The CUDA kernel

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

### Why quantization is slower here

Weights are stored as int8 or int4, then converted back to fp16 before every matrix
multiply. That saves memory and costs time. Getting the speed back would need a
matrix multiply that works on the small integers directly. The embedding table stays
in fp16, which is why int8 saves 39% and not 50%.

## How it works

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
| [`kernels`](kernels) | CUDA kernels and their Python bindings |
| [`bench`](bench) | Benchmark scripts and raw results |
| [`tests`](tests) | Checks against Hugging Face, the NumPy model and a reference kernel |

## Run it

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

CI runs the 63 tests that need neither a GPU nor weights. They cover sampling, the
KV cache, quantization, the batching interface and the benchmark timer. The rest are
skipped there: comparisons with Hugging Face need the weights, and the kernel tests
need an NVIDIA GPU. To run them, create the reference outputs with
`python tests/oracle.py`, then run `pytest`.

## Limits

- One request at a time. The HTTP server has no queue and no batching.
- It supports Llama 3.2 1B only, and I have not tested other models.
- The CUDA kernel handles single-request decode only. The serving layer does not use it.
- The kernel needs the KV cache in a different layout, so the engine copies the
  cache for every layer and token. I have not measured how much that costs.

## More detail

- [BENCHMARKS.md](BENCHMARKS.md): every number, how it was measured, and known gaps.
- [docs/BUILD_LOG.md](docs/BUILD_LOG.md): notes from each phase, including the bugs.

## License

[MIT](LICENSE). Model weights are not included and fall under Meta's Llama 3.2 license.
