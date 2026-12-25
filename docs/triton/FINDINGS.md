# Triton decode-attention study: findings log

This is the running record of the Triton kernel study: what was predicted, what was run, what
broke, and every number measured. Entries are appended in date order and are not rewritten
afterwards. A prediction that turns out wrong stays here, marked wrong.

**Current status (2026-12-25): no GPU code in this study has been run yet.** The Georgia Tech
cluster was unreachable when the code was written, so the Triton kernel, the new CUDA entry
points and the cluster scripts are unexecuted. Only the CPU emulation of the algorithm has run
(49 tests pass).

## What is being built

| Piece | File | State |
|---|---|---|
| Triton kernel A (batched, contiguous, padded) | `kernels/attn_triton.py` | written, not run |
| CPU emulation of the same algorithm | `kernels/attn_tile_emulation.py` | 49 tests pass on CPU |
| Fair CUDA baseline (no sync, no per-call malloc) | `kernels/bindings.cpp` | written, not compiled |
| GPU tests | `tests/test_attention_triton.py` | written, not run |
| Cluster scripts | `scripts/pace/`, `scripts/dev_sync.sh` | written, not run |

## Facts checked against sources before writing code (2026-12-25)

Read from package metadata and the Triton `v3.9.0` source tag. None of this was executed.

- PyTorch 2.16.0 (2026-12-17) requires `triton~=3.9.0`. Triton 3.9.0 is the latest release.
  Triton publishes Linux wheels only.
- PyTorch 2.16.0 ships CUDA 13.2, 13.4 and 13.5 builds only.
- `tl.dot` no longer requires every dimension to be at least 16. For 16-bit inputs the NVIDIA
  backend's minimum sizes are `(1, 1, 16)` for (M, N, K), so a `[4, 64] x [64, N]` product is
  accepted. Source comment: "For small M/N the input we can still use tensorcores with padding."
- `tl.load(pointer, mask=None, other=None, ...)`: with a mask and no `other`, the masked value is
  undefined, so every masked load here passes `other`.
- The fused-attention tutorial now uses tensor descriptors, but on GPUs older than H100 the
  compiler rewrites them to plain pointers. Kernel A uses pointer arithmetic with masked loads.
- `triton.testing.do_bench` takes its `warmup` and `rep` in milliseconds and clears the L2 cache
  before each run. The benchmark here uses its own CUDA-event harness for that reason.

## Roofline analysis, written before any measurement

**Terms.** Arithmetic intensity is floating-point operations per byte moved to or from memory.
The ridge point is a GPU's peak operations per second divided by its memory bandwidth. A kernel
whose intensity is below the ridge point is limited by memory bandwidth, not by arithmetic.

**Per call**, with batch size B, context length L, 32 query heads, 8 key-value heads, head
dimension 64, fp16 data:

- Bytes: K and V are each read once: `2 x B x 8 x L x 64 x 2 = 2048 B L` bytes.
- Operations: each query head does 64 multiply-adds for the score and 64 for the output, per
  token: `256 x 32 x B x L = 8192 B L`.
- Intensity: `8192 / 2048 = 4` operations per byte, for every B and L. In general it equals the
  group size (query heads per key-value head).

| | A100 40 GB | H100 SXM | L40S |
|---|---|---|---|
| Memory bandwidth (vendor) | 1,555 GB/s | 3,350 GB/s | 864 GB/s |
| Peak fp32 (vendor) | 19.5 TFLOPS | 67 TFLOPS | 91.6 TFLOPS |
| Peak fp16 tensor core (vendor, no sparsity) | 312 TFLOPS | 989.5 TFLOPS | 362 TFLOPS |
| Ridge point, fp32 (ops/byte) | 12.5 | 20.0 | 106 |
| Ridge point, fp16 tensor (ops/byte) | 201 | 295 | 419 |
| Bandwidth floor, B=1, L=2048 (4.2 MB) | 2.7 us | 1.3 us | 4.9 us |
| Bandwidth floor, B=64, L=2048 (268 MB) | 173 us | 80 us | 311 us |
| Bandwidth floor, B=64, L=8192 (1.07 GB) | 690 us | 320 us | 1,243 us |

Vendor figures: NVIDIA A100 datasheet, NVIDIA H100 and L40S product pages. Ridge points and
floors are arithmetic on those figures. An 80 GB A100 has 2,039 GB/s. BENCHMARKS.md records that
the cluster's A100 nodes are 40 GB cards except node `-11-0`, which has an 80 GB card, so every
result file here names its node and card.

An intensity of 4 is below every ridge point in the table, so this kernel cannot be
compute-bound on any of the three GPUs.

## Predictions (made 2026-12-25, before any run)

| # | Prediction | Result |
|---|---|---|
| P1 | The three product modes (manual fp32, `tl.dot` fp16, `tl.dot` fp32) tie within 10% at large B x L, because compute is not the limit. | pending |
| P2 | At batch 1 and L <= 8192 the time is flat in L (overhead-bound). The crossover to bandwidth-bound is near B x L = 40,000 tokens on the A100, assuming ~50 us of launch overhead. The overhead figure is a guess. | pending |
| P3 | A large tensor copy reaches 80 to 90% of the vendor bandwidth. At large B x L, kernel A is within 1.5x of the floor computed from that measured bandwidth. | pending |
| P4 | CUDA v3 at batch 1, L = 131,072 takes 1 to 3 ms against a 173 us floor: it handles one token at a time with a thread barrier per token, so it is limited by that serial loop, not by bandwidth. | pending |
| P5 | PyTorch attention with K and V expanded to 32 heads reads 4x the bytes and is at least 4x slower than kernel A at large sizes. A grouped call (Q reshaped to `[B, 8, 4, 64]`) is within 2x. | pending |
| P6 | Splitting the context helps only while B x 8 is below roughly the SM count (B up to about 13 on the A100). | pending |
| P7 | At large sizes the speed order follows bandwidth: H100, A100, L40S, although the L40S has the highest fp32 peak. | pending |
| P8 | Nsight Compute hardware counters are not available to ordinary cluster users. | pending |

## Run log

### 2026-12-25: setup, no GPU access

- `ssh` to the cluster login node timed out three times across the session (the university VPN
  was not connected). Nothing could be checked or run there: driver version, modules, GPU
  variants, Nsight Compute permissions are all unknown.
- Wrote the fair CUDA entry points, the CPU emulation, kernel A, its tests and the cluster
  scripts without a GPU.
- CPU emulation: `pytest tests/test_attention_tile_emulation.py` gives 49 passed. This covers
  the algorithm (masking, tile and split boundaries, empty splits, large scores, three head
  layouts), not the Triton code.
- Open risks carried into the first cluster session:
  - the kernel has never been compiled, so Triton may reject constructs in it;
  - the manual product mode builds a `[GROUPS, BLOCK_N, 64]` intermediate, which may compile
    slowly or run badly at `BLOCK_N = 128`;
  - the CUDA kernel is built with the 12.9 toolkit while PyTorch 2.16 carries CUDA 13 libraries;
  - `FLASHINFER_WORKSPACE_BASE` in `scripts/pace/env.sh` is an unconfirmed guess at how to move
    FlashInfer's kernel cache out of the home folder.

### 2026-12-25 (later): cluster reachable, environment built, first node facts

- Environment `triton-lab` built on the login node: Python 3.12, `torch 2.16.0+cu132`,
  `triton 3.9.0`, `flashinfer-python 0.7.8`, `numpy 2.5.5`, `pytest 9.2.0`. I picked the CUDA
  13.2 build, the lowest one PyTorch 2.16 offers, because the driver was unknown at that point.
- `kernels/attn_triton.py` imports under Triton 3.9.0. Importing does not compile the kernel, so
  this shows only that the decorators and module-level code are accepted.
- Mishap: I ran the CPU emulation tests on the login node to check the environment. The process
  stalled and held the SSH session for minutes. Tests belong in jobs, not on the login node.
- Driver-check job 17657025 on an L40S node (`atl1-1-01-004-31-0`), 4 seconds:
  - GPU `NVIDIA L40S`, 46,068 MiB, compute capability 8.9, driver `615.71.10`. That driver is
    newer than anything CUDA 13.x needs, so the PyTorch 2.14 fallback is not needed on this node.
  - `gcc 12.3.0` and `cmake` are on the compute node's default path. With `cuda/12.9.1` loaded,
    `nvcc`, `ncu` and `nsys` are on the path too. Modules `cuda/13.0.1` also exists.
  - `/proc/driver/nvidia/params` reports `RmProfilingAdminOnly: 0`. That is the setting that
    restricts hardware counters to administrators, and it is off. **Prediction P8 is probably
    wrong**; the probe job runs `ncu` for real to settle it.
- Queue depth when the probe jobs were submitted: 519 pending on `gpu-a100`, 459 on `gpu-l40s`,
  319 on `gpu-h100`. Probe jobs 17657283 (A100) and 17657284 (L40S) and driver checks 17657024
  (A100) and 17657026 (H100) were still pending when this entry was written.
