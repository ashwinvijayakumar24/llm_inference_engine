# Triton decode-attention study: findings log

This is the running record of the Triton kernel study: what was predicted, what was run, what
broke, and every number measured. Entries are appended in date order and are not rewritten
afterwards. A prediction that turns out wrong stays here, marked wrong.

**Current status (2026-12-25): no GPU code in this study has been run yet.** The shared Slurm GPU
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
| Cluster scripts | `scripts/cluster/`, `scripts/dev_sync.sh` | written, not run |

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
| P1 | The three product modes (manual fp32, `tl.dot` fp16, `tl.dot` fp32) tie within 10% at large B x L, because compute is not the limit. | **Right on the L40S, wrong on the H200.** L40S: the two `tl.dot` modes tie within 1% at the memory ceiling and manual is 1.5x slower. H200: fp16 `tl.dot` is at the ceiling, fp32 `tl.dot` 3.6x slower, manual 7.5x slower. Compute is the limit whenever the compiled arithmetic cannot keep up with that GPU's memory. **Final: wrong on the A100, H100 and H200; right only on the L40S** (see the 2026-12-28 and 2026-12-30 entries). |
| P2 | At batch 1 and L <= 8192 the time is flat in L (overhead-bound). The crossover to bandwidth-bound is near B x L = 40,000 tokens on the A100, assuming ~50 us of launch overhead. The overhead figure is a guess. | **Flat region right, crossover too low for the fast modes.** Batch 1 is flat in L up to 8,192 on both GPUs (67 to 75 us; the guessed 50 us overhead was close). With fp16 `tl.dot` on the H200 it stays flat to 32,768 tokens. **Final: roughly right.** On the A100 the overhead is 78 us and the crossover is near 67,000 tokens, not 40,000. |
| P3 | A large tensor copy reaches 80 to 90% of the vendor bandwidth. At large B x L, kernel A is within 1.5x of the floor computed from that measured bandwidth. | **Right on both GPUs measured.** Copy reaches 85% (H200) and 76% (L40S) of the vendor figure; read reaches 93% and 88%. Kernel A in fp16 `tl.dot` mode is within 1.05x of the measured read ceiling at large sizes. Only the copy on the L40S falls just under the predicted 80%. **Final: right on all four GPUs**; the fp16 mode is also at the measured read ceiling on the H100 (3,174 of 3,177 GB/s) and the A100 (1,728 of 1,753). |
| P4 | CUDA v3 at batch 1, L = 131,072 takes 1 to 3 ms against a 173 us floor: it handles one token at a time with a thread barrier per token, so it is limited by that serial loop, not by bandwidth. | **Right about the cause, too optimistic about the size.** 7.5 ms on the H200 and 5.6 ms on the L40S, against the predicted 1 to 3 ms. It moves K and V at 36 to 48 GB/s on GPUs with 757 and 4,400 GB/s, so the serial loop is the limit. **Final: the same on all four GPUs** (7.5 ms H200, 7.7 H100, 9.3 A100, 5.6 L40S). |
| P5 | PyTorch attention with K and V expanded to 32 heads reads 4x the bytes and is at least 4x slower than kernel A at large sizes. A grouped call (Q reshaped to `[B, 8, 4, 64]`) is within 2x. | **Right on the L40S, wrong on the H200.** L40S: expanded is 3.9 to 4.0x slower than kernel A's `tl.dot` modes and grouped is within 2%. H200: expanded is 3.3 to 4.0x slower than the fp16 mode, but grouped is 1.2 to 1.5x slower at large batch and 15x slower at batch 1, L = 131,072, which I have not explained. **Final: right on the L40S and A100, mixed on the H100 and H200** (see the 2026-12-28 and 2026-12-30 entries). |
| P6 | Splitting the context helps only while B x 8 is below roughly the SM count (B up to about 13 on the A100). | **Right where the kernel is compute-bound, wrong where it is memory-bound** (split-count sweeps on four GPUs, 2026-12-31 and 2027-01-01). Splitting helps until one program per SM or memory saturation, whichever comes first. On the H100 and H200 the SMs fill first and the threshold holds (gain at B = 8, none at B = 16). In fp16 mode the L40S saturates memory at B = 2 and the 40 GB A100 at about B = 8. Unexplained: the manual mode on the A100 still gains 1.65x at B = 16. Splitting a context under 16,384 tokens costs 11 to 23 us in fp16 mode; the wrapper's rule was changed. |
| P7 | At large sizes the speed order follows bandwidth: H100, A100, L40S, although the L40S has the highest fp32 peak. | **Holds for the three GPUs measured** (H200, H100, L40S, in order of bandwidth; see the 2026-12-28 entry). **Final: right** with the A100 included (H200, H100, A100, L40S). The first two GPUs measured follow bandwidth: the H200 is 5.6x faster than the L40S at large sizes in fp16 `tl.dot` mode, against a measured read-bandwidth ratio of 5.9. |
| P8 | Nsight Compute hardware counters are not available to ordinary cluster users. | **Wrong.** `ncu --set full` works for ordinary users on compute nodes (job 17674937). |

## Run log

### 2026-12-25: setup, no GPU access

- `ssh` to the cluster login node timed out three times across the session (the VPN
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
  - `FLASHINFER_WORKSPACE_BASE` in `scripts/cluster/env.sh` is an unconfirmed guess at how to move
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

### 2026-12-25 (evening): all remaining code written, source review before the first compile

No GPU job has run since the last entry: the four jobs were still pending after about three
hours. The time went into writing the rest of the code and reading kernel A against the Triton
3.9.0 and FlashInfer 0.7.8 sources, so that queue time is spent on real findings and not on
avoidable errors.

- Correction to the mishap above: the login-node test run did not stall for minutes. It ran for
  1 hour 47 minutes (`49 passed in 6452.19s`) on a shared login node. When it finished, the
  rest of that shell command submitted two duplicate probe jobs (17660240, 17660241), which I
  cancelled by ID. All tests now go through jobs only.
- Source review of kernel A (citations are to the `v3.9.0` tag):
  - No construct was found that the front end rejects. Runtime-bounded `range`, the 3-D
    broadcast product, `tl.dot` with a 4-row tile and the constexpr `if` all have matching
    rules or upstream tests. Only a real compile can confirm the back end.
  - **Autotuning bug (fixed before any run).** The autotuner's cache key is the listed kernel
    arguments plus argument dtypes (`runtime/autotuner.py`, the `key not in self.cache` check).
    Batch size and context length are not kernel arguments. One module-level tuner would have
    tuned on the first benchmark cell (L = 128, B = 1, where every configuration ties) and
    reused that choice at L = 131072. The wrapper now holds one tuner per (B, L, n_splits).
  - **An fp32 `tl.dot` is TF32 by default** (`language/core.py`, `default_dot_input_precision`
    in the NVIDIA backend): inputs are truncated to 19 bits. The `triton_a_dot32` arm now passes
    `input_precision="ieee"`, so it is a true fp32 product and does not use tensor cores.
  - **Integer scalars are specialised** (`python/src/specialize.cc`): a value of 1 becomes a
    compile-time constant and divisibility by 16 selects a different binary. `chunk` and
    `n_splits` are now listed in `do_not_specialize` to avoid repeat compiles.
  - A sequence of length 0 gives 0/0. The kernel requires `lens >= 1` and does not check it,
    because a check would synchronize the device.
  - The "manual" product for `p @ v` has the exact shape a Triton pass rewrites into `tl.dot`
    (`Combine.cpp`), but only when both outer sizes are at least 16. With 4 query heads per KV
    head it is not rewritten. With 16 or more it would be, silently.
- FlashInfer facts from source: `FLASHINFER_WORKSPACE_BASE` is real and FlashInfer appends
  `.cache/flashinfer` itself, so the variable now points at the storage root. The call
  signatures in the benchmark match 0.7.8. **Fairness caveat:** `single_decode_with_kv_cache`
  allocates a 32 MiB scratch tensor on every call, the same kind of overhead removed from the
  CUDA v3 arm. Read the `flashinfer_single` numbers with that in mind; the paged wrapper arm
  does not have it.
- Kernel B (paged) written: `kernels/attn_triton_paged.py`, CPU emulation and 98 CPU tests
  passing, GPU tests, and a `triton_b` benchmark arm that reads the same pool tensors as the
  `flashinfer_paged` arm. Never compiled. Its new risks beyond kernel A's: a masked load of
  int32 page ids, vector `//` and `%`, and K/V loads whose addresses come from another load.
- `torch.compile` step written: `engine/compile_utils.py`, `bench/bench_compile.py`, 37 CPU
  tests passing. Design choice recorded here because it shapes the measurement: the compiled
  step attends over a fixed-size cache with a mask, and the position is a tensor input. The
  engine's own step slices the cache by a Python integer, which the compiler would guard on and
  recompile every token. The cost is attention work proportional to the buffer size, so the
  benchmark sizes the buffer to the context length of each cell and adds a `static` arm (the
  rewritten step, not compiled) to separate the effect of the rewrite from the effect of
  compiling. Checked on CPU with PyTorch 2.12 only; whether CUDA graphs accept the in-place
  cache writes on 2.16 is the main open risk.
- Jobs replaced so that they test this code. Cancelled by ID: old probes 17657283 and 17657284
  (they would have tested commit 424f698, before the fixes above). Fresh clone on the cluster at
  `$STORE/llm_inference_engine_r2`, commit 3fa8dae. Submitted from it on the preemptible
  queue: probe 17665561 (A100, 1 h), probe 17665562 (L40S, 1 h), compile benchmark 17665563
  (L40S, random weights, 1 h). Driver checks 17657024 (A100) and 17657026 (H100) still pending.

### 2026-12-26: first GPU run. Both Triton kernels compile and pass on an H200

The A100 and L40S queues did not move for about ten hours, so I submitted one extra probe on
the H200 partition, where the queue was moving. It started within the hour. The H200 was not in
the benchmark plan; this run is for correctness only.

- Job 17672445, node `atl1-1-02-012-23-0`, commit 3fa8dae, 3 min 22 s in total.
  GPU `NVIDIA H200`, 143,771 MiB, compute capability 9.0, driver `620.70.10`.
- **CUDA kernel builds** with the new entry points: toolkit 12.9.86, gcc 12.3.0, target `sm_90`.
  The 12.9 toolkit build loads next to PyTorch's CUDA 13.2 libraries without a problem. That
  risk is closed.
- **Kernel A: 133 passed, 0 failed** (CPU emulation, existing CUDA kernel tests and all
  `tests/test_attention_triton.py` tests, 67 s including every compile). This is the first time
  the kernel was compiled. No source change was needed after the review. The tests cover all
  three product modes, all 12 autotune configurations, the autotuned path, both layouts and
  parity with CUDA v1/v3 and the fair v3 entry point.
- **Kernel B (paged): 184 passed, 3 failed.** The paged kernel compiled first time as well. The
  three failures are the FlashInfer parity test, and they fail before reaching any kernel:
  `FileNotFoundError: 'ninja'`. FlashInfer compiles its kernels on first use by running
  `ninja`, which was not installed. Fix: `pip install ninja` into the environment (done on the
  login node while no job was using the environment), `ninja` added to `setup_env.sh`, and
  `env.sh` now puts the environment's `bin` folder on `PATH`.
- Risks closed by this run: the 3-D broadcast product compiles at `BLOCK_N = 128`; `tl.dot`
  with a 4-row tile works in fp16 and IEEE fp32 at 2, 4 and 8 warps (on `sm_90`; `sm_80` and
  `sm_89` still to be seen); masked int32 loads, vector `//` and `%`, and gathered K/V loads
  all compile.
- Triton warns that multiply-add fusion is on by default in 3.9 and will be off in 3.10.
  `env.sh` now sets `TRITON_DEFAULT_FP_FUSION=1` so results do not depend on the default.
- Nsight Compute (prediction P8): `ncu` attached to the process as an ordinary user and
  profiled three kernels without a permission error. With `--set default` it also printed
  "No metrics to collect found in sections", so this run does not yet show counter values.
  P8 stays pending until a run prints real metrics.
- Still pending on the old commit and now replaced: probes 17665561 (A100), 17665562 (L40S) and
  compile benchmark 17665563 (L40S). Cancelled by ID so the clone could be updated to include
  the `ninja` fix; resubmitted jobs are listed in the next entry.

### 2026-12-26 (later): everything passes on H200; first torch.compile numbers

Jobs resubmitted on H200 at commit 1169c84 after the `ninja` fix: 17673003 (build, all tests,
benchmark smoke run) and 17673004 (compile benchmark). A third, 17673002 (probe), was cancelled
by ID before it started because 17673003 runs the same build and tests.

- **Job 17673003** (node `atl1-1-03-020-11-0`, 4 min 15 s): kernel A group 133 passed, kernel B
  group **187 passed, 0 failed**. The three FlashInfer parity tests now pass, so kernel B
  agrees with FlashInfer's paged decode within 1e-3 on the same page table.
- **Benchmark harness smoke run: 0 errors.** Every arm ran, including both FlashInfer arms and
  `triton_b`. File: `bench/results/triton_attn/smoke/20261226_013548_atl1-1-03-020-11-0_h200_smoke.csv`.
  Smoke numbers use few repetitions and are not results. One early signal to check in the real
  sweep: at B = 16, L = 2048 the Triton arms took about 70 us against about 37 us for grouped
  PyTorch attention and FlashInfer, and their host launch time was about 56 us against 20 us.
  That points at per-call overhead on the Python side of the Triton launch, which is what
  prediction P2 is about.
- **Job 17673004** (node `atl1-1-02-012-2-0`, 7 min 10 s): compile tests 39 passed, 1 skipped.
  Full run 20 rows, 0 errors. File:
  `bench/results/compile/20261226_013537_atl1-1-02-012-2-0_h200.json`.
  **Random weights, H200, batch 1**, median decode-step time in milliseconds, timed with CUDA
  events at the device boundary (no copy of the logits to the host):

  | Context L | eager | static (not compiled) | compiled, default | compiled, reduce-overhead |
  |---|---|---|---|---|
  | 16 | 9.43 (12.51 on recheck) | 12.10 | 3.18 | 1.72 |
  | 128 | 12.73 | 12.44 | 3.61 | 1.76 |
  | 512 | 12.83 | 12.75 | 3.57 | 1.78 |
  | 2048 | 12.69 | 12.22 | 3.55 | 1.91 |

  - GPU kernels launched per step, from `torch.profiler`: eager 891, static 894, compiled 161.
    Fusion removed about 82% of the launches.
  - Zero recompiles and zero graph breaks in every compiled row, across 16 steps with the
    position advancing. The static-shape design did what it was for.
  - CUDA graphs were used (`cudagraph_skips` 0): the in-place cache writes into module buffers
    were accepted on PyTorch 2.16. That was the main open risk and it is closed.
  - Compile time 12 to 19 s per mode.
  - Outputs: maximum logit difference against eager 0.012 to 0.019 on logits up to about 3.8,
    and the top token matched in every row.
  - Rewriting the step without compiling it ("static") changes almost nothing (12.1 to 12.8 ms),
    so the speedup comes from compiling, not from the rewrite.
- Reading of these numbers, to be confirmed on the planned GPUs and with real weights: the step
  is overhead-bound as predicted. Compiling takes it from about 12.7 ms to about 3.5 ms, and
  CUDA graphs take it to about 1.75 ms, close to the 1.5 ms floor estimated for an A100 from
  the bytes of weights read per step. The H200 has more bandwidth than an A100, so its own
  floor is lower than 1.5 ms; do not read 1.75 ms as "at the floor" for this GPU.
- Two things not yet explained:
  - The first eager measurement in each process was 9.4 ms; every later eager measurement,
    including the recheck at the end of the same cell, was about 12.6 ms. Until this is
    understood, compare compiled rows against the recheck value, which is the less flattering
    one for eager and so the more conservative for the speedup.
  - The profiler reports 291 kernels per step under `reduce-overhead`, more than the 161 of
    default mode, although both run the same compiled code. This is probably how the profiler
    counts work replayed inside a CUDA graph. Treat the 291 as unverified.
- Build change: the CUDA kernel is now built once for `sm_80`, `sm_89` and `sm_90` together.
  Jobs on different GPU types share one build folder, and a per-node build would let one job
  replace the binary another job is loading.
- Mishap while submitting the sweep: `git pull` in the cluster clone failed because the result
  files just committed also existed there untracked, and my command did not stop on the error.
  Seven jobs (17673306 to 17673312) were submitted at the old commit 1169c84. All were still
  pending; cancelled by ID. I moved the clone's result folder aside (kept, not deleted, in
  `$STORE/lie-r2-results-dup`), pulled, and restored the tracked files. Lesson:
  cluster command chains use `set -e`, and results are copied off the cluster before the
  commit that adds them is pulled there.
- Sweep submitted at commit 26b9d91, all on the preemptible queue. Kernel benchmark: 17673315 (H200),
  17673316 (A100), 17673317 (H100), 17673318 (L40S). Compile benchmark, random weights:
  17673319 (A100), 17673320 (H100), 17673321 (L40S).

### 2026-12-26: first full sweep (H200). The product mode decides everything

Job 17673315, node `atl1-1-02-012-23-0`, commit 26b9d91, 11 minutes, 1,044 rows, 0 errors.
Files: `bench/results/triton_attn/20261226_015754_atl1-1-02-012-23-0_h200.csv` and `.json`.
All tests passed in the same job before the sweep. Every arm matched the reference within
3.1e-5.

The H200 was not one of the planned GPUs. These numbers stand on their own for the H200; the
predictions are marked finally only when the A100, H100 and L40S sweeps are in.

**Measured bandwidth ceiling on this node:** a 4 GiB copy ran at 4,100 GB/s and a 4 GiB read
at 4,471 GB/s.

**Median time in microseconds, warm, full-length sequences.** In brackets: bytes of K and V
divided by the time, in GB/s. That figure is the share of the bandwidth ceiling the kernel
actually reaches.

| B | L | Triton A manual fp32 | Triton A `tl.dot` fp16 | Triton A `tl.dot` fp32 | Triton B manual | PyTorch grouped | FlashInfer paged | CUDA v3 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2,048 | 69 (61) | 68 (62) | 67 (62) | 70 (60) | 34 (122) | 28 (148) | 185 (23) |
| 1 | 131,072 | 893 (301) | 223 (1,206) | 441 (608) | 896 (300) | 1,318 (204) | 315 (852) | 8,079 (33) |
| 16 | 8,192 | 1,235 (217) | 107 (2,515) | 517 (519) | 1,432 (187) | 212 (1,265) | 234 (1,148) | n/a |
| 64 | 8,192 | 5,309 (202) | 664 (1,617) | 2,109 (509) | 8,682 (124) | 1,545 (695) | 1,845 (582) | n/a |
| 64 | 32,768 | 17,603 (244) | 2,589 (1,659) | 8,734 (492) | 20,290 (212) | 6,074 (707) | 7,156 (600) | n/a |
| 256 | 8,192 | 18,183 (236) | 2,317 (1,853) | 8,387 (512) | 21,209 (203) | 6,112 (703) | 6,862 (626) | n/a |

What the table says:

- **Prediction P1 is wrong, by a wide margin.** The three product modes do not tie. At large
  sizes the fp16 `tl.dot` mode is 7 to 8 times faster than the manual fp32 mode, and the IEEE
  fp32 `tl.dot` mode sits in between at about 2 times faster than manual.
- **The manual mode is not bandwidth-bound.** It levels off near 240 GB/s, about 6% of what the
  memory system can deliver. It is not at the compute roofline either: 240 GB/s at 4
  operations per byte is about 1 TFLOPS, against a vendor fp32 peak of tens of TFLOPS. Neither
  roofline limit explains it. The roofline model gives upper bounds; it says nothing about how
  efficiently the generated code reaches them. The flaw in my reasoning before the run was to
  treat "below the ridge point" as "the arithmetic is free". It is only free if the compiler
  produces arithmetic that runs near the hardware's peak, and the broadcast multiply-and-sum
  evidently does not. A profiling job (`scripts/cluster/ncu_attn.sbatch`) is queued to find out
  where the manual mode's time goes.
- **The fp16 `tl.dot` mode reaches 1,600 to 2,500 GB/s**, about 40 to 60% of the measured
  ceiling. That is the only arm for which "approaching bandwidth-bound" is a fair description.
- **Against the baselines at large sizes:** the fp16 `tl.dot` mode is about 2.3 to 2.8 times
  faster than both grouped PyTorch attention and FlashInfer's paged decode. The manual mode is
  about 3 times slower than both. The default mode of the wrapper should therefore be fp16
  `tl.dot`; the manual mode stays as the teaching case.
- **Small sizes are overhead-bound, and Triton's overhead is the largest** (part of P2). At
  B = 1, L up to 2,048, every Triton arm takes 50 to 70 us regardless of L, against 26 to 34 us
  for PyTorch and FlashInfer. Host launch time is 38 us for one Triton kernel and 55 us when
  the combine kernel is also launched, against about 20 us for the others. The Python side of a
  Triton launch costs roughly 20 us more per kernel than a PyTorch operator call.
- **CUDA v3 (P4):** at B = 1, L = 131,072 it takes 8.1 ms, well outside the predicted 1 to 3 ms,
  and reaches 33 GB/s. The direction of the prediction holds (it is limited by its
  token-at-a-time loop, not by bandwidth) but the size was underestimated by about 3 times.
  The fair entry point (no allocation, no synchronize) matters only at small L: 74 us against
  111 us at L = 128, and 2% at L = 131,072.
- **Expanded against grouped PyTorch attention (P5):** mixed, and not as predicted. At B = 1,
  L = 8,192 to 131,072 the expanded call is faster than the grouped one (39 against 98 us, 582
  against 1,318 us). At B of 16 and above the grouped call is faster by 1.3 to 4 times. Against
  kernel A the answer depends on the mode: the expanded call is 1.3 to 6 times slower than
  fp16 `tl.dot` and faster than the manual mode. P5 as written is wrong.
- **Paged against contiguous (kernel B against A, manual mode):** between equal and 1.6 times
  slower, with the largest gaps at B = 64 and above. This comparison is in the slow mode, where
  arithmetic dominates. The paged kernel's fp16 `tl.dot` mode was not in the default arm list;
  it is added now, since that is the fair comparison with FlashInfer's paged decode.
- **Cold against warm:** no consistent difference in the cells that fit. Expected, since any
  cell large enough to matter already exceeds the cache.
- **Autotuning** picked different configurations across shapes (for example `BLOCK_N` 128 with
  8 warps at B = 1, `BLOCK_N` 32 with 2 warps at B = 64, L = 8,192), which is what the
  per-shape tuners added before the first run were for.

### 2026-12-26: CORRECTION. The first H200 sweep was slow for a reason outside the code

Read this before using any number from the entry above.

A second sweep on the same node (job 17674272, `atl1-1-02-012-23-0`, commit dcbb52e, file
`bench/results/triton_attn/20261226_022011_atl1-1-02-012-23-0_h200.csv`, 0 errors) ran 20
minutes after the first. The only code difference is two extra arms. At large sizes every
implementation, including PyTorch's own attention, is **2.5 to 4 times faster** than in the
first sweep.

| B = 64, L = 32,768, warm (us) | Sweep 1 (01:57) | Sweep 2 (02:20) |
|---|---|---|
| Triton A `tl.dot` fp16 | 2,589 | 1,010 |
| Triton A manual fp32 | 17,603 | 7,671 |
| PyTorch grouped | 6,074 | 1,546 |
| FlashInfer paged | 7,156 | 1,825 |

- Within each sweep the three trials agree closely, so this is not random noise. Something
  held the whole GPU back during sweep 1.
- What the files show: the GPU reported 74 C and 116 W when sweep 1 started, and 47 C and 93 W
  when sweep 2 started. The 4 GiB copy and read measured at the start of each sweep are the
  same (about 4,100 and 4,450 GB/s), so the ceiling measurement did not catch it. Small cells
  agree between the sweeps; large cells do not.
- I do not know the cause. Thermal or power throttling fits the temperature reading, but
  nothing recorded proves it. **The cause is open.**
- The benchmark now records, before every cell, the temperature, power draw, power limit,
  clocks and throttle reasons from `nvidia-smi`, plus the time of a fixed 1 GiB read (a
  "sentinel"). It measures the ceiling again at the end and prints whether the sentinel stayed
  within 10% over the run. A sweep whose sentinel moved is marked unstable.

**What changes in the conclusions, using sweep 2:**

| B | L | Triton A fp16 dot | Triton B fp16 dot (paged) | Triton A manual | PyTorch grouped | FlashInfer paged |
|---|---|---|---|---|---|---|
| 16 | 8,192 | 75 (3,600) | 78 (3,437) | n/a here | 85 (3,142) | 109 (2,460) |
| 64 | 8,192 | 247 (4,353) | 256 (4,200) | n/a here | 382 (2,814) | 422 (2,542) |
| 64 | 32,768 | 1,010 (4,254) | 1,026 (4,185) | 7,671 (560) | 1,546 (2,779) | 1,825 (2,354) |
| 256 | 8,192 | 1,014 (4,235) | 1,033 (4,160) | n/a here | 1,558 (2,757) | 1,774 (2,421) |

(Microseconds, with GB/s of K and V in brackets. "n/a here" means not copied into this table;
the values are in the file.)

- **Still true:** P1 is wrong. fp16 `tl.dot` is about 7.6 times faster than the manual mode
  (1,010 against 7,671 us). The manual mode is far from both roofline limits (about 560 GB/s,
  13% of the ceiling).
- **Corrected:** the fp16 `tl.dot` mode reaches about 4,200 GB/s, which is the measured
  ceiling. It **is** bandwidth-bound at large sizes, not "40 to 60% of the ceiling".
- **Corrected:** its lead over the baselines is about **1.5 times** over grouped PyTorch
  attention and about **1.8 times** over FlashInfer's paged decode, not 2.3 to 2.8 times.
  Both baselines reach 2,400 to 3,100 GB/s.
- **New:** the paged kernel in fp16 `tl.dot` mode is within 1 to 4% of the contiguous kernel at
  large sizes. The page-table gather costs almost nothing once the arithmetic is cheap. In
  manual mode kernel B looked up to 1.6 times slower than A in sweep 1; that gap needs
  re-measuring in a stable run before it is believed.
- Every other statement in the entry above that compares large cells is unconfirmed until a
  sweep with a stable sentinel repeats it.

Nsight Compute (prediction P8): job 17674270 ran `ncu --set full` as an ordinary user, 40
passes per kernel, with only six interconnect counters unavailable. **P8 is wrong: hardware
counters are available.** The text export failed because the report file ends in `.ncu-repz`,
not `.ncu-rep`; fixed and resubmitted as 17674937.

### 2026-12-26: why the manual mode is slow. Hardware counters from Nsight Compute

Job 17674937 (H200, node `atl1-1-02-012-23-0`, commit 8d75554). `ncu --set full` on the
`_partial` kernel at B = 16, L = 8,192, pinned to `BLOCK_N` 64, 4 warps, 2 stages, 3 splits.
Full reports: `bench/results/triton_attn/ncu/20261226_024230_h200_B16_L8192/`. Durations under
the profiler are for one launch and are not benchmark numbers; the ratios are the point.

| Counter | Manual fp32 | `tl.dot` fp32 (IEEE) | `tl.dot` fp16 |
|---|---|---|---|
| Duration of one launch | 609 us | 262 us | 77 us |
| DRAM throughput (share of peak) | 9.3% | 21.5% | 73.4% |
| Compute (SM) throughput | 45.9% | 15.7% | 25.8% |
| Registers per thread | 250 | 166 | 62 |
| Theoretical occupancy | 12.5% | 18.75% | 50% |
| Shared memory per block | 4.1 KB | 34.8 KB | 17.4 KB |

Terms: DRAM throughput is how much of the GPU memory's peak transfer rate the kernel used.
Occupancy is the share of each SM's thread slots that are filled; a kernel that needs many
registers per thread fits fewer threads on an SM.

Reading:

- **The manual mode is limited by the processor, not the memory.** It uses 9% of the memory's
  transfer rate while the SMs are the busiest of the three modes. The broadcast product
  `q[:, None, :] * k[None, :, :]` is a `[4, 64, 64]` fp32 tile, 16,384 values per program. The
  compiler holds it in registers: 250 per thread, close to the 255 limit. That caps occupancy
  at 12.5%, so each SM runs one eighth of the threads it could, and every one of the 16,384
  products is a separate scalar instruction.
- **The fp16 `tl.dot` mode is limited by memory.** One tensor-core instruction replaces many
  scalar multiply-adds, the kernel needs 62 registers per thread, occupancy is 50%, and DRAM
  throughput is 73% of peak in this pinned configuration. The autotuned sweep reaches the
  measured ceiling.
- **The IEEE fp32 `tl.dot` mode sits between.** It does not use tensor cores, needs 166
  registers per thread, and reaches 21.5% DRAM throughput.
- This is the mechanism behind P1 being wrong. The roofline argument assumed the arithmetic
  would run near the GPU's peak. In the manual mode it runs at a small fraction of peak
  because of how the tile is laid out in registers, so the kernel never gets to the point
  where memory is the limit.
- The `_combine` kernel takes about 3.3 us per launch in every mode. Its cost in a real call is
  almost entirely the launch overhead on the host.

### 2026-12-26: the slow sweep explained. Thermal throttling, confirmed by the driver

Two more H200 sweeps at commit e0ff31d, both with the new per-cell health record, 0 errors.

| Sweep | Job | Node | GPU temperature during run | Thermal flag | B=64, L=32,768 fp16 dot | Same cell, PyTorch grouped |
|---|---|---|---|---|---|---|
| 1 | 17673315 | `012-23-0` | 74 C at start (not sampled later) | not recorded | 2,589 us | 6,074 us |
| 2 | 17674272 | `012-23-0` | 47 C at start (not sampled later) | not recorded | 1,010 us | 1,546 us |
| 3 | 17675385 | `012-23-0` | 33 to 44 C | never set | 1,007 us | 1,545 us |
| 4 | 17675386 | `012-2-0` | 73 to 90 C | set in almost every cell | 2,487 us | 5,812 us |

- **Cause found.** In sweep 4 the driver's throttle-reason field reads `0x20` (software thermal
  slowdown) from the second cell onward, the GPU sits at 86 to 90 C, the SM clock drops as low
  as 1,155 MHz against 1,980 MHz, and the bandwidth ceiling measured at the end is 2,200 GB/s
  (copy) against 4,090 GB/s at the start. Sweep 1 shows the same slow pattern and started at
  74 C. Sweeps 2 and 3 ran cool, never set the thermal flag, and agree with each other within
  1% on every large cell.
- **Sweeps 2 and 3 are the H200 results.** Sweeps 1 and 4 are kept in the repository as
  evidence of the throttled case and must not be used for comparisons. Their file names:
  `20261226_015754_..._h200` (sweep 1) and `20261226_025319_atl1-1-02-012-2-0_h200` (sweep 4).
- **Throttling does not slow everything equally.** Small cells are unchanged (launch overhead
  does not depend on the GPU's clock much). Large cells slow by 2.5 to 4 times, and by
  different factors per implementation: fp16 `tl.dot` by 2.5, PyTorch grouped by 3.8,
  FlashInfer paged by 3.9. A throttled run therefore changes the *ranking gaps*, not only the
  absolute numbers. That is how sweep 1 produced a false "2.5 times faster than the baselines".
- **The read sentinel did not detect it.** It showed about 4,400 GB/s throughout sweep 4. A
  short read after an idle moment does not heat the GPU enough to be throttled. The run
  verdict now uses the driver's thermal flags and the ceiling measured after the sustained
  load, and prints THROTTLED or clean. The lesson for method: a health check has to stress the
  thing that degrades.
- **Consequence for the torch.compile numbers above.** That job (17673004) ran on node
  `012-2-0`, the hot one, and recorded no health data. Its absolute times may be throttled.
  The unexplained jump of the eager step from 9.4 ms to 12.6 ms within one process fits a GPU
  heating up during the run. Treat those numbers as provisional until a run with health data
  repeats them. The kernel counts and the zero-recompile result do not depend on speed.
- Why node `012-2-0` runs hot is not something I can see or fix as a user. Benchmark jobs on
  H200 should check the verdict line and be resubmitted if they land on a throttling node.

### 2026-12-26: torch.compile numbers repeat, and the profiler was inflating them

Three more H200 runs of the compile benchmark, all random weights, batch 1.

- **Repeatability.** Jobs 17675969 (node `012-23-0`, 31 to 34 C) and 17675970 (node `012-2-0`,
  36 to 40 C), both with GPU state per row and no thermal flag, agree with the first run
  (17673004) within about 2% on every row. So the first run was not throttled after all, and
  node `012-2-0` is not always hot. Throttling depends on the GPU's state when the job lands,
  not on the node name.
- **The 9.4 ms against 12.6 ms eager puzzle is solved, and it was the benchmark's fault.** In
  every run the first eager measurement was 9.4 ms and every later one about 12.6 ms. Job
  17676216 ran the same benchmark with `--profile-steps 0` (no `torch.profiler` at all): eager
  stays at 9.3 to 9.5 ms in all eight eager measurements. Once `torch.profiler` has run in a
  process, every later step in that process is slower, by about 3 ms for the eager step
  (891 kernels, so roughly 3.5 us per kernel launch) and by less for the compiled steps.
  The earlier tables therefore **overstate the eager time and the speedup**.
- **Numbers without the profiler** (job 17676216, node `atl1-1-02-014-9-0`, file
  `bench/results/compile/20261226_032809_atl1-1-02-014-9-0_h200.json`). Only the L = 16 cell
  is clean: the driver set the thermal flag from L = 128 onward (87 C).

  | L = 16, median ms | eager | static | compiled, default | compiled, reduce-overhead |
  |---|---|---|---|---|
  | With profiler in the process (earlier runs) | 12.5 to 12.6 | 12.1 | 3.2 | 1.70 to 1.72 |
  | No profiler (this run) | 9.28 | 9.15 | 2.62 | 1.53 |

  So the honest speedups on the H200 are about 3.5 times from compiling and about 6 times with
  CUDA graphs, not 3.6 and 7.3.
- **What throttling did inside this run** is a clean illustration of overhead-bound against
  GPU-bound. From L = 128 on (throttled), eager stays at 9.4 to 9.5 ms and the default
  compiled step at 2.7 to 2.8 ms, but the CUDA-graph step slows from 1.53 to 1.9 to 2.3 ms.
  The eager step waits on the CPU, so a slower GPU does not show. The CUDA-graph step has
  almost no CPU overhead left, so it is the one that feels the GPU's clock. A run of the
  whole table on a cool GPU is still needed.
- **Benchmark changed:** profiling is now off by default. The job script runs the benchmark
  twice: first for timings, then in a second process with the profiler for kernel counts,
  written to `bench/results/compile/profiled/` and marked `profiled_run: true`. Timings from
  that second file are not results. All compile result files dated before this entry have
  the profiler in the process for every arm after the first.
- The published 12.6 ms decode step in BENCHMARKS.md (A100, real weights, including the copy
  of the logits to the host) was measured without a profiler, so this finding does not touch
  it. The comparison with the numbers here is not like for like: different GPU, random
  weights, and no host copy.

### 2026-12-26: L40S sweep (first planned GPU) and clean torch.compile numbers on two GPUs

**L40S kernel sweep.** Job 17675974, node `atl1-1-03-004-29-0`, commit 13b085c, 15 minutes,
0 errors, all tests passed first (kernel B's tests took 188 s here because of first compiles
for this GPU type). Verdict: clean. Temperature 36 to 65 C, no thermal flag (only the power-cap
flag `0x4`, also present in the clean H200 run), ceiling identical at start and end.
File: `bench/results/triton_attn/20261226_031435_atl1-1-03-004-29-0_l40s.csv`.

Measured ceiling: copy 653 GB/s, read 757 GB/s (vendor figure 864 GB/s).

Median microseconds, warm, with GB/s of K and V in brackets:

| B | L | Triton A manual | Triton A fp16 dot | Triton A fp32 dot | Triton B fp16 dot | PyTorch grouped | PyTorch expanded | FlashInfer paged |
|---|---|---|---|---|---|---|---|---|
| 1 | 2,048 | 75 (56) | 75 (56) | 75 (56) | 77 (55) | 35 (120) | 37 (114) | 31 (137) |
| 1 | 131,072 | 596 (450) | 362 (741) | 365 (736) | 361 (743) | 375 (716) | 1,436 (187) | 407 (660) |
| 16 | 8,192 | 558 (481) | 366 (734) | 371 (724) | 372 (722) | 368 (730) | 1,468 (183) | 421 (638) |
| 64 | 32,768 | 8,409 (511) | 5,656 (759) | 5,675 (757) | 6,048 (710) | 5,762 (745) | n/a | 6,365 (675) |
| 256 | 8,192 | 7,854 (547) | 5,665 (758) | 5,708 (752) | 6,091 (705) | 5,874 (731) | n/a | 6,368 (674) |

Reading, next to the H200:

- **On the L40S the roofline prediction works.** Both `tl.dot` modes, grouped PyTorch attention
  and the paged kernel all sit at 710 to 760 GB/s, which is the measured read ceiling. They
  tie because memory is the limit, exactly what P1 said. Only the manual mode falls short
  (about 510 GB/s, 1.5 times slower).
- **The same code on the H200 does not tie**, because the H200 moves memory about six times
  faster (4,400 against 757 GB/s). With that much bandwidth, only the tensor-core mode keeps
  up; the manual mode's arithmetic rate (about 550 GB/s worth on both GPUs) becomes the limit.
  The manual mode runs at nearly the same absolute rate on both GPUs, 510 against 560 GB/s.
  That is the signature of a compute limit: it does not move when the memory system changes.
- So P1 is **right on the L40S for the two `tl.dot` modes and wrong on the H200**. The honest
  statement of the roofline lesson: a kernel is memory-bound only if its arithmetic, as
  actually compiled, can keep up with the memory system of the specific GPU.
- **P5 is right on the L40S.** Expanded PyTorch attention reaches 183 to 188 GB/s of K and V,
  one quarter of the ceiling, because it really moves four times the bytes. It is 3.9 to 4.0
  times slower than kernel A's `tl.dot` modes. Grouped attention is within 2%.
- **The paged kernel costs 0 to 7%** against the contiguous one in fp16 mode on the L40S (1 to
  4% on the H200), and is 5% faster than FlashInfer's paged decode at large sizes here.
- **Small sizes:** as on the H200, the Triton arms need 54 to 75 us against 28 to 37 us for
  PyTorch and FlashInfer. This is launch overhead and does not depend on the GPU.
- **Mid sizes exceed the ceiling** (for example 1,725 GB/s at B = 4, L = 8,192 for FlashInfer).
  Those cells fit in the GPU's cache when the same data is reused, so "GB/s of K and V" is not
  DRAM traffic there. The ceiling applies to cells much larger than the cache.
- **CUDA v3** at B = 1, L = 131,072: 5.6 ms (48 GB/s), 15 times slower than the `tl.dot` modes.
- **Autotuning on the L40S** logged "out of resource: shared memory, Required: 101392, Hardware
  limit: 101376" for one or two candidates per shape. The L40S allows slightly less shared
  memory per block than the H200, so some configurations do not fit. Triton's autotuner skips a
  candidate that fails to compile, so the sweep is unaffected, but a configuration pinned by
  hand could fail on this GPU and not on another.

**Mishap.** When I cancelled my pending jobs to update the clone, two of them (17675015 and
17675018, L40S) had just started and were 4 minutes in. I cancelled running jobs of my own
without noticing. Nothing was lost except queue time, because the resubmitted jobs ran, but
the check before a cancel should look at the job state, not only at the ID.

**torch.compile, clean runs without the profiler** (random weights, batch 1, median ms; no
thermal flag in any row):

| GPU, job | L | eager | static | compiled, default | compiled, reduce-overhead |
|---|---|---|---|---|---|
| H200, 17676639 and 17676640 (two nodes, agree within 1.5%) | 16 | 9.4 to 9.5 | 9.2 to 9.4 | 2.62 | 1.51 |
| | 512 | 9.5 to 9.6 | 9.3 to 9.5 | 2.82 | 1.55 |
| | 2,048 | 9.5 to 9.6 | 9.0 to 9.1 | 2.73 | 1.67 |
| L40S, 17676644 | 16 | 10.4 | 10.0 | 4.30 | 4.04 |
| | 512 | 10.5 | 10.2 | 4.37 | 4.12 |
| | 2,048 | 10.5 | 10.1 | 4.47 | 4.23 |

Kernel launches per step, from the separate profiled runs: H200 eager 891, compiled 161;
L40S eager 875, compiled 145. Under reduce-overhead the profiler reports exactly one
`cudaGraphLaunch` per step on both GPUs, so the whole step really is replayed as one launch;
the 275 to 291 "kernels" it also lists are the kernels inside the replayed graph plus
bookkeeping, not separate launches from the host.

Reading:

- **Eager is CPU-bound on both GPUs**: 9.5 ms on the fastest GPU and 10.5 ms on the slowest,
  although their memory speeds differ six-fold. The nodes have different CPUs, which is the
  likelier source of the 1 ms gap.
- **Compiling helps 3.4 times on the H200 and 2.4 times on the L40S.**
- **CUDA graphs help a further 1.7 times on the H200 and only 1.06 times on the L40S.** A step
  must read about 2.4 GB of weights. At the measured read ceilings that takes about 0.54 ms on
  the H200 and about 3.1 ms on the L40S. So on the L40S the compiled step (4.3 ms) is already
  within 1.4 times of the memory floor, and removing launch overhead has little left to
  remove. On the H200 the floor is far below, so launch overhead is still most of the 2.7 ms.
  The same optimisation is worth 70% on one GPU and 6% on the other, and the roofline floor
  predicts which.

### 2026-12-26: three statements from the throttled sweep, re-checked on the clean H200 sweep

Clean sweep 3 (job 17675385, file `20261226_025153_atl1-1-02-012-23-0_h200.csv`):

- **Kernel B against kernel A in manual mode: no gap.** B = 64, L = 32,768: 7,569 against
  7,596 us. The "up to 1.6 times slower" seen in sweep 1 was throttling noise. In every mode
  the paged kernel is within a few percent of the contiguous one on the H200.
- **CUDA v3 at B = 1, L = 131,072: 7.5 ms** (36 GB/s), with or without the fair entry point.
- **Grouped PyTorch attention is slow at batch 1 and long context**: 1,114 us at L = 131,072
  (241 GB/s), against 246 us for the expanded call and 74 us for the fp16 `tl.dot` mode. At
  B of 16 and above the grouped call is the faster of the two (86 against 246 us at B = 16,
  L = 8,192). I have not investigated why the grouped call is slow at batch 1; it is a
  property of how PyTorch dispatches that shape, not of this project's code.
- **Batch 1 on the H200 is overhead-bound up to L = 32,768** for the fp16 `tl.dot` mode: 67 us
  at L = 2,048, 8,192 and 32,768, then 74 us at 131,072. FlashInfer's paged decode is the
  fastest arm at batch 1 up to L = 32,768 (25 to 34 us) because its launch overhead is lower.

### 2026-12-26: making fp16 `tl.dot` the default broke one test, and a copied build folder

Job 17677505 (H200, commit 910477a) checked the change of default mode. Kernel A: 133 passed.
Kernel B: 186 passed, 1 failed.

- **The failure:** `test_tile_size_is_independent_of_the_page_size[8]` pins a tile of 8 tokens.
  Triton refused to compile it: "Input shapes should have M >= 1, N >= 1 and K >= 16". In the
  product `p @ v` the tile size is the inner dimension of `tl.dot`, and Triton requires at
  least 16 there on NVIDIA GPUs. The test passed before only because the default was the
  manual product, which has no such limit. So the `tl.dot` modes cannot use a tile smaller
  than 16 tokens. No autotune candidate is that small, so the benchmarks were never affected.
- **Fix:** the wrapper now rejects such a configuration up front with a clear message, the
  test uses the manual mode for the 8-token tile, and a new test checks the rejection.
- **Second mishap in the same job:** to save time I copied the `build` folder from another
  clone. CMake refuses a cache created in a different folder, so the build step failed
  (exit 1). The tests still ran against the copied binary. A CMake build folder cannot be
  copied between clones; the new clone now builds from scratch.

Job 17677684 (H200, commit ba20a76, fresh build): build exit 0, kernel A 133 passed, kernel B
188 passed (187 plus the new rejection test). The fp16 `tl.dot` default is verified.

### 2026-12-28: H100 sweep and torch.compile (third GPU type)

The H100 jobs started after about 53 hours in the queue. Both ran on node
`atl1-1-03-008-27-0` (H100 80GB HBM3; the result files are tagged `hbm3`).

**Kernel sweep.** Job 17675973, commit 13b085c, 9 minutes, 133 + 187 tests passed, 0 errors.
Verdict: clean. Temperature 63 to 72 C, no thermal flag (only the power-cap flag `0x4`),
ceiling identical at start and end. File:
`bench/results/triton_attn/20261228_082335_atl1-1-03-008-27-0_hbm3.csv`.

Measured ceiling: copy 2,989 GB/s, read 3,177 GB/s (vendor figure 3,350 GB/s, so 89% and 95%).

Median microseconds, warm, with GB/s of K and V in brackets:

| B | L | Triton A manual | Triton A fp16 dot | Triton A fp32 dot | Triton B fp16 dot | PyTorch grouped | PyTorch expanded | FlashInfer paged |
|---|---|---|---|---|---|---|---|---|
| 1 | 2,048 | 67 (62) | 67 (62) | 67 (62) | 69 (60) | 34 (123) | 33 (128) | 28 (151) |
| 1 | 131,072 | 507 (529) | 96 (2,797) | 261 (1,029) | 117 (2,285) | 1,103 (243) | 344 (779) | 104 (2,574) |
| 16 | 8,192 | 507 (530) | 97 (2,767) | 246 (1,092) | 97 (2,756) | 96 (2,786) | 343 (783) | 104 (2,570) |
| 64 | 8,192 | 1,915 (561) | 346 (3,106) | 921 (1,166) | 348 (3,083) | 389 (2,759) | 1,347 (797) | 499 (2,150) |
| 64 | 32,768 | 7,595 (565) | 1,353 (3,174) | 3,605 (1,192) | 1,360 (3,158) | 1,489 (2,885) | n/a | 1,943 (2,210) |
| 256 | 8,192 | 7,321 (587) | 1,344 (3,195) | 3,606 (1,191) | 1,403 (3,062) | 1,573 (2,730) | n/a | 1,917 (2,241) |

Reading:

- **The fp16 `tl.dot` mode is at the read ceiling again**: 3,174 GB/s against 3,177. It is
  1.1 times faster than grouped PyTorch attention and 1.4 times faster than FlashInfer's paged
  decode at B = 64, L = 32,768. The lead is smaller than on the H200 (1.5 and 1.8 times)
  because the H100's memory is slower, so the baselines are closer to the ceiling.
- **The two compute-bound modes run at the same speed on the H100 and the H200**, to within
  1%: manual 7,595 against 7,596 us, fp32 `tl.dot` 3,605 against 3,626 us. The two GPUs have
  the same processor design and differ in memory. A mode that is limited by arithmetic cannot
  tell them apart; a mode limited by memory can (1,353 against 1,007 us). This is the cleanest
  evidence in the project for which mode is bound by what.
- **Three GPUs, one picture.** The manual mode moves K and V at 511, 565 and 565 GB/s on the
  L40S, H100 and H200, whose read ceilings are 757, 3,177 and 4,476 GB/s. The fp16 `tl.dot`
  mode moves it at 759, 3,174 and 4,265 GB/s: always the ceiling.
- **P7 holds for the three GPUs measured**: the order at large sizes is H200, H100, L40S, the
  order of memory bandwidth. The A100 is still needed for the prediction as written.
- **P5 on the H100:** expanded PyTorch attention is 3.5 to 3.9 times slower than the fp16
  mode; grouped is within 1.2 times at large batch, and again slow at batch 1 with a long
  context (1,103 us at L = 131,072).
- **The paged kernel costs 0 to 4%** against the contiguous one in fp16 mode at batch 16 and
  above, and 22% at B = 1, L = 131,072 (117 against 96 us).
- **Small sizes** are unchanged: 50 to 67 us for the Triton arms against 25 to 34 us for
  PyTorch and FlashInfer.
- **CUDA v3** at B = 1, L = 131,072: 7.7 ms (35 GB/s), the same as on the H200.

**torch.compile.** Job 17676642, commit 47cf29e, 39 tests passed, 0 errors, 0 recompiles, no
thermal flag (44 to 49 C). Random weights, batch 1, median ms. File:
`bench/results/compile/20261228_082529_atl1-1-03-008-27-0_hbm3.json`.

| L | eager | static | compiled, default | compiled, reduce-overhead |
|---|---|---|---|---|
| 16 | 9.48 | 9.35 | 2.67 | 1.70 |
| 128 | 9.56 | 9.34 | 2.88 | 1.72 |
| 512 | 9.61 | 9.52 | 2.90 | 1.74 |
| 2,048 | 9.64 | 9.16 | 2.80 | 1.87 |

Kernels per step from the separate profiled run
(`bench/results/compile/profiled/20261228_082957_..._hbm3.json`): eager 891, compiled 161,
reduce-overhead one graph launch. These are the H200's counts exactly.

Reading: compiling gives 3.3 times and CUDA graphs a further 1.6 times. The memory floor of a
step on this GPU is about 2.4 GB / 3,177 GB/s = 0.76 ms, so the pattern across three GPUs is
consistent: the further the compiled step is above its floor, the more CUDA graphs help
(L40S: floor 3.1 ms, compiled 4.4, gain 6%; H100: floor 0.76, compiled 2.9, gain 1.6 times;
H200: floor 0.54, compiled 2.8, gain 1.8 times). The profiled run again shows the profiler's
side effect: eager is 9.5 ms in its first cell and 12.8 ms in every later one.

**Old driver-check jobs.** 17657024 (A100) and 17657026 (H100), submitted on 2026-12-25 from
the first clone, also finished (5 and 3 seconds). They were superseded long ago.

### 2026-12-30: hardware counters on the A100 (first A100 result)

Job 17675971 started after about 4.4 days in the queue and ran 71 seconds on node
`atl1-1-01-002-10-0` (A100 80GB PCIe; files are tagged `pcie`). Exit 0 for all three modes.
Same case as the H200 run: B = 16, L = 8,192, BLOCK_N 64, 4 warps, one launch under
`ncu --set full`. Reports: `bench/results/triton_attn/ncu/20261230_105341_pcie_B16_L8192/`.

| Counter (partial kernel) | Manual fp32 | `tl.dot` fp32 | `tl.dot` fp16 |
|---|---|---|---|
| Duration under the profiler | 1,450 us | 734 us | 174 us |
| DRAM throughput, share of peak | 9.7% | 19.1% | 80.4% |
| Registers per thread | 253 | 168 | 60 |
| Theoretical occupancy | 12.5% | 18.75% | 50% |

Reading:

- **The same picture as on the H200**, counter for counter: the manual mode needs about 250
  registers per thread and reaches 12.5% occupancy; the fp16 `tl.dot` mode needs 60 and
  reaches 50%. The compiled code is the same shape on both GPU generations.
- **The fp16 mode uses 80% of the A100's DRAM transfer rate**, against 73% on the H200. It is
  memory-bound on the A100 too.
- **The manual mode is 8 times slower than the fp16 mode even on the A100**, and uses under
  10% of the DRAM rate. So on the A100 the three modes do not tie either. P1 named the A100
  and is wrong there, unless the timing sweep (still queued) disagrees with the profiler's
  single-launch durations. Durations under the profiler are not benchmark numbers; the sweep
  gives those.
- The manual mode is 2.4 times slower on the A100 than on the H200 (1,450 against 609 us
  under the profiler). It is compute-bound on both, and the A100 is the older, slower
  processor.

The A100 sweep (17675972) and the A100 torch.compile run (17676641) are still pending.

### 2026-12-30: A100 sweep (fourth GPU type; the kernel sweep is now complete)

Job 17675972, node `atl1-1-01-002-18-0` (A100 80GB PCIe; files tagged `pcie`), commit 13b085c,
17 minutes after about 4.5 days in the queue. 133 + 187 tests passed, 0 errors. Verdict:
clean. Temperature 41 to 72 C, no throttle flag of any kind, ceiling identical at start and
end. File: `bench/results/triton_attn/20261230_151702_atl1-1-01-002-18-0_pcie.csv`.

Measured ceiling: copy 1,677 GB/s, read 1,753 GB/s (vendor figure for the 80 GB card
2,039 GB/s, so 82% and 86%).

Median microseconds, warm, with GB/s of K and V in brackets:

| B | L | Triton A manual | Triton A fp16 dot | Triton A fp32 dot | Triton B fp16 dot | PyTorch grouped | PyTorch expanded | FlashInfer paged |
|---|---|---|---|---|---|---|---|---|
| 1 | 2,048 | 77 (55) | 78 (54) | 78 (54) | 81 (52) | 49 (85) | 53 (79) | 48 (87) |
| 1 | 32,768 | 343 (196) | 86 (780) | 181 (370) | 88 (762) | 66 (1,024) | 185 (362) | 61 (1,092) |
| 1 | 131,072 | 1,333 (201) | 179 (1,498) | 685 (392) | 191 (1,402) | 191 (1,402) | 677 (397) | 187 (1,432) |
| 16 | 8,192 | 1,046 (257) | 172 (1,560) | 514 (522) | 178 (1,507) | 183 (1,464) | 1,057 (254) | 198 (1,358) |
| 64 | 8,192 | 3,323 (323) | 630 (1,705) | 1,726 (622) | 650 (1,651) | 1,071 (1,002) | 4,027 (267) | 771 (1,393) |
| 64 | 32,768 | 13,252 (324) | 2,485 (1,728) | 6,846 (627) | 2,573 (1,669) | 4,145 (1,036) | n/a | 3,012 (1,426) |
| 256 | 8,192 | 12,355 (348) | 2,402 (1,788) | 6,328 (679) | 2,487 (1,727) | 4,020 (1,068) | n/a | 2,928 (1,467) |

Reading:

- **The fp16 `tl.dot` mode is at the read ceiling on the A100 as well**: 1,728 to 1,788 GB/s
  against 1,753. At batch 64 and above it is 1.7 times faster than grouped PyTorch attention
  and 1.2 times faster than FlashInfer's paged decode. At batch 16 and below the three are
  within 20%.
- **P1 is wrong on the A100, the GPU it named.** The modes do not tie: manual is 5.3 times
  slower than fp16 `tl.dot` and fp32 `tl.dot` is 2.8 times slower. The timing sweep confirms
  what the hardware counters showed this morning.
- **The compute-bound modes are slower on the A100 than on the H100 and H200** (manual 324
  against 565 GB/s; fp32 `tl.dot` 627 against 1,190). That is the older processor. Across the
  four GPUs the manual mode's rate is 324, 511, 565, 565 GB/s (A100, L40S, H100, H200) while
  the read ceiling is 1,753, 757, 3,177, 4,476: the manual rate follows the processor, not the
  memory. The fp16 mode's rate is 1,728, 759, 3,174, 4,265: the memory, every time.
- **The L40S is the only GPU where the manual mode comes close to the ceiling**, and it is the
  one with the slowest memory and a high fp32 peak. That is why P1 looked right
  there.
- **Small sizes cost more on the A100 node**: 57 to 78 us for the Triton arms and 43 to 49 us
  for PyTorch and FlashInfer (25 to 34 us on the other nodes). Launch overhead is host work,
  so this is probably the node's CPU. The gap between Triton and the others (about 30 us) is
  the same as elsewhere.
- **The paged kernel costs 3 to 7%** against the contiguous one in fp16 mode.
- **CUDA v3** at B = 1, L = 131,072: 9.3 ms (29 GB/s).

**The remaining predictions, settled.**

- **P2 (overhead-bound region and crossover on the A100): roughly right.** Batch 1 is flat at
  77 to 78 us from L = 512 to 8,192; the guessed overhead of 50 us was low by half. With
  78 us of overhead and the measured ceiling, the time to read K and V equals the overhead at
  about 67,000 tokens (78 us x 1,753 GB/s / 2,048 bytes per token). The prediction said
  40,000. In the data, the time has risen 10% at 32,768 tokens and 2.3 times at 131,072.
- **P3: right on all four GPUs.** Copy reaches 76 to 89% of the vendor figure and read 86 to
  95%. Kernel A in fp16 mode is within 1.05 times of the measured read ceiling everywhere.
- **P4: cause right, size wrong.** 9.3 ms on the A100 against a predicted 1 to 3 ms and a
  floor of 153 us.
- **P5 on the A100: right.** Expanded attention is 6.1 to 6.7 times slower than the fp16 mode
  at large sizes (more than the 4 times its extra bytes explain), and grouped is within 1.7
  times.
- **P6 (splitting helps only below about B = 13 on the A100): not tested.** The sweep lets the
  wrapper choose the split count by a rule built on the same reasoning (16 splits at B = 1, 7
  at B = 4, 2 at B = 16, 1 from B = 64), so it cannot confirm or refute the rule. A sweep over
  split counts at fixed sizes would. It is the one prediction this study leaves open.
- **P7: right.** At B = 64, L = 32,768 in fp16 mode: H200 1,007 us, H100 1,353, A100 2,485,
  L40S 5,656. That is the order of memory bandwidth, and the L40S is last although it has the
  highest fp32 peak of the three GPUs the prediction named.

### 2026-12-31: torch.compile on an A100 (last planned run)

Job 17676641, commit 47cf29e, node `atl1-1-02-018-25-0`. 39 tests passed, 0 errors, 0
recompiles, 0 graph breaks. Random weights, batch 1, median ms. File:
`bench/results/compile/20261231_050643_atl1-1-02-018-25-0_a100-pcie-40gb.json`.

**This node has the 40 GB A100, not the 80 GB one the kernel sweep ran on.** The job asked for
"an A100" and the scheduler chose. The two differ in memory speed (vendor figures 1,555 and
2,039 GB/s), so the read ceiling measured in the kernel sweep (1,753 GB/s) does not carry
over to this node. No ceiling was measured on a 40 GB A100.

| L | eager | static | compiled, default | compiled, reduce-overhead |
|---|---|---|---|---|
| 16 | 13.91 | 13.36 | 3.70 | 2.95 |
| 128 | 13.88 | 13.25 | 4.02 | 2.99 |
| 512 | 13.80 | 13.28 | 4.02 | 3.07 |
| 2,048 | 13.80 | 13.23 | 3.97 | 3.34 |

Kernels per step from the separate profiled run
(`bench/results/compile/profiled/20261231_051210_..._a100-pcie-40gb.json`): eager 891,
compiled 145 (the L40S's count; the H200 and H100 give 161).

Reading:

- **Compiling gives about 3.5 times, and CUDA graphs a further 1.2 to 1.35 times.** The gain
  from CUDA graphs sits between the L40S (6%) and the H100 (1.6 times), which is where the
  A100's memory speed sits.
- **The floor here is an estimate, not a measurement.** 2.4 GB at the 40 GB card's vendor
  figure is 1.5 ms; at the 88% of vendor that reads reached on other GPUs it is about 1.8 ms.
  The reduce-overhead step (3.0 ms) is therefore roughly 1.7 to 2 times its floor. That fits
  the pattern from the other three GPUs: the closer the compiled step is to its floor, the
  less CUDA graphs add.
- **Eager is 13.8 ms here against 9.5 ms on the other three GPUs.** Eager is limited by the
  CPU launching 891 kernels, so the likely cause is a slower host CPU on this older node. I
  did not record the CPU model, so that is an inference. It matches Benchmark 1's 12.6 ms,
  which was also measured on an A100 node. The compiled modes, which launch far fewer
  kernels, are much less affected.
- The profiled run shows the profiler's side effect again (eager 13.7 ms in its first cell,
  17.3 to 17.6 ms afterwards), so only the unprofiled file is used for times.

Every planned run is now done. Left open: prediction P6 (no split-count sweep was run), and a
`torch.compile` run with the real checkpoint instead of random weights.

### 2026-12-31: split-count sweep on an A100 (prediction P6 tested)

The main sweep could not test P6 because the wrapper chose the split count. A new script,
`bench/bench_splits.py`, fixes the size and forces 1, 2, 4, 8 and 16 splits in turn. Submitted
on all four GPU types (jobs 17984982 H200, 17984984 L40S, 17984985 H100, 17984986 A100). The
A100 job ran first.

Job 17984986, commit eb26c53, node `atl1-1-02-018-31-0`, **A100 40 GB** (108 SMs). 63 tests
passed, 0 errors, 42 to 71 C, power-cap flag only. Every split count matches the single-split
output to 8e-6. Files: `bench/results/triton_attn/splits/20270101_000316_..._a100-pcie-40gb.csv`
and `.json` (the node's clock reads 2027-01-01 UTC). Median us; "programs" is B x 8 x splits.

fp16 `tl.dot` mode (the default), L = 32,768:

| B | 1 split | 2 | 4 | 8 | 16 | best against 1 split |
|---|---|---|---|---|---|---|
| 1 | 306 | 161 | 87 | 84 | 83 | 3.7x |
| 2 | 306 | 163 | 109 | 110 | 108 | 2.9x |
| 4 | 307 | 206 | 204 | 201 | 202 | 1.5x |
| 8 | 406 | 405 | 387 | 392 | 389 | 1.05x |
| 16 | 785 | 751 | 756 | 744 | 750 | 1.06x |
| 64 | 2,958 | 2,928 | 2,917 | 2,928 | 2,951 | 1.01x |

Manual fp32 mode, L = 32,768:

| B | 1 split | 2 | 4 | 8 | 16 | best against 1 split |
|---|---|---|---|---|---|---|
| 1 | 2,997 | 1,495 | 756 | 384 | 345 | 8.7x |
| 4 | 3,009 | 1,500 | 1,338 | 1,049 | 880 | 3.4x |
| 8 | 3,013 | 2,661 | 2,083 | 1,759 | 1,731 | 1.7x |
| 16 | 5,469 | 4,189 | 3,504 | 3,444 | 3,307 | 1.65x |
| 32 | 8,326 | 6,993 | 6,876 | 6,588 | 6,563 | 1.27x |
| 64 | 13,904 | 13,749 | 13,158 | 13,092 | 13,045 | 1.07x |

fp16 mode at short contexts (all batch sizes up to 16 behave alike):

| L | 1 split | 2 or more splits |
|---|---|---|
| 2,048 | 63 us | 75 to 84 us |
| 8,192, B = 1 | 81 us | 75 us at 4 or more |

Reading:

- **P6: right that the gain fades as the batch grows, wrong about where and why.** It named
  one threshold, the SM count (B of about 13 on an A100). The threshold depends on what
  limits the kernel, and the two modes sit on opposite sides of the prediction.
- **fp16 mode stops gaining earlier, at about 64 programs (B = 8), not 108.** This mode is
  limited by memory. At B = 4 two splits (64 programs) already move K and V at 1,300 GB/s
  against a ceiling of 1,483 measured on this node. Once memory is saturated, more programs
  have nothing to add, even with SMs still free.
- **Manual mode keeps gaining well past the SM count**: 1.65 times at B = 16 (128 programs
  at one split) and 1.27 times at B = 32. This mode is limited by arithmetic, and an SM runs
  several programs at once, so "one program per SM" is not full. Nsight Compute showed 12.5%
  occupancy for this mode, which is the room the extra programs use.
- **Splitting a short context costs time.** The combine step is a second kernel launch, about
  12 us. At L = 2,048 that is a 19% loss at every batch size, with nothing gained.
- **The wrapper's rule is therefore wrong in two places.** At L = 2,048 and B = 1 it picks 8
  splits where 1 is best (75 against 63 us). That is part of the small-size gap to PyTorch
  recorded in the main sweep. In manual mode at B = 16 it picks 2 where 16 is 1.27 times
  faster than 2. The large-batch headline numbers are unaffected: at B = 64 the best split
  count is within 1% (fp16) and 7% (manual) of one split.
- **No change to the rule yet.** This is one GPU. I will look at the other three before
  changing a default.

**A gap in the previous entry closes.** This node is the same 40 GB A100 type as the
`torch.compile` run, and its read ceiling is now measured: 1,483 GB/s (copy 1,389). The
memory floor for a decode step on that card is 2.4 GB / 1,483 GB/s = 1.6 ms, inside the 1.5
to 1.8 ms estimated before. The reduce-overhead step (3.0 ms) is 1.9 times its floor.

**Correction to what I told the user.** I said the real-weight `torch.compile` run needed a
Hugging Face login. It does not: the Llama 3.2 1B checkpoint is already in the shared models
folder (`$STORE/models/Llama-3.2-1B-Instruct`, downloaded 2026-12-25). Job 17985002 (H200)
runs the benchmark against it with `--weights`.

### 2026-12-31: split-count sweep on an H100, and a correction to the A100 reading

Job 17984985, commit eb26c53, node `atl1-1-03-010-1-0`, H100 80 GB (132 SMs). 63 tests
passed, 0 errors, 43 to 60 C, power-cap flag only, read ceiling 3,107 GB/s. Files:
`bench/results/triton_attn/splits/20270101_004540_atl1-1-03-010-1-0_hbm3.csv` and `.json`.

L = 32,768, median us:

| B | fp16, 1 split | fp16, best | gain | manual, 1 split | manual, best | gain |
|---|---|---|---|---|---|---|
| 1 | 216 | 91 (8 splits) | 2.4x | 1,979 | 136 (16) | 14.6x |
| 4 | 214 | 102 (4) | 2.1x | 1,990 | 491 (16) | 4.1x |
| 8 | 226 | 184 (4) | 1.2x | 1,992 | 974 (16) | 2.0x |
| 16 | 356 | 356 (1) | none | 1,993 | 1,916 (16) | 1.04x |
| 32 | 697 | 697 (1) | none | 3,904 | 3,737 (16) | 1.04x |

Short contexts, fp16 mode: 69 us with one split against 91 us with any more at L = 2,048;
78 against 91 us at L = 8,192. Splitting costs 12 to 23 us there and gains nothing.

Reading:

- **On the H100, P6 is right.** The prediction puts the threshold where B x 8 reaches the SM
  count, B of about 16 for 132 SMs. In both modes the gain is large at B = 8 and gone at
  B = 16. The manual mode shows it most plainly: 8 sequences with 2 splits (128 programs)
  take 1,006 us, and 4, 8 or 16 splits take the same.
- **This contradicts part of what I wrote for the A100.** There the manual mode still gained
  1.65 times at B = 16, and I explained it by saying an SM runs several programs at once, so
  extra programs use spare room. On the H100 the same mode gains nothing past one program per
  SM, so that explanation is not general. I do not know why the A100 differs. Two candidates,
  neither tested: the autotuner may pick different settings there, and the A100 time doubles
  from B = 8 to B = 16 at one split (3,013 to 5,469 us) where the H100 time does not move
  (1,992 to 1,993), which suggests the A100 is short of something other than SMs.
- **What holds on both GPUs:** splitting helps a lot at small batch and long context; it
  costs time at short context; and at B = 64 it changes nothing worth having.
- **The wrapper's rule splits too eagerly at short contexts on both GPUs.** On the H100 it
  picks 16 splits at B = 1, L = 8,192 where one is 15% faster.

P6 verdict so far: right on the H100, threshold wrong on the A100. Two GPUs still to come.

### 2026-12-31: torch.compile with the real Llama 3.2 1B weights (H200)

Every earlier `torch.compile` run used random weights. Job 17985002 repeats the benchmark
with the real checkpoint (`--weights $STORE/models/Llama-3.2-1B-Instruct`). Commit eb26c53,
node `atl1-1-02-012-2-0`, H200. 39 tests passed, 0 errors, 0 recompiles, 0 graph breaks,
one graph. File: `bench/results/compile/20270101_010145_atl1-1-02-012-2-0_h200.json`.

| L | eager | static | compiled, default | compiled, reduce-overhead | largest logit difference from eager | top token matches |
|---|---|---|---|---|---|---|
| 16 | 9.41 | 9.25 | 2.62 | 1.50 | 0.031 | yes |
| 128 | 9.51 | 9.19 | 2.83 | 1.51 | 0.031 | yes |
| 512 | 9.54 | 9.43 | 2.83 | 1.54 | 0.016 | yes |
| 2,048 | 9.54 | 9.12 | 2.74 | 1.66 | 0.020 | yes |

Times in ms. The difference column is the largest absolute difference over 16 consecutive
steps with the position advancing; the largest logits are 5 to 8 in size.

Reading:

- **The times are the random-weight times.** The earlier H200 runs gave 9.4 to 9.5, 2.62 to
  2.82 and 1.51 to 1.67 ms. Speed does not depend on the weight values, as assumed.
- **The compiled step computes the same thing with real weights.** The top token matches
  eager in every cell, and the logits differ by at most 0.04 on values of 5 to 8, which is
  fp16 rounding from a different order of operations.
- **What this does not show:** a long free-running generation compared token by token. The
  check covers one decode step per cell plus 16 following steps fed the same inputs as eager.
- Kernels per step from the profiled run are unchanged: 891 eager, 161 compiled.

### 2026-12-31: split-count sweep on an H200, and the split rule changed

Job 17984982, commit eb26c53, node `atl1-1-02-012-2-0`, H200 (132 SMs). 63 tests passed, 0
errors, 37 to 51 C, power-cap flag only, read ceiling 4,572 GB/s. Files:
`bench/results/triton_attn/splits/20270101_010118_atl1-1-02-012-2-0_h200.csv` and `.json`.

L = 32,768, median us:

| B | fp16, 1 split | fp16, best | gain | manual, 1 split | manual, best | gain |
|---|---|---|---|---|---|---|
| 1 | 220 | 65 (16 splits) | 3.4x | 2,006 | 136 (16) | 14.8x |
| 4 | 221 | 72 (16) | 3.1x | 2,013 | 487 (16) | 4.1x |
| 8 | 223 | 129 (4) | 1.7x | 2,008 | 949 (16) | 2.1x |
| 16 | 269 | 250 (4) | 1.08x | 2,002 | 1,862 (16) | 1.07x |
| 32 | 519 | 499 (8) | 1.04x | 3,892 | 3,646 (16) | 1.07x |

- **P6 is right on the H200 too.** The gain is large at B = 8 and nearly gone at B = 16, the
  batch at which B x 8 reaches the 132 SMs. The manual-mode times equal the H100's to within
  2%, as they did in the main sweep.
- **Verdict on P6 with three GPUs in: right on the H100 and H200; on the A100 the threshold
  is off** (earlier in fp16 mode, later in manual mode), cause unknown.

**Short contexts, fp16 mode, one split against the best of 2 to 16 splits (us):**

| GPU | L = 2,048 | L = 8,192, B = 1 | L = 8,192, B = 8 |
|---|---|---|---|
| H200 | 54 against 65 | 59 against 65 | 61 against 72 |
| H100 | 69 against 91 | 78 against 91 | 79 against 102 |
| A100 (40 GB) | 64 against 75 | 81 against 75 | 106 against 108 |

One split wins in every cell but one (A100, L = 8,192, B = 1, where 4 or more splits are 8%
faster). The old rule chose 8 to 16 splits in these cells.

**Change made (commit dd93514).** `choose_splits` now returns 1 in fp16 mode when the context
is shorter than 16,384 tokens (`MIN_SPLIT_CONTEXT_FP16`). The manual mode keeps the old rule,
because it gains from splitting at every length measured (1.9 times at L = 2,048 on the
H200). The threshold of 16,384 is an interpolation: the sweep measured 8,192 (one split wins)
and 32,768 (splitting wins 2 to 3.7 times) and nothing between. Job 17986822 (H200) reruns
the fp16 sweep with L = 16,384 added to check it. The fp32 `tl.dot` mode was not in the
sweep and keeps the old rule.

**What this changes in recorded numbers.** The main sweep's small-size fp16 cells (batch up
to 16 at L of 8,192 and below) were measured with the old rule and are 11 to 23 us slower
than the kernel now is. They are left as recorded. Large-batch cells used one split already.

### 2026-12-31: the new split rule checked at 16,384 tokens (H200)

Job 17986822, commit dd93514, node `atl1-1-03-019-14-0`, H200, from a fresh clone. Kernel A
tests: 49 passed, 15 skipped (the skipped ones compare against the CUDA kernel, which this
clone did not build). Kernel B tests: 188 passed. Sweep: 0 errors, 40 to 55 C. File:
`bench/results/triton_attn/splits/20270101_014103_atl1-1-03-019-14-0_h200.csv`.

fp16 mode, one split against the best split count (us):

| L | B = 1 | B = 4 | B = 8 | B = 16 |
|---|---|---|---|---|
| 8,192 | 59 against 64 | 61 against 65 | 61 against 72 | 71 against 72 |
| 16,384 | 115 against 65 | 115 against 72 | 115 against 72 | 138 against 139 |
| 32,768 | 222 against 65 | 221 against 72 | 222 against 133 | 317 against 254 |

**The threshold holds.** At 8,192 tokens one split wins at every batch size. At 16,384
splitting wins by 1.6 to 1.8 times up to B = 8. So the crossover lies between the two, and
the rule now picks the better side at every length measured. The rule's choice at L = 2,048
and 8,192 is 1 in every cell, and it equals the measured best.

Not measured: where exactly between 8,192 and 16,384 the crossover is, and whether it sits
at the same place on the A100 and L40S.

### 2027-01-01: split-count sweep on an L40S; P6 settled on four GPUs

Job 17984984, commit eb26c53, node `atl1-1-01-004-33-0`, L40S (142 SMs). 63 tests passed, 0
errors, 43 to 71 C, power-cap flag only, read ceiling 757 GB/s. Files:
`bench/results/triton_attn/splits/20270101_041302_atl1-1-01-004-33-0_l40s.csv` and `.json`.

L = 32,768, median us:

| B | fp16, 1 split | fp16, best | gain | manual, 1 split | manual, best | gain |
|---|---|---|---|---|---|---|
| 1 | 189 | 73 (8 splits) | 2.6x | 2,191 | 145 (16) | 15.1x |
| 2 | 191 | 185 (2) | 1.03x | 2,266 | 277 (16) | 8.2x |
| 4 | 360 | 360 (1) | none | 2,268 | 545 (16) | 4.2x |
| 8 | 714 | 714 (1) | none | 2,274 | 1,071 (16) | 2.1x |
| 16 | 1,425 | 1,425 (1) | none | 2,393 | 2,051 (16) | 1.17x |

Short contexts, fp16 mode: one split wins again (55 against 72 us at L = 2,048; 61 against
71 us at L = 8,192, B = 1), so the new rule is right on this GPU too.

**The L40S explains the A100.** In fp16 mode splitting stops helping at B = 2 here, far below
the predicted B of about 17. Two sequences with one split each move K and V at 706 GB/s, and
the ceiling is 757: the memory is already full with 16 programs. The manual mode on the same
GPU follows the prediction (2.1 times at B = 8, 1.17 times at B = 16).

**P6, final.** The prediction assumed that filling the SMs is what matters. That is true only
while the kernel is limited by arithmetic. The complete rule from the four sweeps:

- Splitting helps until whichever comes first: **one program per SM, or the memory is
  saturated.**
- On fast memory (H100, H200) the SMs fill first, so the prediction's threshold holds in
  both modes: gain at B = 8, none at B = 16.
- On slower memory the fp16 mode saturates memory first: at B = 2 on the L40S (757 GB/s) and
  at about B = 8 on the 40 GB A100 (1,483 GB/s).
- The manual mode is limited by arithmetic everywhere, so it follows the SM threshold on the
  L40S, H100 and H200.
- **One thing stays unexplained:** the manual mode on the A100 still gains 1.65 times at
  B = 16 and 1.27 times at B = 32, past one program per SM. No other GPU does this.

So P6 is **right where the kernel is compute-bound and wrong where it is memory-bound**, and
the same roofline split that decided P1 decides this one.

**Open items now closed.** P6 is tested; the real-weight `torch.compile` run is done; the 40 GB
A100 ceiling is measured. Still not done: a long free-running generation compared token by
token between eager and compiled, and the cause of the A100 manual-mode behaviour above.
