# RTX 4090 BF16 training, inference and Flex parity

On 20 December 2026, the 25M BPE model trained at **70,770 targets/s** on
the RTX 4090. The original CUDA build reached 24,993 on the same host.
The Arc B580 reached 21,884 with the same timing code, tokens and model.
The CUDA change took its lead over Arc from 1.14× to 3.23×.

The [training](cuda-bf16-training.csv), [inference](cuda-bf16-inference.csv)
and [Flex parity](cuda-bf16-parity.csv) tables contain one row per run.
`legacy` identifies the 1,024-entry tokenizer. `primary` marks the original
benchmark sequence, `repeat` a fresh process with the same settings and
`extra` a supplementary case. The inference medians use `primary` and
`pair-1` through `pair-4`. Blank CUDA memory fields indicate Arc runs or
runs without memory sampling. Relative L2 columns are fractions.

## Where the time went

The [BF16 trainer](../src/train/loop_runner.rs) clips each parameter
tensor to an L2 norm of at most 1 before the AdamW update. The B580
already had a [two-pass matrix reduction](arc-bf16-benchmarks.md#what-changed-in-gradient-clipping).
CUDA flattened the squared gradient into one long vector.
In this build, [Burn selects the unit reduction](../stack/burn/crates/burn-cubecl/src/kernel/reduce/base.rs).
[CubeK assigns work by output count](../stack/cubek/crates/cubek-reduce/src/routines/unit.rs).
Producing one sum left a single worker accumulating millions of f32 terms.
The corresponding kernel accounted for 107.20 of 113.77 ms of optimizer
GPU time in a traced 25M update, across 86 calls.

The [optimizer](../stack/burn/crates/burn-optim/src/grad_clipping/base.rs)
now sums squares within each row on native CUDA, then sums those row
totals. The number of active workers in the first pass scales with the
row count. One coefficient still applies to the entire matrix. The change
only affects rank-two gradients under `NormSingleAxis`. Vector gradients,
ordinary `Norm`, the Arc device check, Flex and ROCm keep their prior paths.

With a seeded 1,408 × 3,840 gradient, the original CUDA calculation left
a norm of 1.00024946 after clipping. The fixed result was 0.99999966 and
Flex gave 1.00000116, measured in f64 from the returned elements.
The isolated CUDA operation fell from 25.39 to 0.22 ms. All eight matrix
probes reproduced identical values on a second call, including odd dimensions,
a single column and gradients below the threshold.

### Milliseconds per update

Separate runs synchronized the GPU at each boundary. Forward includes
batch construction and loss. Backward includes gradient collection.
Optimizer includes clipping and AdamW. Times exclude final loss readback.
The original profiles averaged 12, 10 and 5 warmed updates respectively.
The fixed profiles averaged 10 per size. Profiling adds overhead, so the
throughput measurements below used only the normal end-of-step sync.

| Model | Forward before → after | Backward before → after | Optimizer before → after |
| --- | ---: | ---: | ---: |
| 25M | 12.73 → 12.77 | 40.53 → 40.54 | 111.19 → 7.11 |
| 100M | 27.49 → 27.42 | 72.23 → 72.01 | 418.23 → 11.41 |
| 350M | 74.99 → 74.68 | 181.65 → 181.98 | 1,474.05 → 36.49 |

Backward now accounts for most of the step. Its three largest matrix
multiplication groups took 19.71 of 41.71 ms in the 25M trace.
Clipping stayed enabled in every reported training benchmark.

## Training throughput

Both builds ran sequentially on one Runpod Secure Cloud RTX 4090 with
24,564 MiB, NVIDIA driver 595.112.13 and CUDA 12.8.93. The baseline was
the original binary built from `10fbcf965e41c32f63002fc910179ce7543a5352`
with an isolated benchmark entry point. The fixed build used the optimizer
from `9c454dbf6f2f12b5c0b3ff9df56e2b23871e3b9b` with the same entry point
and release settings. Input and binary SHA-256 checks preceded the
comparison. Arc used the same benchmark with a Vulkan device selector.

The 8,192-entry vocabulary runs used short prefixes of the curated
Gutenberg data. Timing counts next-token targets, including forward, loss,
backward, clipping, AdamW and loss readback. Six warmup steps preceded
24 timed steps of 32 × 128 targets. Models used 10% native dropout, a
constant learning rate of 0.0001 (0.00005 at 350M), weight decay 0.1 and
one batch per step. BPE and hybrid process different amounts of text for
the same number of targets.

| Model | Parameters | Tokenizer | Original CUDA/s | Fixed CUDA/s | Speedup | Fixed repeat/s | Peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 25M | 25,309,952 | BPE | 24,993 | 70,770 | 2.83× | 70,741 | 5,230 |
| 25M | 25,309,952 | Hybrid | 25,002 | 70,587 | 2.82× | 70,830 | 5,360 |
| 100M | 96,496,640 | BPE | 7,950 | 37,288 | 4.69× | 37,249 | 11,476 |
| 350M | 340,336,000 | BPE | 2,370 | 14,139 | 5.97× | 14,130 | 22,816 |

Each repeat used a fresh process and reproduced the printed loss at every
step. The 25M hybrid Arc run reached 21,661 targets/s. The larger batch-32
models ran only on CUDA. Peak MiB is the highest device-wide sample across
the two fixed runs, including warmup, sampled at 100 ms. Sampling can miss
short peaks. The two 350M peaks were 21,080 and 22,816 MiB. **Batch 16**
reached 13,228 targets/s at 19,568 MiB, retaining 94% of batch-32 speed.

### Earlier 1,024-entry vocabulary shapes

These runs used the [original Arc model sizes](arc-bf16-benchmarks.md),
the same Rust text on each GPU, batch 2, context 128, six warmup steps
and 28 timed steps. The Arc figures here are fresh measurements. These
models have one more layer than the 8,192-entry versions.

| Model | Arc/s | Original CUDA/s | Fixed CUDA/s | CUDA speedup | Fixed vs Arc | Fixed MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25M | 3,588 | 2,102 | 12,503 | 5.95× | 3.48× | 876 |
| 100M | 2,290 | 570 | 9,007 | 15.79× | 3.93× | 2,186 |
| 350M | 823 | 165 | 3,399 | 20.59× | 4.13× | 6,624 |

## Inference

Clipping runs only during training. The BPE table gives medians from
the initial pair of runs and four more pairs with alternating build order.
Each process timed eight forward batches of 2 × 128 with full logit
readback, then three 64-token prompts with 32 cached greedy steps each,
after warmup. Rates count tokens per second on initialized weights.
Memory is the peak sampled during the primary fixed run.

| Model | Forward before → after | Prefill ms before → after | Cached before → after | MiB |
| --- | ---: | ---: | ---: | ---: |
| 25M | 28,446 → 27,191 | 4.31 → 3.83 | 252.4 → 247.2 | 530 |
| 100M | 32,407 → 31,771 | 4.82 → 6.37 | 217.0 → 209.4 | 846 |
| 350M | 14,969 → 15,015 | 10.95 → 10.95 | 96.6 → 97.1 | 1,876 |

Short inference measurements varied. At 100M, forward ran at 27,169–35,318
before and 22,404–35,088 after. Cached decode medians shifted by −2.0%,
−3.5% and +0.5%. These samples establish no consistent inference gain.
The 25M hybrid probe reached 254.6 cached tokens/s. For the 1,024-entry
models, fixed CUDA reached 255.8, 202.3 and 96.9 cached tokens/s, compared
with 75.2, 54.7 and 28.1 on Arc.

## Numerical checks

Each backend received checked copies of the same seed-47 Flex master
weights. One dropout-free update used 256 prediction targets. The cache
check used 64 prefill positions and 16 teacher-forced steps after that
update. The loss column is an absolute difference. Other errors are relative
L2 over all elements, including every parameter gradient and update.
Each Flex self-comparison returned zero. The three BPE comparisons repeated
to printed precision in fresh CUDA processes.

| Model | Vocabulary | Loss | Logits | Gradients | AdamW deltas | Cached logits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Limits](../src/model/bf16_tests.rs) | | <0.001 | <1% | <2% | <5% | <2% |
| 25M | 1,024 | 0.000088 | 0.472% | 0.389% | 1.546% | 0.581% |
| 100M | 1,024 | 0.000171 | 0.527% | 0.431% | 1.647% | 0.556% |
| 350M | 1,024 | 0.000510 | 0.563% | 0.477% | 1.641% | 0.640% |
| 25M | 8,192 BPE | 0.000029 | 0.503% | 0.362% | 1.700% | 0.643% |
| 25M | 8,192 hybrid | 0.000291 | 0.477% | 0.351% | 1.505% | 0.593% |
| 100M | 8,192 BPE | 0.000907 | 0.510% | 0.417% | 1.662% | 0.617% |
| 350M | 8,192 BPE | 0.000826 | 0.571% | 0.498% | 1.812% | 0.643% |

All seven comparisons passed. With lowest-ID tie breaking on both sides,
26 of 2,352 teacher-forced choices differed. In 25 cases the two candidates
tied for first on at least one backend. The sole strict rank reversal also
occurred before the fix on the 350M, 1,024-entry input, before any clipping.
All 693 free-running token IDs matched Flex across 21 prompts, including
the first prediction per prompt. These initialized models often repeated.

The ordinary CLI separately trained the 25M BPE model for seven updates,
saved it and reloaded it for 2,048 validation targets. Cross-entropy
rounded to 8.7825 on CUDA and Flex. Perplexity was 6,519.1377 on CUDA
and 6,519.4736 on Flex. A local replay verified all four checkpoint file
hashes and reproduced the cloud Flex metrics. All three decoded 32-token
completions matched byte for byte. These short checks do not establish
long-run convergence.

## Reproducing the hardware tests

The production build used Rust 1.96.1 with the locked dependencies.
The test executable also enables WGPU and Vulkan because existing
application tests reference WGPU devices even when filtered out. The
three ignored CUDA tests explicitly select CUDA device 0.

```sh
export CUDARC_CUDA_VERSION=12080
cargo build --locked --release --no-default-features --features flex,rayon,simd,cuda
cargo test --locked --release --no-default-features --features flex,rayon,simd,cuda,wgpu,vulkan \
  model::bf16_tests::bf16_cuda -- --ignored --test-threads=1 --nocapture
```

All three CUDA tests passed on the 4090, including the large clipping
case, dropout modes and the seeded Flex comparison. The local default
release suite passed all 149 tests with the Arc hardware tests included.
The temporary Pod ran for about 18 minutes at $0.897/hour including disk.
The observed balance change was $0.26. The elapsed-time estimate was
$0.27. After termination the spend rate was $0.000/hour. No full-corpus
training run was started.
