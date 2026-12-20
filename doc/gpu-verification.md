# Intel Arc and AMD ROCm verification

The failures in the [initial integration report](stack-verification.md#hardware-results-before-the-gpu-fixes)
were reproduced on x86-64 Linux and retested on the same devices. The application
uses its original compiler selection, model, loss calculation and cache formats.
No dependencies, driver configuration or global environment settings changed.

## Intel Arc B580 with Mesa 26.3.2

In `dc7d769423`, CubeCL's SPIR-V compiler runs the existing wide-to-BF16
lowering pass. The old conversion of `0x80800080u32` lost a bit through an
intermediate f32 and returned `0x4f00`. The corrected result is `0x4f01`.
Enabling that pass also exposed an f64 failure. For `1.0039062500000002`
the driver's intermediate representation compared the original value to
itself after simplifying a round trip through f32. Masking the last bit of
the f32 endpoint before widening preserves the comparison. Rounding to odd
then gives the final BF16 cast enough information to return `0x3f81`.

The SPIR-V suite passed 833 tests, with 16 upstream ignores. All four BF16
tests ran on the Arc, including the expanded cases at and around halfway
points. The 33 CubeCL IR tests also passed.

## AMD integrated gfx1036 with ROCm 7.2.53211

Two independent changes are required on this host.

- `d6e21025f8` lets the HIP bindings find the versioned Linux runtime
  libraries `libamdhip64.so.7` and `libhiprtc.so.7` when the unversioned
  links are absent. HIPRTC receives the device's complete architecture
  string so it can compile without reopening the unversioned library.
- `d2d1674e04` uses `hipDeviceMallocUncached` for CubeCL device pages on
  Linux integrated gfx1036 and integrated gfx1030. The latter covers the
  same device reported under `HSA_OVERRIDE_GFX_VERSION=10.3.0`. Discrete
  gfx1030 and other architectures keep their existing allocation path.

In three paired runs of the original executable, default pages gave HIP
status 700 three times and uncached pages gave the Flex metrics three times.
Waiting for transfers alone could still produce incorrect numbers. Returning
the fixed test binary to ordinary `hipMalloc` with a process-local diagnostic
library made the first logit zero instead of `-0.040570613`. The normal
binary passed with batches 4, 1, 2, 4 and 1 on the same model. No library
shim, architecture override, disabled SDMA or serialized launches were needed
for those single-process checks. The later
[concurrency fix](bf16-convergence.md#concurrent-replay-and-fix) changes
the default copy path on this two-queue APU.

This isolates a working allocation policy for the tested APU. A standalone
copy probe did not reproduce the fault. The exact defect inside the driver
or hardware and the performance cost of uncached memory remain unmeasured.
The HIP library suite passed 713 tests with 15 upstream ignores. Ten graph,
relocation and empty-buffer tests, four C++ compiler checks and 11 HIP
binding tests passed. The separate `device_fault` test intentionally writes
1 GiB past a buffer and poisons the HIP context. It was not run.

## Numerical comparisons

The [original Flex checkpoint](stack-verification.md#numerical-comparison)
and tokenizer were held fixed. The reference was the original Flex backend.
The normal build with `--features rocm` compared 30,144 f32 logits
per device against Flex, including batches 1, 2 and 4, a separate full forward
pass and eight-token prefill followed by eight single-token steps for each KV
format. Each logit had to be finite and differ by less than `0.001`, the
existing [model parity threshold](../src/model/parity_tests.rs).

| Maximum absolute logit difference | Arc Vulkan | AMD ROCm |
| --- | ---: | ---: |
| Forward, including all batch sizes | 3.1814e-6 | 2.9802e-7 |
| f32 KV | 3.1814e-6 | 2.3842e-7 |
| f16 KV | 4.5210e-5 | 4.3333e-5 |
| int8 KV | 4.2491e-4 | 2.4214e-7 |
| q4 KV | 3.0324e-6 | 2.3842e-7 |

All logits passed. Another 2,048 signed f32 values at BF16 endpoints,
midpoints and their neighbors produced bit-identical BF16 round trips on
both GPUs and Flex. Repeat captures were byte-identical within each device,
including five native AMD processes and two using the RDNA 2 override.
The five original forward and cache buffers on both Flex and Arc still
match the pre-integration captures byte for byte. Selecting
`vulkan:discrete(0)` explicitly reproduced the default Vulkan captures.
These earlier checks covered BF16 conversions and f32 model runs.
[BF16 training and inference](#bf16-training-and-inference) below covers
the subsequent mixed-precision runs and the updated device flags.

Batch-four evaluation, batch-one evaluation and 12-token greedy generation
matched the Flex CLI output in five ROCm debug rounds, two ROCm release
rounds and two Vulkan release rounds. The ROCm debug, ROCm release and
all-feature application suites each passed all 128 tests, including the
opt-in ROCm regression. In the all-feature build, `BURN_DEVICE=flex`
selects the fallback for tests that otherwise select CUDA on this host.
The GPU tests and CLI comparisons specify the device explicitly. The default
release build passed 127 tests and matched the Flex CLI results on Vulkan
and automatic wgpu.

With `--all-features`, all 30,144 logits per GPU again passed, with maximum
errors of 0.000424773 on Arc and 0.000043333 on AMD. A strict CLI text
comparison failed on batch-four perplexity. Across three additional AMD
runs the display read 155.0785 twice and 155.0784 once, against 155.0784 on
Flex. A full-precision comparison measured one f32 step of loss difference
(0.000000477), which became 0.000076294 after exponentiation. Batch-one
metrics and greedy text matched in all three runs. The experimental fusion
and autotuning options remain opt-in.

## Flex f64-to-BF16 rounding

For every adjacent pair of positive normal finite BF16 numbers, the wide
cast probe took the exact f64 midpoint and each immediate f64 neighbor,
then repeated the three cases with the opposite sign. The expected code
was the nearest endpoint, choosing the even one at a tie. Arc and ROCm
each passed all 195,066 cases and produced identical bytes. The original
Flex f64-to-BF16 cast differed on 32,512 of these deliberately selected
inputs. This count is specific to the boundary probe.

The original Flex tensor cast used `bf16::from_f64` from `half 2.7.1`,
which discards the low 32 bits before checking for a tie. For example,
`1.0039062500000002` rounded to `1.0` as if it were exactly halfway.
The [corrected cast](../stack/burn/crates/burn-flex/src/ops/float.rs)
sets the lowest retained bit whenever any of the discarded bits is nonzero.
That input now rounds to `1.0078125`. The exact midpoint `1.00390625`
still rounds to the even endpoint `1.0`.

The regression test failed on the original cast and passed after the fix.
All 426 Flex library tests passed. The corrected Flex output matched the
saved Arc and ROCm results byte for byte across the 195,066 cases. A
separate CPU sweep checked 326,400 signed endpoints, halfway values and
their immediate neighbors, including subnormals and the overflow boundary.
Seven additional checks covered infinities, underflow and NaNs.

Repeating the 195,066 cases through Burn's device dispatch on Flex, Arc
and ROCm produced identical bytes on all three. On each backend, the
30,144 f32 model logits and the 2,048 f32-to-BF16 round trips were
byte-identical to that backend's pre-fix measurements. The default
release and ROCm builds passed 127 and 128 application tests respectively.
Burn's Flex backend suite with SIMD and Rayon passed 3,822 tests, with
35 tests and one documentation example ignored.

## Reproduce the hardware tests

Run from the repository root with the Arc as discrete device 0 and the
AMD device as HIP device 0. Check that the BF16 test actually runs on the
selected adapter. An unsupported adapter can return early.

```sh
cargo test --locked --manifest-path stack/burn/Cargo.toml -p burn-flex --lib \
  f64_to_bf16_preserves_bits_beyond_the_midpoint
CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(0)' cargo test --locked \
  --manifest-path stack/cubecl/Cargo.toml -p cubecl-wgpu --features spirv \
  --lib tests_spirv::bf16_conversion -- --nocapture
cargo test --locked --manifest-path stack/cubecl-hip/Cargo.toml -p cubecl-hip-sys
cargo test --locked --manifest-path stack/cubecl/Cargo.toml -p cubecl-hip \
  --lib --test graph --test relocation --test empty_read
cargo test --locked --features rocm --bin noctambulo-llm \
  model::parity_tests::rocm_reused_buffers_match_flex -- --ignored --exact
cargo test --release --locked --features rocm -- --include-ignored
BURN_DEVICE=flex cargo test --locked --all-features -- --include-ignored
CARGO_NET_OFFLINE=true ./tools/verify-stack.sh --workspaces
```

The last command assumes the external packages are already cached. The
audit found all 79 integrated dependencies local and checked all eight
workspace roots with Cargo metadata and dependency trees.

## BF16 training and inference

On 2026-12-17 the release CLI trained, evaluated and generated text on Flex,
Intel Arc B580 via Vulkan and AMD integrated gfx1036 via ROCm. The same
[Flex checkpoint and tokenizer](stack-verification.md#numerical-comparison)
started each run. The model has two layers, width 64, context 16, vocabulary
157, four query heads, two KV heads and 133,504 learned values. Dropout was
zero. This small fixture tests correctness and repeatability.

### What runs in BF16

Use `--dtype bf16` on each invocation, including when resuming. The
[model](../src/model/llm.rs) uses [BF16 inputs and BF16 results](../src/model/layers.rs)
for projections, both attention products and the tied output head. The casts
participate in backpropagation. Bias, embeddings, normalization, softmax,
residuals, loss, master weights, gradient accumulation and AdamW state use
f32. Checkpoints retain the original f32 format. KV storage is independent.
The default remains f32.

On the Arc B580, the [prefill and validation change](bf16-convergence.md#greedy-and-arc-follow-up)
uses an f32 GPU product between the BF16 rounding steps of the SwiGLU
up-projection for sequences longer than two rows.

The explicit selectors on this machine were `flex`, `vulkan:discrete(0)` and
`rocm:0`. Verify them with `devices --json` before comparing other machines.
The BF16 flag checks storage and either arithmetic or matrix acceleration.
The Arc supports BF16 cooperative matrices without general BF16 arithmetic.
Invalid indices, malformed ROCm selectors, the unsupported integrated Vulkan
adapter and WebGPU/WGSL all returned errors in BF16 mode. A build without
the ROCm feature also rejected an explicit ROCm request.

CubeCL compilation logs from an extra release run showed 45 Arc BF16 matmul
compilations using SPIR-V `BFloat16KHR`, cooperative matrices and
`OpCooperativeMatrixMulAddKHR` with f32 accumulation. All 32 AMD BF16 matmul
compilations widened BF16 inputs to f32 on the GPU. This gfx1036 path uses
BF16 operands and results with f32 arithmetic. The logged runs reproduced
the final weight and optimizer tensors on both GPUs.

### Discrepancies investigated

- **ROCm launch failure.** A `16 × 64` by `64 × 157` projection requested
  69,632 bytes of shared memory on a device with 65,536. Even the smallest
  register partition used the entire budget for output. The
  [CubeK selector](../stack/cubek/crates/cubek-matmul/src/multi_level/routines/selector/unit.rs)
  now reduces the number of whole execution planes when shrinking the
  partition is insufficient. The regression exercises 32 KiB, 64 KiB and
  the original 69,632-byte budget.
- **Arc rotary embeddings.** Device trigonometry placed some rotated keys
  and queries on different sides of BF16 rounding boundaries. In BF16 mode
  [RoPE](../src/model/rope.rs) computes the shared position constants in
  host f32 and uploads them. The rotations and matrix products stay on the
  selected device. On the initial batch of four, differing Arc logits fell
  from 2,807 to 22 out of 10,048. The largest remaining difference was
  0.0009765625. AMD matched Flex on that batch.
- **Arc run-to-run variability.** Five identical runs with the global sum
  used for gradient clipping produced four distinct sets of final weights
  and AdamW moments. Using a [single-axis reduction](../stack/burn/crates/burn-optim/src/grad_clipping/base.rs)
  over each flattened parameter gradient produced one set across five
  runs. The BF16 trainer uses this reduction for the same L2 norm and
  threshold. The f32 trainer retains its original reduction.
- **Residual rounding.** A trace of 19 products located the first remaining
  Arc difference in the second block's MLP. With identical BF16 operands,
  one of 16,384 outputs rounded to adjacent BF16 values. The f64 dot
  product was 0.000161645934, just below the midpoint 0.000161647797.
  Arc returned the closer value. Flex and ROCm returned the next value
  above it. This is consistent with the accumulation order affecting the
  final rounding. The comparison keeps each backend's matrix computation.

### End-to-end results

The release CLI ran three times per backend in separate directories. Each
run read the same 364-token corpus, split 18 training and four validation
sequences, processed 18 microbatches across two epochs and performed 10
AdamW updates. Evaluation covered the full corpus, including training
examples. All 26 model tensors and 52 moment tensors were finite. Every
weight changed. Within each backend the unpacked weights, moments, step
counters and saved training state were byte-identical across all three runs.

| Measurement | Flex | Arc Vulkan | AMD ROCm |
| --- | ---: | ---: | ---: |
| Initial evaluation loss | 5.0439 | 5.0439 | 5.0439 |
| Final evaluation loss | 4.9802 | 4.9801 | 4.9802 |
| Final perplexity | 145.5041 | 145.4912 | 145.4981 |
| Best validation loss | 5.038051 | 5.038100 | 5.038007 |
| Final weights, relative L2 error | reference | 0.00928% | 0.00690% |
| Total weight change, relative L2 error | reference | 0.9945% | 0.7399% |
| AdamW first moment, relative L2 error | reference | 0.5594% | 0.5577% |
| AdamW second moment, relative L2 error | reference | 0.5778% | 0.6091% |

Relative L2 error is the norm of the difference divided by the norm of
the Flex result. The weight-change row subtracts the common starting
weights first. A separate four-step gradient capture found a maximum
relative L2 gradient error of 0.804% on Arc and 0.783% on AMD. The largest
absolute loss difference across those steps was below 0.00016.

All three backends also resumed the same Flex-trained checkpoint including
optimizer and scheduler state. All 26 AdamW counters advanced from 10 to
15, and training resumed at microbatch 18 and finished at 27. Evaluation
loss after that epoch was 4.9699 on Flex, 4.9698 on Arc and 4.9699 on AMD.

For the prompt `Rust`, all three backends returned the same 12 greedy token
IDs before training and again after training. Instrumentation in an isolated
build checked IDs before detokenization. The two sequences were different
from each other. The original f32 Flex release and the two rebuilt binaries
also agreed on f32 evaluation metrics and generated text.

The loopback API repeated the two-epoch run with `dtype` set to `bf16`
and an explicit `device` on `/api/train` and `/api/generate`. For each
backend, the unpacked model and optimizer tensors matched the release CLI
byte for byte. The API and CLI generated identical text at each stage.
This check used a temporary server token and did not exercise the browser UI.

### Inference with shared and separately trained weights

For each final checkpoint, all backends ran full forwards with batches 1,
2 and 4, then eight-token prefill and eight single-token steps with each of
f32, f16, int8 and q4 KV storage. That gives 27,632 logits per comparison.
The inputs used token IDs `(37 * i + 11) % 157`. All logits were finite and
representable exactly as BF16. The table compares each GPU against Flex
loading the **same weights**.

| Checkpoint trained by | Arc differing logits | Arc max absolute error | AMD differing logits |
| --- | ---: | ---: | ---: |
| Flex | 0 | 0 | 0 |
| Arc | 595 | 0.001953125 | 0 |
| ROCm | 319 | 0.001953125 | 0 |

With each backend loading **its own trained weights**, f32-cache logits
differed from Flex by 0.558% relative L2 on Arc and 0.549% on AMD. Q4
amplified the difference to 1.35% and 2.98% respectively. Q4 logits
matched bit for bit on all three shared final checkpoints. The separate
training trajectories explain the large Q4 difference in this experiment.
On the initial checkpoint, low-bit KV differences also occurred with fixed
weights. The largest absolute difference across those cache runs was
0.00390625. An isolated check of 51,200 f32-to-f16 casts on each device
found no conversion errors.

These measurements cover the small deterministic fixture. The
[convergence and inference follow-up](bf16-convergence.md) covers larger
models, up to 896 updates, native dropout and matched dropout masks.
The [Arc B580 benchmarks](arc-bf16-benchmarks.md) compare 25M, 100M and
350M models with Flex and document the VRAM and gradient clipping fixes.
The [RTX 4090 benchmarks](cuda-bf16-benchmarks.md) measure CUDA before
and after the clipping fix, with matched Arc runs and Flex parity checks.

### Reproduce the checks

The [regression tests](../src/model/bf16_tests.rs) start from a seeded Flex
model, check every parameter gradient and run one AdamW update with weight
decay disabled. They compare logits, loss, gradients, updates and cached
decode. Additional tests check the three dropout sites and validation
mode. The hardware tests are opt-in. The following commands include them
on the selectors used here.

```sh
cargo build --release --locked --features rocm
target/release/noctambulo-llm devices --json
cargo test --locked --features rocm bf16_tests -- --include-ignored --nocapture --test-threads=1
cargo test --release --locked --features rocm -- --include-ignored --test-threads=1
cargo test --locked --manifest-path stack/cubek/Cargo.toml -p cubek-matmul --lib --features cubecl/rocm
BURN_DEVICE=flex cargo test --locked --manifest-path stack/burn/Cargo.toml -p burn-optim --lib --features burn-core/flex
```

The default release passed 130 application tests. Debug and release with
ROCm each passed 132. CubeK matmul passed 41 and Burn optimizers passed
132. Clippy completed for the application with ROCm enabled. The offline
Cargo metadata and tree audit still found all 79 integrated packages local.

For the CLI comparison, set `bin` to the absolute path to the release binary.
Use a fresh directory per run with `corpus.txt`, `custom_tokenizer.json`
and a copy of the same initial model in `initial-weights/`. Set `device` to
one selector at a time. The first run starts from just the model weights
and config. A full resume also includes the optimizer and training state.

```sh
mkdir checkpoints
"$bin" --device "$device" eval --dtype bf16 --model-dir initial-weights --file corpus.txt --eval-batch-size 4
"$bin" --device "$device" generate Rust --dtype bf16 --model-dir initial-weights --seed 42 --temp 0 --top-k 1 --max-tokens 12
"$bin" --device "$device" train --dtype bf16 --file corpus.txt --resume initial-weights \
  --epochs 2 --batch-size 2 --grad-accum 2 --val-split 0.2 --lr 0.0003 --save-dir checkpoints
"$bin" --device "$device" eval --dtype bf16 --file corpus.txt --eval-batch-size 4
"$bin" --device "$device" generate Rust --dtype bf16 --seed 42 --temp 0 --top-k 1 --max-tokens 12
```
