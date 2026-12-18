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
for the fixed application.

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
These are BF16 conversion checks and f32 model runs. The application's
static `devices --json` flag for Vulkan still reports `supports_bf16: false`.
Full BF16 training was not tested.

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
