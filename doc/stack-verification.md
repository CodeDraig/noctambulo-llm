# Compute stack integration report

Verified on 2026-12-17 on x86-64 Linux with Cargo and Rust 1.96.1.
The [source inventory](stack.md) gives the upstream repositories, versions,
revisions and license locations. [stack-crates.tsv](stack-crates.tsv) lists
the 79 packages pulled into Noctámbulo's resolution.

This report describes the source integration through `564331fc34`. The
[GPU follow-up](gpu-verification.md) records the subsequent Intel BF16 and
AMD ROCm fixes and the new comparisons against Flex.

## Integration sequence

Each step built with `cargo build --locked` and ran `cargo test --locked`.
The 127 named application tests passed at every step.

| Local commit | Step | Cumulative local dependencies |
| --- | --- | ---: |
| `8166f6fd2d` | Noctámbulo baseline and source inventory | 0 |
| `9e29048e9f` | Burn | 33 |
| `84ce190b10` | CubeK | 45 |
| `3ac466bc49` | CubeCL and cubecl-hip-sys | 67 |
| `6348232f8e` | wgpu, wgpu-core, wgpu-hal and Naga | 77 |
| `99f1e7ded4` | Ash, Tracel Ash and their Vulkan headers | 79 |

The application was already checked out at `ec9194d8df515944ca39fb9aa406263fe6471e16`.
The other upstream histories were merged with the source trees under
[`stack/`](../stack/). The original revisions, including both Vulkan-Headers
commits, are reachable from the integrated branch. `git fsck --full --no-dangling`
passed. The resulting checkout has zero gitlinks and no `.gitmodules`.

The initial imports left implementations unchanged. Comparing each subtree with its
upstream tree found only Cargo manifest edits, lockfile source changes and
replacement of the two submodules with files. The archive comparison covered
4,229 files after excluding generated Cargo metadata and lockfiles, using
`Cargo.toml.orig` for source manifests. Of these, 52 were published symlink
targets and 18 were workspace READMEs copied into packages by Cargo.

## Resolution and clone checks

- The root [Cargo.lock](../Cargo.lock) lost exactly 158 lines, one registry
  source and checksum per integrated package. All 987 name/version pairs,
  resolved edges, target conditions and enabled features matched the original
  graph for both default and all application features.
- `cargo metadata --locked --format-version 1` reported the application, all
  79 local dependencies and 907 registry packages. `cargo tree --locked --target all`
  contained 62 active integrated packages by default and 73 with
  `--all-features`. Six optional dependencies remained inactive even then
  (`burn-ndarray`, `burn-signal`, `burn-tch`, `burn-vision`, `cubecl-metal`,
  `cubek-fft`). Both complete trees matched the baseline after removing local paths.
- All 152 package manifests under `stack/` belong to the eight imported
  workspaces. Their metadata and all-target, all-feature trees were checked
  separately. The DQN example needed its own Ash patch. Burn's standalone
  lock retained both original `ordered-float` versions after an initial Cargo
  resolution tried to consolidate them.
- [The audit script](../tools/verify-stack.sh) passed with `--workspaces`.
  As a negative control it rejected all 79 registry copies in the original
  application. In another isolated copy, restoring the original DQN manifest
  caused the audit to catch a second, external Ash.
- A `git clone --no-local --single-branch` from this checkout with an empty
  `CARGO_HOME` built and passed all tests. The clone had no object alternates.
  After metadata resolution the cache contained exactly 907 third-party
  archives, zero integrated archives and no Cargo Git dependencies. Both
  `cargo build --frozen` and `cargo test --frozen` then passed.

## Application checks

| Command | Result |
| --- | --- |
| `cargo build --locked` and `cargo test --locked` | Passed, 127 tests |
| `cargo build --release --locked` and `cargo test --release --locked` | Passed, 127 tests |
| `cargo +1.95.0 test --frozen` | Passed, 127 tests on the declared minimum Rust version |
| `cargo check --locked --all-targets --all-features` | Passed on Linux |
| `cargo build --locked --all-features` | Passed |
| `BURN_DEVICE=flex cargo test --locked --all-features` | Passed, 127 tests |
| `cargo clippy --locked --all-targets` | Passed with and without `--no-deps`. Local dependencies expose existing compiler warnings |

The first all-feature run failed five tests on both the original and integrated
builds. Three optimizer and resume tests tried to load CUDA on a machine
without NVIDIA hardware. Setting Burn's default device to Flex resolved those
tests. Two selector tests assumed that automatic selection always returns wgpu,
even though the existing CUDA build selects CUDA device 0. Commit `3d59f59503`
corrects only those test expectations, retaining the original wgpu assertions
in the default build. The application still chooses the same devices.

### Numerical comparison

The original executable trained one small model on [corpus.txt](../corpus.txt)
using Flex. Both builds used the same tokenizer and saved weights. The model
had 157 tokens in its vocabulary, 16 positions, width 64, two layers, four
heads and two KV heads. The SHA-256 of `model_weights.bpk` was
`5005eaab9e50cf5e7804ddd03e5616359456ac23a718ae15f937c51a0805e644`.

The original and integrated `devices --json` outputs matched. On Flex, automatic
wgpu and Vulkan, evaluation at batch size four gave loss **5.0439**, perplexity
**155.0784** and **3.0481** bits per byte. Greedy generation from `Rust` with
`--seed 47 --max-tokens 12 --top-k 1` returned identical text. The release build
matched those results. The optional CubeCL CPU backend also returned the same
evaluation metrics.

In isolated copies, a test captured little-endian f32 logits from the original
and integrated models. The 16 input token IDs were `(37 * i + 11) % 157` for
`i = 0..15`. Each device ran an uncached forward pass and four cached passes
with eight-token prefill and eight one-token steps using f32, f16, int8 and q4
KV caches. The five selectors were `flex`, `wgpu`, `vulkan`,
`vulkan:integrated(0)` and `vulkan:cpu`. All 25 corresponding buffers matched
byte for byte, covering **62,800 finite f32 values**. The comparison was
between builds on each device, with no requirement that two devices produce
the same bit patterns.

## Component tests

These are run counts for selected upstream suites. Some suites overlap.
Ignored cases and hardware checks that return early retain upstream behavior.

| Suite | Result |
| --- | --- |
| Burn, 13 libraries | 1,942 passed |
| Burn backend tests, Flex with SIMD and Rayon | 3,822 passed, 35 ignored |
| CubeK libraries with `cubecl/wgpu` | 426 passed |
| CubeCL library and integration tests across 15 packages | 929 passed |
| CubeCL HIP bindings, including a real kernel launch | 11 passed |
| CubeCL wgpu with WGSL on Intel Arc | 596 passed, 11 ignored |
| CubeCL wgpu with SPIR-V on AMD integrated graphics | 833 passed, 16 ignored, the BF16 case returned early |
| CubeCL wgpu with SPIR-V on Intel Arc | 832 passed, 1 failed, 16 ignored. The native adapter import test also passed separately |
| wgpu, core, HAL, Naga and related libraries | 272 passed |
| wgpu compile, dependency, validation and trace tests | 112 passed |
| wgpu Vulkan compute, dispatch, shader, subgroup, buffer, bind group, encoder and pipeline cache tests on Intel, AMD and llvmpipe | 192 executed successfully, 6 expected failures accepted by the harness, 3 unsupported feature cases |
| Naga all-feature unit and integration tests | 133 + 213 passed, snapshot files unchanged |
| Ash, ash-window and Tracel Ash, including doctests | 102 passed, 1 upstream example ignored |

Two Naga snapshot tests initially lacked `spirv-cross`. Building the version
used by wgpu's CI in a temporary directory (SPIRV-Cross
`7affe74d77f93a622bb5002789d5332d32e512ee`) resolved both. The HIP binding
test used temporary loader links to the host's versioned `libamdhip64.so.7`
and `libhiprtc.so.7`. No system libraries were changed.

The wgpu workspace passed `cargo clippy --locked --tests` with Rust 1.93.0.
Checking formatting recursively with that toolchain also traversed the Ash
generator and printed parser panics despite exiting zero. Checking all 32
wgpu members with 1.93.0 and Ash separately with 1.96.1 passed without
diagnostics. The newer formatter wanted unrelated changes in wgpu's Deno
source. No upstream files were reformatted.

## Hardware results before the GPU fixes

- **Intel Arc B580, Mesa 26.3.2.** The CubeCL SPIR-V test
  `tests_spirv::bf16_conversion::encode_wide_sources` failed identically in a
  pristine CubeCL checkout using registry dependencies. The integer
  `2155872384` yielded `0x4f00` instead of `0x4f01`. The emitted SPIR-V
  contains a direct `OpConvertUToF` to BFloat16. The driver trace shows
  conversion through f32, losing the bit that decides rounding. Both Intel
  compiler paths showed the discrepancy. This case explicitly reports
  unsupported BF16 on AMD and llvmpipe. Their success does not validate it.

  ```sh
  CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(0)' cargo test --locked \
    --manifest-path stack/cubecl/Cargo.toml -p cubecl-wgpu --lib --features spirv \
    tests_spirv::bf16_conversion::encode_wide_sources -- --exact --nocapture
  ```

- **AMD gfx1036, ROCm.** Batch-four evaluation failed with HIP status 700
  in both builds, with either `--features rocm` or `--all-features`.
  A synchronous trace of the original build reported an illegal address at
  `MaskFillKernel`. Batch size one sometimes produced incorrect values,
  including NaN. The [CubeCL RDNA 2 setting](../stack/cubecl/crates/cubecl-hip/README.md#rdna-2)
  alone did not fix this. A separate diagnostic build selecting the existing
  HIP C++ compiler in a disposable copy also failed during kernel compilation.
  The repository retains the original compiler selection.

  With the process-local settings below, three rounds each of batch-one
  evaluation, batch-four evaluation and greedy generation matched the Flex
  reference in 9/9 integrated runs and 6/9 original runs. The same settings
  did not produce reliable results across both builds. That run could not
  establish ROCm parity. No setting below was added to the application or host
  configuration.

  ```sh
  BURN_DEVICE=flex HSA_OVERRIDE_GFX_VERSION=10.3.0 HSA_ENABLE_SDMA=0 \
    AMD_SERIALIZE_KERNEL=3 AMD_SERIALIZE_COPY=3 HIP_LAUNCH_BLOCKING=1 \
    ./noctambulo-llm --device rocm:0 eval --file corpus.txt --eval-batch-size 4
  ```
- **Other targets.** The original application's explicit browser WebGPU
  selector is unavailable on native Linux. wgpu compiled for
  `wasm32-unknown-unknown` with `std,webgpu,wgsl`. No browser was used.
  CUDA, Metal, DX12 and browser execution were not verified. The optional
  console, full WebGPU conformance suite, every upstream example, benchmarks
  and the full platform matrix were outside the exercised Rust application
  paths. Existing fusion and autotune defaults were retained.

## Remaining external dependencies

The application has **18 direct and 889 transitive registry packages** counting
distinct name/version pairs. There are no Git sources in its lockfile. The
direct registry dependencies are listed below.

| Area | Packages and locked versions |
| --- | --- |
| Model data | `arrow 60.0.0`, `parquet 60.0.0`, `tokenizers 0.23.2`, `hf-hub 1.0.0` |
| CLI, host and serialization | `clap 4.6.7`, `libc 0.2.191`, `sysinfo 0.39.6`, `serde 1.0.229`, `serde_json 1.0.154` |
| Networking | `axum 0.8.9`, `reqwest 0.13.5`, `tokio 1.54.0`, `tower 0.5.3`, `tower-http 0.7.1` |
| Async utilities | `async-stream 0.3.6`, `futures 0.3.34`, `futures-core 0.3.34`, `futures-util 0.3.34` |

Separate projects such as `gpu-allocator`, `pliron`, `tracel-rspirv` and
`tracel-llvm-bundler` remain Cargo dependencies. Optional CPU and ROCm builds
used the LLVM bundle fetched by the existing build tooling. Native GPU
drivers and backend libraries are provided by the host. To list every
external application package, including optional and target-specific ones, run

```sh
cargo metadata --locked --all-features --format-version 1 |
  jq -r '.packages[] | select(.source != null) | [.name,.version,.source] | @tsv'
```

Standalone upstream development builds have additional dependencies.
wgpu pins `env_logger` and `env_filter` at
`d550741cdcd1d64f8a564158d9d0b2554f5d900d` and `libtest-mimic` at
`9979b3c1aa932bd210505029e4639aafa6e3d4f3`. The Tracel Ash generator's
`vk-parse` resolved to `2b7cb74d30d00cdf7a712c8b04503202256a6365` and the
Burn DQN example's `gym-rs` to `5283afaa86a3a7c45c46c882cfad459f02539b62`.
The last two follow upstream Git branches and can move on a fresh standalone
resolution. None of these Git dependencies is needed by the root build.
