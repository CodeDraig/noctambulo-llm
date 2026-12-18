# Noctámbulo compute stack

The top-level package is [Noctámbulo](https://github.com/Hoosk/noctambulo-llm)
0.1.0, based on commit `ec9194d8df515944ca39fb9aa406263fe6471e16`
in the [CodeDraig fork](https://github.com/CodeDraig/noctambulo-llm).
Build the application from the repository root with `cargo build --locked`.
Use `cargo test --locked` for the application suite. A full clone contains the
compute stack and its history. It needs no submodule checkout. Cargo still
downloads unrelated dependencies on the first build. The optional web console
has its own build described in the [README](../README.md#web-console).

The [integration report](stack-verification.md) covers the build, dependency
audit, numerical comparisons, component tests and remaining external packages.
The [GPU follow-up](gpu-verification.md) identifies the local fixes since
the original imports and how to rerun their hardware tests.

## Source inventory

The original [Cargo.lock](https://github.com/Hoosk/noctambulo-llm/blob/ec9194d8df515944ca39fb9aa406263fe6471e16/Cargo.lock)
contains 987 packages including the application. The [crate inventory](stack-crates.tsv)
maps 79 of them to their source directories under `stack/`. It includes optional
and platform-specific crates. A particular build uses a subset.

| Source | Version | Upstream commit | Crates in the application lock |
| --- | --- | --- | ---: |
| [Burn](https://github.com/tracel-ai/burn) | 0.22.1 | `907ab111a02c2dea47bc41633754f095c6b2220e` | 33 |
| [CubeK](https://github.com/tracel-ai/cubek) | 0.3.1 | `245851cc83e95e179b91bc145c2b3a1e305bfdba` | 12 |
| [CubeCL](https://github.com/tracel-ai/cubecl) | 0.11.1 | `11c7f8370461fcc5c83a6097093164aa8ea9b840` | 21 |
| [CubeCL HIP bindings](https://github.com/tracel-ai/cubecl-hip) | 7.14.6085001 | `b39aca69b03c6270015634d2057f53cf7a8b4d37` | 1 |
| [wgpu, including Naga](https://github.com/gfx-rs/wgpu) | 30.0.1 | `40f4a34ebaf56f9a046231f54125ad046239d3f3` | 10 |
| [Ash](https://github.com/ash-rs/ash) | 0.38.0+1.3.281 | `b724b78dac8d83879ed7a1aad2b91bb9f2beb5cf` | 1 |
| [Tracel Ash](https://github.com/tracel-ai/tracel-ash) | 0.39.5+sdk1.4.357 | `f949b738abd51d3abf9909ec165aa02f71dc2a58` | 1 |

The versions above come from the original locked Cargo resolution. Each archive's
SHA-256 was checked against that lock and its `.cargo_vcs_info.json` supplied the
commit and package directory. The original application built successfully and
passed all 127 tests on Linux x86-64 with Rust 1.96.1 before source substitution.

## Editing and building

The application remains a single Cargo package. Each imported repository
retains its workspace, including examples, proc macros, platform libraries,
test utilities and tools. This keeps projects with identically named packages
such as `xtask` and `generator` in their own workspaces and preserves upstream
feature resolution. Run workspace commands with an explicit manifest, for
example `cargo test --locked --manifest-path stack/cubek/Cargo.toml -p cubek-tile --lib --features cubecl/wgpu`.

- Noctámbulo uses [Burn](../stack/burn/) and [wgpu](../stack/wgpu/) by path.
  Burn uses [CubeK](../stack/cubek/) and [CubeCL](../stack/cubecl/).
  CubeK also uses CubeCL directly.
- CubeCL uses [its HIP bindings](../stack/cubecl-hip/), wgpu, wgpu-hal,
  [Ash](../stack/ash/) and [Tracel Ash](../stack/tracel-ash/). The two Ash
  packages are different dependencies. Tracel Ash itself depends on Ash.
- Cargo applies patches at the workspace root. Each affected workspace
  patches the indirect crates.io dependency from `gpu-allocator` to the
  same local `ash` that wgpu and CubeCL use. This includes the standalone
  Burn DQN example. wgpu's original patch also covers its standalone examples.
- The application lockfile governs the application build. The five imported
  lockfiles govern their respective standalone builds. The only changes in
  these six files are removal of registry source and checksum fields for
  packages that now resolve by path.

To recheck the application, run [`tools/verify-stack.sh`](../tools/verify-stack.sh)
from the repository root. The script uses Bash, Cargo, jq and awk. It checks
the default and all-feature graphs with `cargo metadata` and `cargo tree`,
including all targets. It fails on missing, duplicate, external, incorrectly
versioned or misplaced inventory packages. Metadata includes optional packages
that need not occur in an active tree.

Use `tools/verify-stack.sh --workspaces` to check all eight imported workspace
roots as well. This also resolves upstream development dependencies. On first
use Cargo creates ignored lockfiles for Ash, Tracel Ash and the Burn DQN
example, which ship without them. Existing lockfiles are read with `--locked`.

## History and attribution

The integration commits merge the original histories without rewriting their
commit IDs. Upstream commits use their original paths. For example,
`git log 40f4a34ebaf56f9a046231f54125ad046239d3f3 -- wgpu-hal` follows the
original wgpu-hal history. Use `git log --first-parent` at the root to see
the integration sequence.

The two upstream `generator/Vulkan-Headers` gitlinks were replaced by the
exact trees they named. Both [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers)
histories are ancestors of the Ash integration. The two generators can read
their own versions directly from disk.

| Generator | Vulkan header revision | Upstream commit |
| --- | --- | --- |
| [Ash](../stack/ash/generator/Vulkan-Headers/) | 1.3.281 | `38899bf60605f0a2c50f7968e5c4c9826a824683` |
| [Tracel Ash](../stack/tracel-ash/generator/Vulkan-Headers/) | 1.4.357 | `e3b1eec08173d6b825cd3ac88c885a63b621504a` |

The [application license](../LICENSE) covers Noctámbulo. Each imported tree
retains its upstream notices, authorship, license files and file-specific
terms. See the project roots linked above and the licenses for the
[1.3.281](../stack/ash/generator/Vulkan-Headers/LICENSE.md) and
[1.4.357](../stack/tracel-ash/generator/Vulkan-Headers/LICENSE.md) headers.
