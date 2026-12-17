# Noctámbulo compute stack

The top-level package is [Noctámbulo](https://github.com/Hoosk/noctambulo-llm)
0.1.0, based on commit `ec9194d8df515944ca39fb9aa406263fe6471e16`
in the [CodeDraig fork](https://github.com/CodeDraig/noctambulo-llm).
Build the application from the repository root with `cargo build --locked`.
Use `cargo test --locked` for the application suite. The optional web console
has its own build described in the [README](../README.md#web-console).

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
