# Development and release

Use Rust 1.96 or later. The library only needs `ratatui-core`; the interactive example adds the Ratatui facade, its Crossterm backend, and input handling. We track `Cargo.lock` so CI, examples, and release verification use the same versions.

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo test --locked --test model -- --ignored
cargo doc --no-deps --locked
cargo run --locked --example demo -- examples/demo.rs
```

The explicitly selected integration test requires a WebGPU-capable adapter. A software Vulkan adapter (Mesa lavapipe) also works as a CI target; lack of an adapter is a failure in that job, not a skipped assertion. The fixture covers multiple 32-part blocks and compares every output range, class and confidence level against the upstream JS reference. It does not establish equivalence for every source or driver. Near-tied predictions may differ across devices.

## What runs where

`src/features.rs` encodes the upstream two-word input format, hashing UTF-16 code units but tracking UTF-8 byte offsets. `src/gpu.rs` uploads the features, runs seven FP32 compute passes on one complete source, and reads back packed labels. The device, model weights and pipelines live for the lifetime of one `Highlighter`; per-input buffers are transient. `src/render.rs` maps merged tokens to borrowed Ratatui spans, normalizing only line boundaries. The default theme uses terminal palette colors; use `highlight_with` to change it. `Text` retains literal tabs; expand them according to your widget's desired tab stops if needed.

No graphics surface is created. The **host process** (not the terminal emulator) needs a compatible Vulkan, Metal, or DX12 compute driver. The crate has no grammar/CPU fallback. Handle `Error::Adapter` and `Error::Gpu` to offer plain text if desired. Inference blocks until readback: do not run it during each `draw`. The `MAX_PARTS` budget bounds the largest per-request device allocation to 32 MiB; it is not a byte limit on a single word.

## Reproduce the model

Only maintainers need Node.js (20+) and Git. From the crate root, with a clean checkout of [vercel-labs/gpu-lexer](https://github.com/vercel-labs/gpu-lexer) elsewhere:

```sh
git -C ../gpu-lexer checkout --detach 1c9faae8bae7ea8a45835cf6409d2160e78fcf64
node tools/import-model.mjs ../gpu-lexer
node tools/reference-fixture.mjs ../gpu-lexer
```

The exporter calls the upstream shader generator and weight expander, not a retraining step. The fixture generator instead runs the upstream CPU reference over its quantized checkpoint. Check [asset hashes and notices](../model/README.md) and rerun the tests on updates. Treat changes to class ordering, features, tensor layout, bindings and entry points as an ABI change; do not swap weights alone.

## Release checklist

1. Choose the next version and check that it has not already been published; crates.io versions are immutable.
2. Confirm version, license and upstream notices; run the checks above on a clean tree.
3. Run `cargo package --list`, `cargo package --locked` and `cargo publish --dry-run --locked`. Review contents, including both model assets and example.
4. Only an authorized maintainer should publish and tag the verified version. There is no automatic publish workflow.
