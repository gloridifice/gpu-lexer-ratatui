<div align="center">

# gpu-lexer-ratatui

English | [简体中文](readme/zh-CN.md) | [日本語](readme/ja-JP.md) | [Français](readme/fr-FR.md)

</div>

Highlight source code in Ratatui 0.30 without a language hint. This unofficial native port runs the [gpu-lexer](https://github.com/vercel-labs/gpu-lexer) neural model on a headless `wgpu` compute adapter and returns `Text` you can pass to `Paragraph`.

![Interactive Rust demo in GitHub Dark colors](readme/images/cover.jpg)

## Quick start

### Install

In a Ratatui 0.30 application:

```sh
cargo add gpu-lexer-ratatui
```

```rust
use gpu_lexer_ratatui::Highlighter;
use ratatui::widgets::Paragraph;

let mut lexer = Highlighter::new()?;
let text = lexer.highlight("const answer = 42;\n")?;
let code = Paragraph::new(text);
// Inside terminal.draw: frame.render_widget(&code, area);
```

Reuse the highlighter. Cache the text between redraws; inference waits for GPU readback.

### Update

```sh
cargo update -p gpu-lexer-ratatui
```

## Features

- `highlight` returns styled lines borrowing from the source. `highlight_with` accepts your own class-to-style function.
- `classify` returns UTF-8 byte ranges, nine visual classes and quantized confidence. Highlighting is a prediction, not a syntax check.
- Weights and shader are embedded. No browser, language packs, network requests or model setup at runtime.

## Build from source

Use Rust 1.96 or newer. Running the model requires a native compute adapter (Vulkan, Metal or DX12); there is no built-in CPU fallback.

```sh
git clone https://github.com/gloridifice/gpu-lexer-ratatui.git
cd gpu-lexer-ratatui
cargo run --locked --example demo -- examples/demo.rs
```

Use ↑/↓ to scroll and `q` to exit. Pass any UTF-8 source file; the model does not inspect its extension.

## License

[MIT](LICENSE), including the [upstream model and notices](model/README.md).

## Development

- [API reference](https://docs.rs/gpu-lexer-ratatui)
- [Development and release guide](docs/development.md)
