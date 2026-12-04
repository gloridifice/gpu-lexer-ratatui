<div align="center">

# gpu-lexer-ratatui

[English](../README.md) | 简体中文 | [日本語](ja-JP.md) | [Français](fr-FR.md)

</div>

给 Ratatui 0.30 的代码片段着色，不必先知道语言。这个非官方 Rust 移植通过 `wgpu` 在无窗口模式下运行 [gpu-lexer](https://github.com/vercel-labs/gpu-lexer) 神经网络，返回的 `Text` 可以直接传给 `Paragraph`。

![使用 GitHub Dark 配色的 Rust 终端示例](images/cover.jpg)

## 快速上手

### 安装

在使用 Ratatui 0.30 的应用中运行：

```sh
cargo add gpu-lexer-ratatui
```

```rust
use gpu_lexer_ratatui::Highlighter;
use ratatui::widgets::Paragraph;

let mut lexer = Highlighter::new()?;
let text = lexer.highlight("const answer = 42;\n")?;
let code = Paragraph::new(text);
// 在 terminal.draw 中：frame.render_widget(&code, area);
```

复用 `Highlighter`，只在源码变化时重新计算。推理会等待 GPU 回读，不要放进每帧绘制的回调。

### 更新

```sh
cargo update -p gpu-lexer-ratatui
```

## 功能

- `highlight` 返回借用源码的带样式文本行；用 `highlight_with` 可自行指定每种类别的样式。
- `classify` 返回 UTF-8 字节区间、九种视觉类别和量化置信度。结果是模型预测，不是语法检查。
- 权重和着色器已内嵌，运行时不需要浏览器、语法包、网络或额外的模型安装步骤。

## 从源码运行

编译需要 Rust 1.96 或更高版本。运行模型需要支持 Vulkan、Metal 或 DX12 计算的适配器；库没有内置 CPU 回退。

```sh
git clone https://github.com/gloridifice/gpu-lexer-ratatui.git
cd gpu-lexer-ratatui
cargo run --locked --example demo -- examples/demo.rs
```

用 ↑/↓ 滚动，按 `q` 退出。可以传任意 UTF-8 源文件，推理不使用扩展名。

## 许可证

本库采用 [MIT 许可证](../LICENSE)。内嵌模型同样采用 MIT，详见[上游来源和声明](../model/README.md)。

## 开发

- [接口设计与自定义主题示例](../docs/api.zh-CN.md)
- [API 参考](https://docs.rs/gpu-lexer-ratatui)
- [开发与发布指南](../docs/development.md)
