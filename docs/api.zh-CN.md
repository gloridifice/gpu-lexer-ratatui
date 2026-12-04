# 接口与数据流

这是进程内的 Rust 库，不是 HTTP 服务。调用方传 `&str`，不用生成请求体、传文件名或指定语言。文件读取、编辑状态、窗口和终端事件由应用负责。每次传入一份完整的源码快照，模型可以使用跨行上下文；它不接收追加 token 的流。

| 入口 | 输入 | 成功时返回 |
| --- | --- | --- |
| `Highlighter::new()` | 无 | `Highlighter`；加载内嵌权重，编译 GPU 管线，通常只需一次 |
| `lexer.highlight(source)` | `&str` | `ratatui::text::Text<'_>`，已按默认主题着色，可直接交给 `Paragraph` |
| `lexer.highlight_with(source, theme)` | `&str` 和 `FnMut(SyntaxClass) -> Style` | 同一种 `Text`，颜色和修饰由调用者决定 |
| `lexer.classify(source)` | `&str` | `Vec<TokenSpan>`；适合自绘组件或缓存分类结果 |
| `lexer.adapter_name()` | 无 | `&str`，如设备名和后端，供诊断用；此方法不返回 `Result` |

前四个入口都返回 `Result<成功值, gpu_lexer_ratatui::Error>`。三个推理方法需要 `&mut Highlighter`；返回的 `Text<'s>` 借用的是源码，不是 `Highlighter`。`Vec<TokenSpan>` 自身不借用源码，但范围只适用于产生它的那一版文本。

## 自定义颜色

```rust
use gpu_lexer_ratatui::{Highlighter, SyntaxClass, default_style};
use ratatui::{style::{Color, Modifier, Style}, widgets::Paragraph};

let mut lexer = Highlighter::new()?;
let source = "let answer = 42;";
let text = lexer.highlight_with(source, |class| match class {
    SyntaxClass::Keyword => Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
    SyntaxClass::Number => Style::default().fg(Color::LightYellow),
    other => default_style(other),
})?;
let widget = Paragraph::new(text);
// 在 terminal.draw 中：frame.render_widget(&widget, area);
```

主题是普通函数或闭包，不是必须加载的配置文件。可以捕获应用自己的调色板，用 `Color::Rgb(r,g,b)` 设置真彩色，或者只覆盖几类。`Plain` 默认继承控件样式；另外八类是 `Comment`、`String`、`Number`、`Keyword`、`Type`、`Function`、`Constant` 和 `Operator`。

## 自己消费模型输出

```rust
for span in lexer.classify(source)? {
    let fragment = &source[span.range.clone()];
    println!("{:?}: {fragment:?} ({:.2})", span.class, span.confidence);
}
```

`TokenSpan` 含 `range: Range<usize>`（UTF-8 字节半开区间，并非终端列或 UTF-16 下标）、`class: SyntaxClass` 和 `confidence: f32`。相邻同类片段合并，置信度取最小值，是 1/16 到 1 的离散值。范围有序、无重叠，连空白一起覆盖输入；空字符串返回空向量。`Text` 则把 CRLF、LF、CR 转成行边界，保留空行和结尾的换行。

## 刷新与失败

- 源码变化才重新高亮；滚动、重绘时复用结果。三个高亮/分类方法都同步执行。编辑器可将 `Highlighter` 放到工作线程，返回有所有权的分类结果；不要跨线程返回借用临时字符串的 `Text`。
- `highlight_with` 每次都会运行推理。如果要频繁切主题而不重新推理，可缓存 `classify` 的结果，在自己的渲染层重新映射样式。
- 无可用适配器时返回 `Error::Adapter`；设备、管线或回读失败返回 `Error::Gpu`；超过 `MAX_PARTS`（262,144 个模型片段）返回 `Error::TooManyParts`。可以显式退回普通文本，但库不会静默换用规则引擎。
