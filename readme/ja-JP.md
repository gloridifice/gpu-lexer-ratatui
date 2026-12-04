<div align="center">

# gpu-lexer-ratatui

[English](../README.md) | [简体中文](zh-CN.md) | 日本語 | [Français](fr-FR.md)

</div>

言語を指定せずに Ratatui 0.30 でコードを色分けできます。この非公式移植は [gpu-lexer](https://github.com/vercel-labs/gpu-lexer) の学習済みモデルを `wgpu` で実行し、`Paragraph` に渡せる `Text` を返します。ウィンドウは不要です。

![GitHub Dark 配色で Rust コードを表示するデモ](images/cover.jpg)

## 使い方

### インストール

Ratatui 0.30 を使うアプリに追加します。

```sh
cargo add gpu-lexer-ratatui
```

```rust
use gpu_lexer_ratatui::Highlighter;
use ratatui::widgets::Paragraph;

let mut lexer = Highlighter::new()?;
let text = lexer.highlight("const answer = 42;\n")?;
let code = Paragraph::new(text);
// terminal.draw 内で frame.render_widget(&code, area);
```

`Highlighter` を再利用し、再描画には保存したテキストを使ってください。推論は GPU の読み戻しを待ちます。

### 更新

```sh
cargo update -p gpu-lexer-ratatui
```

## 機能

- `highlight` はソースを借用するスタイル付きの行を返し、`highlight_with` では分類ごとのスタイルを指定できます。
- `classify` は UTF-8 のバイト範囲、9 種類の分類、量子化した信頼度を返します。予測であり、構文検査ではありません。
- 重みとシェーダーを同梱。実行時のブラウザー、文法パック、ダウンロードは不要です。

## ソースから実行する

ビルドには Rust 1.96 以降が必要です。モデルの実行には Vulkan、Metal、DX12 のいずれかに対応するアダプターが必要です。CPU への自動切替はありません。

```sh
git clone https://github.com/gloridifice/gpu-lexer-ratatui.git
cd gpu-lexer-ratatui
cargo run --locked --example demo -- examples/demo.rs
```

↑/↓ でスクロール、`q` で終了します。UTF-8 のソースファイルを指定できます。拡張子は判定に使いません。

## ライセンス

[MIT](../LICENSE)。同梱モデルにも MIT ライセンスが適用されます。[モデルの出典と表記](../model/README.md)を参照してください。

## 開発

- [API リファレンス](https://docs.rs/gpu-lexer-ratatui)
- [開発・公開手順](../docs/development.md)
