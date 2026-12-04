<div align="center">

# gpu-lexer-ratatui

[English](../README.md) | [简体中文](zh-CN.md) | [日本語](ja-JP.md) | Français

</div>

Colorez du code dans Ratatui 0.30 sans en préciser le langage. Ce portage non officiel exécute le modèle neuronal [gpu-lexer](https://github.com/vercel-labs/gpu-lexer) avec `wgpu`, sans fenêtre, et renvoie un `Text` utilisable dans un `Paragraph`.

![Démo Rust avec les couleurs de GitHub Dark](images/cover.jpg)

## Prise en main

### Installation

Dans une application utilisant Ratatui 0.30 :

```sh
cargo add gpu-lexer-ratatui
```

```rust
use gpu_lexer_ratatui::Highlighter;
use ratatui::widgets::Paragraph;

let mut lexer = Highlighter::new()?;
let text = lexer.highlight("const answer = 42;\n")?;
let code = Paragraph::new(text);
// Dans terminal.draw : frame.render_widget(&code, area);
```

Réutilisez le même `Highlighter` et conservez le texte entre deux affichages : l’inférence attend la réponse du GPU.

### Mise à jour

```sh
cargo update -p gpu-lexer-ratatui
```

## Fonctionnalités

- `highlight` renvoie des lignes colorées qui empruntent le texte source. `highlight_with` accepte une fonction de style par classe.
- `classify` renvoie les plages d’octets UTF-8, les classes visuelles (neuf au total) et la confiance quantifiée. Le modèle ne vérifie pas la syntaxe.
- Les poids et le shader sont intégrés ; ni navigateur, ni grammaires, ni téléchargement à l’exécution.

## Compiler depuis les sources

La compilation nécessite Rust 1.96 ou une version ultérieure. Pour exécuter le modèle, il faut un adaptateur de calcul compatible Vulkan, Metal ou DX12. Il n’y a pas de repli automatique sur le CPU.

```sh
git clone https://github.com/gloridifice/gpu-lexer-ratatui.git
cd gpu-lexer-ratatui
cargo run --locked --example demo -- examples/demo.rs
```

Utilisez ↑/↓ pour défiler et `q` pour quitter. Passez n’importe quel fichier source UTF-8 ; son extension ne sert pas à l’inférence.

## Licence

[MIT](../LICENSE), y compris pour le modèle intégré. Voir la [provenance du modèle et les mentions d’origine](../model/README.md).

## Développement

- [Référence de l’API](https://docs.rs/gpu-lexer-ratatui)
- [Guide de développement et de publication](../docs/development.md)
