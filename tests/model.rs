//! End-to-end parity against the upstream JS reference (not this crate's GPU output).
use gpu_lexer_ratatui::{Highlighter, SyntaxClass};
use ratatui::style::{Color, Style};

#[test]
#[ignore = "requires a WebGPU compute adapter (CI runs this with Mesa lavapipe)"]
fn promoted_model_matches_reference_and_produces_widget_text() {
    let mut lexer = Highlighter::new().expect("create native compute runtime");
    let source = include_str!("fixtures/source.txt");
    let spans = lexer.classify(source).unwrap();
    let actual: String = spans
        .iter()
        .map(|s| {
            format!(
                "{}\t{}\t{}\t{}\n",
                s.range.start,
                s.range.end,
                format!("{:?}", s.class).to_ascii_lowercase(),
                (s.confidence * 16.0) as u8
            )
        })
        .collect();
    assert_eq!(actual, include_str!("fixtures/reference.tsv"));
    // Exercise a second, smaller submission with the same device/pipelines.
    let text = lexer
        .highlight_with("let x = 42;\r\n\r\n", |class| {
            if class == SyntaxClass::Number {
                Style::default().fg(Color::Red)
            } else {
                Style::default()
            }
        })
        .unwrap();
    assert_eq!(text.lines.len(), 3);
    assert_eq!(text.lines[0].to_string(), "let x = 42;");
    assert!(
        text.lines[0]
            .spans
            .iter()
            .any(|s| s.content == "42" && s.style.fg == Some(Color::Red))
    );
    assert!(lexer.classify("").unwrap().is_empty());
}
