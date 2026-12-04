use crate::{SyntaxClass, TokenSpan};
use ratatui_core::{
    style::{Color, Style},
    text::{Line, Span, Text},
};

/// Terminal-palette theme; unclassified text inherits the widget's style.
pub fn default_style(class: SyntaxClass) -> Style {
    let color = match class {
        SyntaxClass::Plain => return Style::default(),
        SyntaxClass::Comment => Color::DarkGray,
        SyntaxClass::String => Color::Green,
        SyntaxClass::Number => Color::Yellow,
        SyntaxClass::Keyword => Color::Magenta,
        SyntaxClass::Type => Color::Cyan,
        SyntaxClass::Function => Color::Blue,
        SyntaxClass::Constant => Color::LightYellow,
        SyntaxClass::Operator => Color::LightCyan,
    };
    Style::default().fg(color)
}

pub(crate) fn styled_text<'s>(
    source: &'s str,
    spans: &[TokenSpan],
    mut theme: impl FnMut(SyntaxClass) -> Style,
) -> Text<'s> {
    let mut lines = Vec::new();
    let mut line = Line::default();
    for token in spans {
        let style = theme(token.class);
        let mut rest = &source[token.range.clone()];
        while let Some(at) = rest.find(['\r', '\n']) {
            if at > 0 {
                line.push_span(Span::styled(&rest[..at], style));
            }
            lines.push(std::mem::take(&mut line));
            // The tokenizer keeps CRLF together, including across merged runs.
            let width = if rest[at..].starts_with("\r\n") { 2 } else { 1 };
            rest = &rest[at + width..];
        }
        if !rest.is_empty() {
            line.push_span(Span::styled(rest, style));
        }
    }
    lines.push(line);
    Text::from(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_preserve_source_across_token_boundaries_and_mixed_newlines() {
        let source = "λ\r\n\t\r\n🦀\r\n\nX\r";
        let split = source.find('🦀').unwrap();
        let spans = [
            TokenSpan {
                range: 0..split,
                class: SyntaxClass::Comment,
                confidence: 1.0,
            },
            TokenSpan {
                range: split..source.len(),
                class: SyntaxClass::String,
                confidence: 1.0,
            },
        ];
        let text = styled_text(source, &spans, default_style);
        assert_eq!(
            text.lines.iter().map(Line::to_string).collect::<Vec<_>>(),
            ["λ", "\t", "🦀", "", "X", ""]
        );
        assert_eq!(text.lines[0].spans[0].style.fg, Some(Color::DarkGray));
        assert_eq!(text.lines[4].spans[0].style.fg, Some(Color::Green));
    }
}
