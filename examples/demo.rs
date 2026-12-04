//! Interactive file viewer. Inference is outside the terminal redraw loop.
use std::{env, error::Error, fs, io, path::PathBuf};

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use gpu_lexer_ratatui::Highlighter;
use ratatui::{
    DefaultTerminal,
    layout::{Constraint, Layout},
    style::{Color, Style},
    text::Text,
    widgets::{Block, Paragraph},
};

const SAMPLE: &str = r#"// No language hint or grammar file.
fn greet(name: &str) -> String {
    let count = 42;
    format!("你好, {name}! 🦀 ({count})")
}

fn main() {
    println!("{}", greet("Ratatui"));
}
"#;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let file = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err("usage: demo [UTF-8-file]".into());
    }
    if file.as_ref().is_some_and(|p| p.as_os_str() == "--help") {
        println!("usage: demo [UTF-8-file]\n↑/↓ or j/k: scroll; PgUp/PgDn: page; q or Esc: quit");
        return Ok(());
    }
    let (source, title) = match file {
        Some(path) => (fs::read_to_string(&path)?, path.display().to_string()),
        None => (SAMPLE.to_owned(), "Built-in Rust sample".to_owned()),
    };
    let mut lexer = Highlighter::new()?;
    let text = lexer.highlight(&source)?;
    let mut terminal = ratatui::try_init()?;
    let result = view(&mut terminal, &text, &title, lexer.adapter_name());
    let restored = ratatui::try_restore();
    result.and(restored)?;
    Ok(())
}

fn view(
    terminal: &mut DefaultTerminal,
    text: &Text<'_>,
    title: &str,
    adapter: &str,
) -> io::Result<()> {
    let mut top = 0usize;
    loop {
        let mut page = 1;
        terminal.draw(|frame| {
            let [body, footer] =
                Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).areas(frame.area());
            let block = Block::bordered().title(format!(" {title} "));
            let inner = block.inner(body);
            page = usize::from(inner.height).max(1);
            top = top.min(text.height().saturating_sub(page));
            frame.render_widget(block, body);
            // Only clone the visible (borrowed) spans, not the entire file.
            let visible = Text::from(
                text.lines
                    .iter()
                    .skip(top)
                    .take(page)
                    .cloned()
                    .collect::<Vec<_>>(),
            );
            frame.render_widget(Paragraph::new(visible), inner);
            frame.render_widget(
                Paragraph::new(format!(
                    " q quit | ↑↓ scroll | {} / {} | {adapter}",
                    top + 1,
                    text.height()
                ))
                .style(Style::default().fg(Color::Cyan)),
                footer,
            );
        })?;
        if let Event::Key(key) = event::read()?
            && key.kind != KeyEventKind::Release
        {
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    return Ok(());
                }
                KeyCode::Down | KeyCode::Char('j') => top = top.saturating_add(1),
                KeyCode::Up | KeyCode::Char('k') => top = top.saturating_sub(1),
                KeyCode::PageDown => top = top.saturating_add(page),
                KeyCode::PageUp => top = top.saturating_sub(page),
                _ => (),
            }
        }
    }
}
