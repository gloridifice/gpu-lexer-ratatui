//! Native inference with Vercel Labs' `gpu-lexer` model for Ratatui 0.30.
//! The model and FP32 compute shader are compiled into the library. No window,
//! language identifier, model download, Node.js or async runtime is needed.
//!
//! ```no_run
//! use gpu_lexer_ratatui::Highlighter;
//! use ratatui::widgets::Paragraph;
//!
//! let mut lexer = Highlighter::new()?; // reuse the device and pipelines
//! let text = lexer.highlight("const answer = 42;\n")?;
//! let widget = Paragraph::new(text);
//! # Ok::<(), gpu_lexer_ratatui::Error>(())
//! ```
//! Calls are synchronous. Cache the resulting text between redraws; use a
//! worker thread for live editing. Classification is predictive, not a parser.

mod features;
mod gpu;
mod render;

use ratatui_core::{style::Style, text::Text};
pub use render::default_style;
use std::ops::Range;

/// Maximum number of word runs, horizontal-space runs, newlines and individual
/// symbols in one call. Bounds device allocations (128 bytes per leaf alone).
pub const MAX_PARTS: usize = 262_144;

/// Errors are explicit: the library never silently switches to regex coloring.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// No compatible compute adapter was found.
    #[error("no compatible WebGPU compute adapter: {0}")]
    Adapter(String),
    /// Device creation, shader compilation, execution or readback failed.
    #[error("GPU inference: {0}")]
    Gpu(String),
    /// The source exceeds the per-call resource budget.
    #[error("input exceeds the limit of {MAX_PARTS} source parts")]
    TooManyParts,
}

/// Visual classes in the order used by the promoted gpu-lexer model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum SyntaxClass {
    Plain,
    Comment,
    String,
    Number,
    Keyword,
    Type,
    Function,
    Constant,
    Operator,
}

impl SyntaxClass {
    fn decode(label: u8) -> Self {
        use SyntaxClass::*;
        [
            Plain, Comment, String, Number, Keyword, Type, Function, Constant, Operator,
        ]
        .get((label & 15) as usize)
        .copied()
        .unwrap_or(Plain)
    }
}

/// Adjacent parts with the same predicted class are returned as one span.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenSpan {
    /// Half-open UTF-8 byte range; safe to slice from the original source.
    pub range: Range<usize>,
    /// Predicted visual class.
    pub class: SyntaxClass,
    /// Upstream's quantized confidence (1/16 through 1), minimum over this span.
    pub confidence: f32,
}

/// A reusable native GPU device, compiled pipelines and model weights.
pub struct Highlighter {
    engine: gpu::Engine,
}

impl Highlighter {
    /// Open a headless compute adapter and initialize the embedded model.
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            engine: gpu::Engine::new()?,
        })
    }

    /// Device and backend selected by wgpu, for diagnostics.
    pub fn adapter_name(&self) -> &str {
        &self.engine.name
    }

    /// Classify one complete source. Nonempty inputs are covered exactly once,
    /// including whitespace; empty inputs return no spans.
    pub fn classify(&mut self, source: &str) -> Result<Vec<TokenSpan>, Error> {
        let parts = features::prepare(source)?;
        let labels = self.engine.predict(&parts.features)?;
        let mut spans: Vec<TokenSpan> = Vec::new();
        let mut start = 0;
        for (end, label) in parts.ends.into_iter().zip(labels) {
            let class = SyntaxClass::decode(label);
            let confidence = f32::from(1 + (label >> 4)) / 16.0;
            if let Some(last) = spans.last_mut().filter(|s| s.class == class) {
                last.range.end = end;
                last.confidence = last.confidence.min(confidence);
            } else {
                spans.push(TokenSpan {
                    range: start..end,
                    class,
                    confidence,
                });
            }
            start = end;
        }
        Ok(spans)
    }

    /// Return borrowed, styled Ratatui text. LF, CRLF and CR become line breaks,
    /// preserving empty lines (including the final one). Other whitespace is kept.
    pub fn highlight<'s>(&mut self, source: &'s str) -> Result<Text<'s>, Error> {
        self.highlight_with(source, default_style)
    }

    /// Like [`Self::highlight`], with a caller-supplied class-to-style function.
    ///
    /// ```no_run
    /// use gpu_lexer_ratatui::{Highlighter, SyntaxClass, default_style};
    /// use ratatui::style::{Color, Modifier, Style};
    ///
    /// let mut lexer = Highlighter::new()?;
    /// let text = lexer.highlight_with("let x = 42;", |class| match class {
    ///     SyntaxClass::Keyword => Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
    ///     SyntaxClass::Number => Style::default().fg(Color::LightYellow),
    ///     other => default_style(other),
    /// })?;
    /// # Ok::<(), gpu_lexer_ratatui::Error>(())
    /// ```
    pub fn highlight_with<'s>(
        &mut self,
        source: &'s str,
        theme: impl FnMut(SyntaxClass) -> Style,
    ) -> Result<Text<'s>, Error> {
        Ok(render::styled_text(source, &self.classify(source)?, theme))
    }
}
