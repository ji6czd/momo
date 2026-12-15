//! # momors-braille
//!
//! Braille translators for MOMO: Japanese kana to Japanese braille, English text to
//! Unified English Braille (grade 1 and grade 2), and Japanese braille back to kana.
//! Input and output are plain strings (Unicode braille U+2800..). Translation tables
//! are TOML data embedded in the crate. Kanji are not handled here: the input is the
//! kana reading. Reading braille files is in the sibling crate `momors-braille-format`.
//!
//! MOMO の点字変換器。かな列 ⇄ 日本語点字、英文 → UEB 点字を、文字列どうしで変換する。
//! 変換テーブルは TOML データとして埋め込んである。
//!
//! ## 構成
//!
//! - [`BrailleTranslator`]: 点訳の入口。行の言語を判定し、日本語／英語へ振り分ける。
//! - [`JapaneseTranslator`]: かな列 → 日本語点字。
//! - [`EnglishTranslator`]: 英文 → UEB 点字。
//! - [`BrailleBackTranslator`]: 日本語点字 → かな列（逆点訳）。1 行（段落）全体を先まで見て
//!   読む。セル単位の逐次変換（`step`）もできるが、先が見えないぶん読み方が違うことがある。
//! - [`Table`]: 変換テーブル（埋め込み: [`embedded_table`] / [`embedded_tables`]）。
//!
//! ## 使い方（変換）
//!
//! ```no_run
//! use momors_braille::JapaneseTranslator;
//!
//! # fn main() -> momors_braille::Result<()> {
//! let converter = JapaneseTranslator::from_embedded()?;
//! let result = converter.translate("アイウエオ")?;
//! println!("{}", result.braille_text());
//! # Ok(())
//! # }
//! ```
//!
//! ## 使い方（逆変換）
//!
//! ```no_run
//! use momors_braille::BrailleBackTranslator;
//!
//! # fn main() -> momors_braille::Result<()> {
//! let back = BrailleBackTranslator::from_embedded()?;
//! println!("{}", back.back_translate("⠁⠃⠉"));
//! # Ok(())
//! # }
//! ```

pub mod backtranslator;
mod braille_buf;
pub mod english_translator;
pub mod error;
mod foreign_quote;
pub mod japanese_translator;
pub mod table;
pub mod translator;
pub mod width;

pub use backtranslator::{
    BackTransResult, BackTransSegment, BackTransState, BackTransUnknownCharPolicy,
    BrailleBackTranslator, StepResult,
};
pub use english_translator::{EnglishResult, EnglishTranslator, embedded_english_displayname};
pub use error::{Error, Result};
pub use japanese_translator::{JapaneseResult, JapaneseTranslator, UnknownCharPolicy};
pub use table::{Table, embedded_table, embedded_tables};
pub use translator::{
    BrailleResult, BrailleTranslator, Language, detect_language, is_japanese_char,
};

/// README の例をドキュメントテストとして確かめる。
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
