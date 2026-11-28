//! # momors-braille-document
//!
//! 点字ドキュメントの正本 [`BrailleDocument`] と、その整形・読み書き。エディタ
//! （FFI）と CLI のバックエンド。点字ファイル形式そのもの（印刷イメージとバイト列の
//! 相互変換）は [`momors_braille_format`] が受け持ち、本クレートはその上で正本との
//! あいだを取り持つ。
//!
//! - [`document`]: 正本 [`BrailleDocument`]。MBR テキスト codec を含む。
//! - [`formatter`]: 正本 → 印刷イメージ [`FormattedDocument`] の導出（[`render`]）とワードラップ。
//! - [`reader`]: BES / BET → 正本（印刷イメージからの復元）。
//! - [`writer`]: 正本 → 各種ファイル形式のバイト列（[`OutputFormat`]）。

pub mod document;
pub mod formatter;
pub mod reader;
pub mod writer;

pub use document::{
    BrailleDocument, DocumentConfig, PageBreak, PageNumberStyle, ParagraphEntry, Segment,
};
pub use formatter::{FormattedDocument, RenderedLine, render};
pub use reader::{read_bes, read_bet};
pub use writer::OutputFormat;
