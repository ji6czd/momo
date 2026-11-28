//! # momors-braille-format
//!
//! Braille file formats as a paged *print image*: decode BES / BET files and encode
//! BES, BASE and BRF (NABCC or Unicode braille). Everything goes through
//! [`PrintImage`] — pages of physical lines, exactly as the file lays them out.
//! Page header lines are kept as ordinary lines; deciding which lines are headers or
//! how lines group into paragraphs is left to the caller.
//!
//! 点字ファイル形式の読み書き。すべて印刷イメージ [`PrintImage`]（ページ × 物理行）を
//! 経由する。ファイルに書かれているとおりのページ・行を扱い、ヘッダ行の判定や段落への
//! 組み直しといった解釈はしない。
//!
//! - [`bes`]：BES（`%BET4`）の読み書き、BET（`%BET2`）の読み込み。
//! - [`base`]：BASE（`.bse`）の書き出し。
//! - [`brf`]：点字テキスト（`.brf`）の書き出しと、行単位のセル符号化。
//! - [`nabcc`]：Unicode 点字 → NABCC ASCII。
//!
//! ```
//! use momors_braille_format::{Line, PrintImage, read_bes, write_bes};
//!
//! let mut image = PrintImage::new(32, 22);
//! image.pages.push(vec![Line::new("⠁⠃⠉", true)]);
//! let bytes = write_bes(&image);
//! assert_eq!(read_bes(&bytes).unwrap(), image);
//! ```

pub mod base;
pub mod bes;
pub mod brf;
pub mod error;
pub mod image;
pub mod nabcc;

pub use base::write_base;
pub use bes::{read_bes, read_bet, write_bes};
pub use brf::{CellEncoding, PageSeparation, encode_lines, write_brf};
pub use error::{Error, Result};
pub use image::{Line, PrintImage};
pub use nabcc::{NabccCase, braille_to_nabcc};

/// README の例をドキュメントテストとして確かめる。
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
