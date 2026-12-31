//! momo の読みから TTS への入力を作る。
//!
//! 1. [`momors_core::Predictor`] が漢字かな交じり文を仮名（点字の読みとマスあけ）にする。
//! 2. [`pronounce()`] が、それを句に分け、数字と記号に読みを付ける。仮名は書き換えない。
//! 3. [`layout`] が、音素の並びにする。アクセントの位置と無音の長さはここで決まる。
//! 4. feature `koyori` では、`koyori` モジュールがそれを Koyori-TTS Nano で声にする。
//!
//! momo 自身のアクセントの推定はまだ無く、句のアクセントはすべて [`Accent::Auto`] になる。
//! 今は Koyori-TTS Nano の推定を借りている。

#[cfg(feature = "koyori")]
pub mod koyori;
pub mod layout;
pub mod mora;
pub mod number;
pub mod pronounce;

pub use pronounce::{Accent, Pause, Phrase, Speech, Utterance, pronounce};

/// 1 行を読んで、句ごとの読みにする。
pub fn read(predictor: &momors_core::Predictor, text: &str) -> momors_core::Result<Speech> {
    let result = predictor.predict(text)?;
    Ok(pronounce(
        result.source_text(),
        result.kana_text(),
        &result.kana_to_source_char(),
    ))
}
