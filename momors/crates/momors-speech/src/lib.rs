//! momo の読みから TTS への入力を作る。
//!
//! 1. [`momors_core::Predictor`] が漢字かな交じり文を仮名（点字の読みとマスあけ）にする。
//! 2. [`pronounce()`] が、それを句に分け、数字・英字・記号に読みを付ける。仮名は書き換えない。
//!    読みが決まるのはここまでで、後の段階は受け取った仮名をそのまま読む。
//! 3. [`accent`] のモデルがあれば、元の漢字も見て、下がる所と句の切れ目を推定する。
//! 4. [`layout`] が、音素の並びにする。アクセントの位置と無音の長さはここで決まる。
//! 5. feature `koyori` では、`koyori` モジュールがそれを Koyori-TTS Nano で声にする。
//!
//! [`accent`] のモデルが無いときは、仮名だけを見る Koyori-TTS Nano の推定を借りる。

pub mod accent;
#[cfg(feature = "koyori")]
pub mod koyori;
pub mod latin;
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
