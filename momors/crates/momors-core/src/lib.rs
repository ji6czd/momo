//! # momors-core
//!
//! 日本語の漢字かな交じり文をカタカナに変換するライブラリ。
//!
//! ## 使い方
//!
//! ```no_run
//! use momors_core::{Predictor, PredictorConfig};
//!
//! # fn main() -> momors_core::Result<()> {
//! let config = PredictorConfig::new("braille_basic_large.mbm");
//!
//! let predictor: Predictor = Predictor::load(config)?;
//!
//! let result = predictor.predict("漢字混じりの文章")?;
//! println!("{}", result.kana_text());
//! # Ok(())
//! # }
//! ```

// ============================================================
// モジュール構成
// ============================================================
// pub mod: 外部に公開するモジュール
// mod    : クレート内部だけで使うモジュール
//
// 公開する型は `pub use` で lib.rs のトップレベルに引き上げて、
// 使う側が `momors_core::Predictor` のように短く書けるようにする。
// ============================================================

pub mod error;
pub mod prediction;

// 推論速度の内訳（語彙引き／読み／境界）を測る診断 API。feature `diagnostics` でのみ有効。
#[cfg(feature = "diagnostics")]
pub mod diag;

// 内部モジュール（実装が進んだら追加していく）
mod boundary;
// predict の段階別タイマー（feature `diagnostics` 無効時は no-op）
mod bracket;
mod char_type;
mod counter;
mod custom_dict;
mod feature;
mod featurize;
mod float_loader;
mod float_model;
mod kanji_number;
mod loader;
mod model;
mod model_file;
mod name_dict;
mod normalize;
mod numeric;
pub mod phase;
mod slot_reader;
mod vocab;
mod weight_model;

// mmap 化した場合の推論速度への影響を測る使い捨てベンチマーク。
// `docs/zerocopy-model-plan.md` の GO/NO-GO 判断材料。本番コードには含まれない。
#[cfg(test)]
mod mmap_experiment;

// 読み推論・境界推論を分離して1文字ずつ生の所要時間を出す使い捨て診断。
// 本番コードには含まれない。
#[cfg(test)]
mod char_latency_probe;

// コーパス全体を流して predict の段階別内訳を出す使い捨て診断。
// 語彙データ構造を変えたときの before/after を同じ物差しで比べる。本番コードには含まれない。
#[cfg(all(test, feature = "diagnostics"))]
mod phase_probe;

// ============================================================
// 公開 API の再エクスポート
// ============================================================

pub use error::{Error, Result};
pub use model_file::{LARGE_MODEL_FILE, MEDIUM_MODEL_FILE, model_file_name};
pub use prediction::{
    Contribution, DecisionSource, PredictionResult, Predictor, PredictorConfig, TraceResult,
    TraceRow, TraceSplit,
};
pub use slot_reader::{LineScores, SlotReader, SlotScores, SplitScore};

/// 量子化前 (`.mbmf`) の重みで推論する `Predictor`。
///
/// `.mbm`（int8 量子化）を読む既定の [`Predictor`] と同じ `predict()` API を
/// 持つため、量子化前後でテキスト推論の結果を直接比較できる
/// （`momo-compare-quant` CLI の用途）。
pub type FloatPredictor = Predictor<float_model::FloatMomoModel>;

/// カスタム辞書（フレーズ辞書）TSV を読み込めるか検証し、エントリ数を返す。
///
/// [`PredictorConfig::with_custom_dict_path`] に渡す前の下調べ用。辞書は利用者が
/// 手で書くため記法ミスが起こりやすく、モデル読み込みごと失敗させる前に理由を
/// 提示したい場面がある（エディタの辞書設定 UI など）。エラーは `Display` が
/// そのまま利用者向けの説明になる。
pub fn validate_custom_dict(path: impl AsRef<std::path::Path>) -> Result<usize> {
    let index = custom_dict::load_custom_dict(path.as_ref())?;
    Ok(index.values().map(Vec::len).sum())
}
