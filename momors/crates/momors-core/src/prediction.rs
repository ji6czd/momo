//! 予測器の公開 API と推論ロジック本体。
//!
//! C++ 版の `predictor.hpp` / `predictor.cpp` に対応する。
//!
//! ## Rust らしさの設計
//!
//! - `Predictor::new` + `load()` の二段階を `Predictor::load(config)` に統合
//! - 失敗は例外ではなく [`Result`] で返す
//! - 入力は `&str`(UTF-8 が型で保証されている)
//! - [`PredictionResult`] のフィールドは直接公開せず、メソッド経由でアクセス
//! - 原文位置は **UTF-8 バイト位置** で統一 (C++ 版はコードポイント位置)

use crate::Error;
use std::path::{Path, PathBuf};

use crate::Result;
use crate::boundary::VocabRef;
use crate::bracket::{self, Role, Treatment};
use crate::char_type::{CharType, get_char_type};
use crate::counter::{CounterAction, arabic_run, counter_needs_gate, resolve_multi, resolve_phono};
use crate::feature::{FeatureKey, FeatureType};
use crate::featurize::{SourceEntry, compute_source_features, to_source_seq};
use crate::kanji_number::{big_unit_kana, kanji_number_labels, reads_as_number};
use crate::model::MomoModel;
use crate::numeric::{
    NumericFallback, convert_japanese_numeric, is_digit_label, is_kun_counter_signal,
};
use crate::phase::{self, Phase};
use crate::slot_reader::{AttachedReader, ReadingView, SlotReader};
use crate::weight_model::WeightModel;

// ============================================================
// 定数
// ============================================================

/// このラベルが付いた文字は、直前のラベルに含まれる扱い。
/// 出力時にはスキップする (ただし救済対象あり)。
const LABEL_CONTINUE: &str = "---";

/// このラベルが付いた文字は、スキップする (ただし NUMERIC は救済)。
pub(crate) const LABEL_SKIP: &str = "_";

/// 々 (同の字点) の Unicode コードポイント。
const CHAR_NOMA: u32 = 0x3005;

/// 々が繰り返す対象（直前の確定読み）を持たずに単独出現したとき（文頭・記号直後など、
/// 記号そのものへの言及）の固定読み。正式名称「どうのじてん」は長いため、点字で
/// 読んでもストレスの少ない短い読みに倒す。
const NOMA_STANDALONE_READING: &str = "ドー";

/// 人名辞書読みフォールバックを発動させる自信度の上限。
/// 人名スパン内の読みがこれ未満の自信度のとき、辞書の固定読みで置換する。
/// Python 版 `_LR_LOW_THRESHOLD` と対応。
const NAME_READING_CONF_THRESHOLD: f32 = 0.5;

/// LR_LOW 表示のしきい値。この自信度未満の LR 判定を「低自信度」に色分けする。
/// Python 版 `_LR_LOW_THRESHOLD` と対応。
const LR_LOW_THRESHOLD: f32 = 0.5;

// ============================================================
// DecisionSource
// ============================================================

/// 1文字ごとの読み決定の根拠。trace（`momo-inspect trace`）の色分け・タグ表示に使う。
///
/// Python 版 `predictor.DecisionSource` のうち、Rust core の推論経路が実際に生成する
/// ものだけを持つ（単一文字辞書は argmax の候補制約であって低自信度フォールバック
/// ではないため `FALLBACK_KANJI` は無い）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionSource {
    /// LR（読みモデル）の予測をそのまま採用。
    Lr,
    /// 自信度は低いが LR を採用（`conf < 0.5`）。
    LrLow,
    /// JAPANESE_NUMERIC のルールベース変換。
    FallbackNumeric,
    /// 助数詞（「N日」「Nつ」「N人」）のルールベース読み（特殊訓読み・桁＋接尾）。
    FallbackCounter,
    /// 々（同の字点）の繰り返し処理。
    FallbackRepeat,
    /// かな直接変換フォールバック（モデル予測がひらがなに対して不正）。
    FallbackKana,
    /// 文字消失を防ぐ救済（孤立 CONTINUE 等）。
    FallbackOrphan,
    /// 人名辞書の固定読み（低自信度フォールバック）。
    DictName,
    /// カスタム辞書（フレーズ辞書）による読みの完全上書き。
    DictCustom,
    /// 記号・空白・英字などの素通し。
    Bypass,
    /// 読みの別推論器（BERT など、[`SlotReader`]）の予測を採用。
    Bert,
}

impl DecisionSource {
    /// Python 版のタグ文字列と一致する短い表示名を返す。
    pub fn as_str(self) -> &'static str {
        match self {
            DecisionSource::Lr => "LR",
            DecisionSource::LrLow => "LR_LOW",
            DecisionSource::FallbackNumeric => "FALLBACK_NUM",
            DecisionSource::FallbackCounter => "FALLBACK_COUNTER",
            DecisionSource::FallbackRepeat => "FALLBACK_々",
            DecisionSource::FallbackKana => "FALLBACK_KANA",
            DecisionSource::FallbackOrphan => "FALLBACK_ORPH",
            DecisionSource::DictName => "DICT_NAME",
            DecisionSource::DictCustom => "DICT_CUSTOM",
            DecisionSource::Bypass => "BYPASS",
            DecisionSource::Bert => "BERT",
        }
    }
}

/// マスをあけるという判断。あけるときだけ作る。
#[derive(Debug, Clone, Copy)]
struct Split {
    /// マスをあける確率。空白の自信度としてそのまま出す。
    prob: f32,
    /// 確率を出したもの（BERT は `Bert`・境界モデルは `Lr`）。
    source: DecisionSource,
}

// ============================================================
// 診断（trace / explain）結果
// ============================================================

/// 1特徴量の寄与度。`weight` は採用クラスに対する重み（値は 0/1 なので実質重み）。
#[derive(Debug, Clone)]
pub struct Contribution {
    pub feature: String,
    pub weight: f32,
}

/// trace の1原文文字ぶんの行。
#[derive(Debug, Clone)]
pub struct TraceRow {
    /// 原文の1文字（複合ユニットでも先頭文字のバイト位置基準の1文字）。
    pub source: char,
    /// この文字に対応するかな（無ければ空文字列＝スキップ）。後ろのマスあけは含めない。
    pub kana: String,
    /// 決定根拠（この文字の最初のかなのタグ）。かなが無い場合は `None`。
    pub decision: Option<DecisionSource>,
    /// 自信度（この文字のかなの最小値）。かなが無い場合は `None`。
    pub confidence: Option<f32>,
    /// この文字の後ろに入れたマスあけ。入れていなければ `None`。
    pub split: Option<TraceSplit>,
    /// 上位特徴量寄与度（LR / LR_LOW の行のみ・`top_n>0` のとき）。
    pub contributions: Vec<Contribution>,
}

/// trace の行の後ろに入れたマスあけ。
#[derive(Debug, Clone, Copy)]
pub struct TraceSplit {
    /// 確率を出したもの（BERT は `Bert`・境界モデルは `Lr`、規則で入れたものはその規則）。
    pub decision: DecisionSource,
    /// マスをあける確率（規則で入れたものは 1.0）。
    pub confidence: f32,
}

/// `Predictor::trace` の結果。
#[derive(Debug, Clone)]
pub struct TraceResult {
    pub source_text: String,
    pub kana_text: String,
    pub rows: Vec<TraceRow>,
}

// ============================================================
// PredictorConfig
// ============================================================

/// 予測器の設定。
///
/// ビルダーパターンで `.with_xxx(...)` を連鎖させて作る。
/// 必須引数のモデルパスだけ [`new`] で受け取り、その他はデフォルト値を持つ。
///
/// ```no_run
/// use momors_core::PredictorConfig;
///
/// let config = PredictorConfig::new("braille_basic_large.mbm")
///     .with_numeric_confidence_threshold(0.5);
/// ```
///
/// [`new`]: PredictorConfig::new
#[derive(Debug, Clone)]
pub struct PredictorConfig {
    pub(crate) model_path: PathBuf,
    pub(crate) single_char_dict_path: Option<PathBuf>,
    pub(crate) custom_dict_path: Option<PathBuf>,
    pub(crate) numeric_confidence_threshold: f32,
}

impl PredictorConfig {
    /// モデルファイルのパスを指定して新規作成する。
    pub fn new(model_path: impl AsRef<Path>) -> Self {
        Self {
            model_path: model_path.as_ref().to_path_buf(),
            numeric_confidence_threshold: 0.5,
            single_char_dict_path: None,
            custom_dict_path: None,
        }
    }

    /// JAPANESE_NUMERIC ルールベース変換を発動させる自信度の上限を設定する。
    pub fn with_numeric_confidence_threshold(mut self, value: f32) -> Self {
        self.numeric_confidence_threshold = value;
        self
    }

    /// 単一文字辞書ファイル (.tsv) のパスを設定する。
    /// 設定すると推論時に辞書の読みに候補が制約される（漢字・算用数字）。
    pub fn with_single_char_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.single_char_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// カスタム辞書ファイル (.tsv) のパスを設定する。
    /// 設定すると、辞書にマッチしたフレーズの読みを完全に上書きする
    /// （`docs/dataset_raw_rule.md` §8 参照）。既定では無効（モデルへの
    /// 同梱は無い＝ユーザー/文書固有の外部ファイル専用）。
    pub fn with_custom_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.custom_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn numeric_confidence_threshold(&self) -> f32 {
        self.numeric_confidence_threshold
    }
}

// ============================================================
// PredictionResult
// ============================================================

/// 1 回の予測の結果。
///
/// フィールドは公開せず、アクセサ経由で参照する。
/// これにより内部表現を変更しても利用側のコードを壊さない。
#[derive(Debug, Clone)]
pub struct PredictionResult {
    pub(crate) source_text: String,
    pub(crate) kana_text: String,
    pub(crate) confidences: Vec<f32>,
    /// 各かなバイトの決定根拠。`confidences` と同じ長さ・整列で、trace 用。
    pub(crate) decision_sources: Vec<DecisionSource>,
    /// かなのバイト位置 → 原文の **UTF-8 バイト位置**
    pub(crate) kana_to_src_index: Vec<usize>,
    /// 原文の **UTF-8 バイト位置** → かなのバイト位置のリスト
    pub(crate) src_to_kana_index: Vec<Vec<usize>>,
}

impl PredictionResult {
    /// 入力された原文 (UTF-8)。
    pub fn source_text(&self) -> &str {
        &self.source_text
    }

    /// 変換後のかな (UTF-8)。
    pub fn kana_text(&self) -> &str {
        &self.kana_text
    }

    /// 各かなバイトの自信度のスライス。
    /// `len()` は `kana_text().len()` と同じ。
    ///
    /// マスあけの空白（原文に無い空白）は、そこでマスをあける確率（0.5 以上）。
    /// 規則で入れたマスあけ（カスタム辞書の内部の区切り）は 1.0。
    pub fn confidences(&self) -> &[f32] {
        &self.confidences
    }

    /// 各かなバイトの決定根拠のスライス。`confidences()` と同じ長さ・整列。
    ///
    /// マスあけの空白は、その確率を出したもの（BERT は `Bert`・境界モデルは `Lr`、
    /// 規則で入れたものはその規則）。
    pub fn decision_sources(&self) -> &[DecisionSource] {
        &self.decision_sources
    }

    /// マスあけの空白を1つ書き出す。`orig_idx` は空白を帰属させる原文の位置。
    fn push_split(&mut self, orig_idx: usize, split: Split) {
        self.kana_text.push(' ');
        self.kana_to_src_index.push(orig_idx);
        self.confidences.push(split.prob);
        self.decision_sources.push(split.source);
    }

    /// 「かなのバイト位置 → 原文の UTF-8 バイト位置」のマッピング。
    pub fn kana_to_source(&self) -> &[usize] {
        &self.kana_to_src_index
    }

    /// 「原文の UTF-8 バイト位置 → かなのバイト位置の列」のマッピング。
    pub fn source_to_kana(&self) -> &[Vec<usize>] {
        &self.src_to_kana_index
    }

    // ============================================================
    // Python 互換: セグメント分割 / フォーマット
    // ============================================================

    /// 境界スペースで原文を分割したスライスのリストを返す。
    ///
    /// 境界がまったくない場合は原文全体を含む 1 要素のスライスを返す。
    /// Python の `get_source_segments()` に相当する。
    pub fn get_source_segments(&self) -> Vec<&str> {
        if self.source_text.is_empty() {
            return Vec::new();
        }

        let mut segments: Vec<&str> = Vec::new();
        let mut current_start: usize = 0;

        for (k, ch) in self.kana_text.char_indices() {
            if ch == ' ' {
                let src_byte = self.kana_to_src_index[k];
                let char_end = src_byte
                    + self.source_text[src_byte..]
                        .chars()
                        .next()
                        .map_or(0, |c| c.len_utf8());
                let seg = &self.source_text[current_start..char_end];
                if !seg.is_empty() {
                    segments.push(seg);
                }
                current_start = char_end;
            }
        }

        let remaining = &self.source_text[current_start..];
        if !remaining.is_empty() {
            segments.push(remaining);
        }

        segments
    }

    /// 点字の分かち書きに沿って原文を `/` で区切って返す。
    ///
    /// Python の `format_source_segmented()` に相当する。
    pub fn format_source_segmented(&self) -> String {
        self.get_source_segments().join("/")
    }

    /// 各ソース文字に対応するかな部分を `/` で区切って返す。
    ///
    /// Python の `format_segmented()` に相当する。
    pub fn format_segmented(&self) -> String {
        // かな列: バイト位置 → コードポイントインデックス の逆引き
        let kana_char_starts: std::collections::HashMap<usize, usize> = self
            .kana_text
            .char_indices()
            .enumerate()
            .map(|(ci, (byte, _))| (byte, ci))
            .collect();
        let kana_chars: Vec<char> = self.kana_text.chars().collect();

        let mut segments: Vec<String> = Vec::new();

        for (src_byte, _) in self.source_text.char_indices() {
            let kana_bytes = &self.src_to_kana_index[src_byte];
            if kana_bytes.is_empty() {
                continue;
            }

            let mut current = String::new();
            for &kb in kana_bytes {
                // バイト位置がコードポイント先頭のときのみ処理（重複排除）
                if let Some(&ci) = kana_char_starts.get(&kb) {
                    let ch = kana_chars[ci];
                    if ch == ' ' {
                        if !current.is_empty() {
                            segments.push(std::mem::take(&mut current));
                        }
                        segments.push(" ".to_string());
                    } else {
                        current.push(ch);
                    }
                }
            }
            if !current.is_empty() {
                segments.push(current);
            }
        }

        segments.join("/")
    }

    // ============================================================
    // Python 互換: コードポイント単位のインデックス変換
    // ============================================================

    /// かなのコードポイント位置 → 原文のコードポイント位置 のマッピング。
    ///
    /// Python の `kana_to_src_index` と互換性がある。
    /// 内部では UTF-8 バイト位置を使っているためこのメソッドで変換する。
    pub fn kana_to_source_char(&self) -> Vec<usize> {
        let src_char_starts: Vec<usize> = self.source_text.char_indices().map(|(b, _)| b).collect();

        let mut result = Vec::with_capacity(self.kana_text.chars().count());
        let mut kana_byte = 0;
        for ch in self.kana_text.chars() {
            let src_byte = self.kana_to_src_index[kana_byte];
            let char_idx = src_char_starts.binary_search(&src_byte).unwrap_or(0);
            result.push(char_idx);
            kana_byte += ch.len_utf8();
        }
        result
    }

    /// 原文のコードポイント位置 → かなのコードポイント位置のリスト。
    ///
    /// Python の `src_to_kana_index` と互換性がある。
    pub fn source_to_kana_char(&self) -> Vec<Vec<usize>> {
        let kana_byte_to_char: std::collections::HashMap<usize, usize> = self
            .kana_text
            .char_indices()
            .enumerate()
            .map(|(ci, (byte, _))| (byte, ci))
            .collect();

        self.source_text
            .char_indices()
            .map(|(src_byte, _)| {
                self.src_to_kana_index[src_byte]
                    .iter()
                    .filter_map(|&kb| kana_byte_to_char.get(&kb).copied())
                    .collect()
            })
            .collect()
    }

    /// 点字のコードポイント位置 → 原文のコードポイント位置 のマッピング。
    ///
    /// `kana_to_braille` には `JapaneseResult::kana_to_braille()` を渡す。
    /// `braille_char_count` には点字テキストのコードポイント数を渡す。
    ///
    /// 各点字位置はそのセルを生成したかな文字を経由して原文位置に帰属する。
    /// 開始フラグ（⠼ ⠰ ⠠）はそのフラグを発動させた原文文字のインデックスに帰属し、
    /// 終了フラグ（⠤ など）とクラス遷移スペースは直前の原文文字に帰属する
    /// （`JapaneseTranslator` が `brl_pos` を遷移スペースの直後・開始フラグの前で記録するため）。
    ///
    /// **各点字セルは「最初にその位置を指したかな文字」に帰属**し、どのかなも指さない
    /// 位置（穴）は直前のセルの帰属を繰り越す。複数のかなが同じ点字先頭を指すとき
    /// （複合音 キャ→⠈⠡、および半角合成 ｷﾞ→ギ）は**先頭のかな**（基字）に帰属する。
    /// 半角合成では ｷ と ﾞ が別々の原文文字なので、`[start, next)` の範囲方式では
    /// 空範囲になった ｷ が取りこぼされ ﾞ に両セルが渡ってしまう。先書き優先にすることで
    /// [`source_to_braille_char`](Self::source_to_braille_char) と往復整合する
    /// （momors-braille の `invert_text_to_braille` と同じ流儀）。
    pub fn braille_char_to_source(
        &self,
        kana_to_braille: &[usize],
        braille_char_count: usize,
    ) -> Vec<usize> {
        let kana_to_src = self.kana_to_source_char();

        // 各セルを「最初にそこへ来たかな」の原文位置で埋める（先書き優先）。
        let mut result = vec![usize::MAX; braille_char_count];
        for (i, &p) in kana_to_braille.iter().enumerate() {
            if p < braille_char_count && result[p] == usize::MAX {
                result[p] = kana_to_src.get(i).copied().unwrap_or(0);
            }
        }

        // 穴（どのかなも指さない位置）は直前のセルの帰属を繰り越す。
        let mut last = 0;
        for slot in result.iter_mut() {
            if *slot == usize::MAX {
                *slot = last;
            } else {
                last = *slot;
            }
        }

        result
    }

    /// 原文のコードポイント位置 → 点字のコードポイント位置のリスト。
    ///
    /// `kana_to_braille` には `JapaneseResult::kana_to_braille()` を渡す。
    /// 複合音（キャ など）は 2 つのかな文字が同一の点字位置を指すため、
    /// 重複を除いた昇順リストを返す。
    pub fn source_to_braille_char(&self, kana_to_braille: &[usize]) -> Vec<Vec<usize>> {
        self.source_to_kana_char()
            .into_iter()
            .map(|kana_indices| {
                let mut braille: Vec<usize> = kana_indices
                    .iter()
                    .filter_map(|&ki| kana_to_braille.get(ki).copied())
                    .collect();
                braille.dedup();
                braille
            })
            .collect()
    }
}

// ============================================================
// Predictor
// ============================================================

/// 予測器本体。
///
/// [`PredictorConfig`] を渡して [`load`] するとモデルを読み込んだ
/// 状態のインスタンスが得られる。読み込み済みなので即 [`predict`] できる。
///
/// 重みの持ち方は型パラメータ `M` で切り替える。既定の [`MomoModel`]
/// （`.mbm`、int8 量子化）を使う場合は `Predictor` とだけ書けば良い。
/// 量子化前の float32 (`.mbmf`) を使いたい場合は [`crate::FloatPredictor`]
/// （`Predictor<FloatMomoModel>` の別名）を使う。両者は同じ `predict()` API を
/// 持つため、量子化前後でテキスト推論の結果を直接比較できる。
///
/// [`load`]: Predictor::load
/// [`predict`]: Predictor::predict
#[derive(Debug)]
pub struct Predictor<M: WeightModel = MomoModel> {
    config: PredictorConfig,
    model: M,
    /// ソート済み単一文字辞書（漢字・算用数字）。binary_search でルックアップする。
    ///
    /// 各読みはロード時にモデルのクラス id へ解決済み（昇順・重複なし）。モデルのクラスに
    /// 無い読みは落とす。推論時は候補 id のスコアを比べるだけで済み、1 文字ごとに
    /// 全クラスのラベル文字列を走査しない（ESP32-P4 で 1 文字 ≈270 µs を占めていた）。
    single_char_dict: Vec<(char, Vec<usize>)>,
    /// カスタム辞書（フレーズ単位の読み完全上書き）。モデル同梱は無く、
    /// `custom_dict_path` の明示指定が無ければ常に空。
    custom_dict: crate::custom_dict::CustomDictIndex,
    /// 読みラベル → クラス id の逆引き。ラベルのバイト順に並べたクラス id の順列で、
    /// `binary_search` で引く（ファイル内の順序に依存せず、RAM は n_classes × 4B）。
    /// `read_p*` 特徴量（確定済みの前方読み）のペイロードに使う。
    class_order: Vec<u32>,
    /// 読みの別推論器（BERT など）。設定されていれば、漢字・漢数字の読みは
    /// LR ではなくこちらの候補から選び、推論器が確率を付けた切れ目のマスあけは
    /// 境界モデルではなくその確率で決める（[`Predictor::set_slot_reader`]）。
    slot_reader: Option<AttachedReader>,
}

/// 読みを選んだ結果。
#[derive(Debug, Clone, Copy)]
struct ReadPick {
    /// 読みモデルのクラス id。
    cls: usize,
    /// 自信度。LR は線形スコアの sigmoid、別推論器は候補内 softmax の確率。
    conf: f32,
    /// 別推論器（[`SlotReader`]）が決めたか。
    by_reader: bool,
}

impl ReadPick {
    /// この読みの決定根拠（自信度による LR / LR_LOW の区別はしない）。
    fn source(self) -> DecisionSource {
        if self.by_reader {
            DecisionSource::Bert
        } else {
            DecisionSource::Lr
        }
    }
}

/// クラス id をラベルのバイト順に並べた順列を作る。
fn build_class_order(classes: &[String]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..classes.len() as u32).collect();
    order.sort_by(|&a, &b| {
        classes[a as usize]
            .as_bytes()
            .cmp(classes[b as usize].as_bytes())
    });
    order
}

impl<M: WeightModel> Predictor<M> {
    /// 設定からモデルを読み込んで予測器を構築する。
    ///
    /// 単一文字辞書は `single_char_dict_path` の明示指定があればそれを使い、
    /// なければモデルファイルに同梱された辞書（学習時と同一）を使う。
    pub fn load(config: PredictorConfig) -> Result<Self> {
        let mut model = M::load(config.model_path())?;
        let single_char_dict = if let Some(ref path) = config.single_char_dict_path {
            load_single_char_dict(path)?
        } else {
            model.take_single_char_dict()
        };
        let single_char_dict = resolve_single_char_dict(single_char_dict, model.read_classes());
        let custom_dict = if let Some(ref path) = config.custom_dict_path {
            crate::custom_dict::load_custom_dict(path)?
        } else {
            crate::custom_dict::CustomDictIndex::new()
        };
        let class_order = build_class_order(model.read_classes());
        Ok(Self {
            config,
            model,
            single_char_dict,
            custom_dict,
            class_order,
            slot_reader: None,
        })
    }

    /// バイト列からモデルを読み込んで予測器を構築する (WASM / インメモリ用)。
    ///
    /// デフォルト設定 (numeric_confidence_threshold=0.5) を使用する。
    /// 単一文字辞書はモデルファイルに同梱されたものを使う。
    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self> {
        let mut model = M::load_from_bytes(bytes)?;
        let config = PredictorConfig {
            model_path: PathBuf::from("<memory>"),
            numeric_confidence_threshold: 0.5,
            single_char_dict_path: None,
            custom_dict_path: None,
        };
        let single_char_dict =
            resolve_single_char_dict(model.take_single_char_dict(), model.read_classes());
        let class_order = build_class_order(model.read_classes());
        Ok(Self {
            config,
            model,
            single_char_dict,
            custom_dict: crate::custom_dict::CustomDictIndex::new(),
            class_order,
            slot_reader: None,
        })
    }

    /// 読みの別推論器（BERT など）を設定する。以後の推論では、推論器が候補を付けた
    /// 漢字・漢数字の読みを、LR ではなくその候補から選ぶ。推論器が切れ目に
    /// マスあけの確率を付けていれば、その切れ目は境界モデルではなくその確率で決める
    /// （英数字ラン内部を割らないなどの規則は従来どおり）。
    ///
    /// 推論器のラベルはここで読みモデルのクラスに解決する。戻り値は、クラスに無くて
    /// 使えないラベルの一覧（推論器とモデルの学習データがずれていないかの確認用）。
    pub fn set_slot_reader(&mut self, reader: Box<dyn SlotReader>) -> Vec<String> {
        let mut unknown = Vec::new();
        let label_map = reader
            .labels()
            .iter()
            .map(|label| {
                let id = self.read_class_id(label);
                if id.is_none() {
                    unknown.push(label.clone());
                }
                id
            })
            .collect();
        self.slot_reader = Some(AttachedReader { reader, label_map });
        unknown
    }

    /// 読みの別推論器が設定されているか。
    pub fn has_slot_reader(&self) -> bool {
        self.slot_reader.is_some()
    }

    /// 読みラベル文字列 → クラス id。モデルのクラスに無ければ `None`。
    fn read_class_id(&self, label: &str) -> Option<u32> {
        let classes = self.model.read_classes();
        self.class_order
            .binary_search_by(|&id| classes[id as usize].as_bytes().cmp(label.as_bytes()))
            .ok()
            .map(|pos| self.class_order[pos])
    }

    /// 1 文字（コードポイント）をラベルとみなしてクラス id を引く（割り当てなし）。
    fn read_class_id_cp(&self, cp: u32) -> Option<u32> {
        let ch = char::from_u32(cp)?;
        let mut buf = [0u8; 4];
        self.read_class_id(ch.encode_utf8(&mut buf))
    }

    /// 位置 `i` の読みモデル入力 = 静的特徴量 id + 確定済みの前方読み特徴量 id。
    ///
    /// `decided[i-k]`（k = 1..=3）が確定していて語彙にあるものだけを足す
    /// （未確定・語彙外は沈黙＝生文字特徴量だけの判定に戻る）。
    fn read_feat_ids<'a>(
        &self,
        static_ids: &[u32],
        decided: &[Option<u32>],
        i: usize,
        buf: &'a mut Vec<u32>,
    ) -> &'a [u32] {
        buf.clear();
        buf.extend_from_slice(static_ids);
        for k in 1..=3 {
            let Some(cls) = i.checked_sub(k).and_then(|j| decided[j]) else {
                continue;
            };
            let key = FeatureKey::char_1(FeatureType::read_prev(k).unwrap(), cls);
            if let Some(id) = self.model.vocab_find(&key) {
                buf.push(id);
            }
        }
        buf
    }

    /// 人間可読な特徴量名。`read_p*` はクラス添字をラベル文字列に戻す
    /// （`read_p1=オトトイ`）。それ以外は [`FeatureKey`] の `Display` と同じ。
    pub fn feature_name(&self, key: &FeatureKey) -> String {
        if key.feature_type.is_read_prev()
            && let Some(label) = self.model.read_class(key.cp[0])
        {
            let k = key.feature_type as u8 - FeatureType::ReadPrev1 as u8 + 1;
            return format!("read_p{k}={label}");
        }
        key.to_string()
    }

    /// 特徴量名を [`FeatureKey`] に解析する。[`FeatureKey::parse_name`] に加えて、
    /// `read_p*` のラベル文字列形（`read_p1=オトトイ`）をモデルのクラス表で解決する。
    pub fn parse_feature_name(&self, name: &str) -> Option<FeatureKey> {
        if let Some(k) = FeatureKey::parse_name(name) {
            return Some(k);
        }
        let (prefix, label) = name.split_once('=')?;
        let k = prefix.strip_prefix("read_p")?.parse::<usize>().ok()?;
        let ft = FeatureType::read_prev(k)?;
        Some(FeatureKey::char_1(ft, self.read_class_id(label)?))
    }

    /// 設定を参照する。
    /// 内部の重みモデルへの参照（診断用）。
    #[cfg(feature = "diagnostics")]
    pub(crate) fn model(&self) -> &M {
        &self.model
    }

    pub fn config(&self) -> &PredictorConfig {
        &self.config
    }

    /// モデルの特徴量次元数。
    pub fn n_features(&self) -> u32 {
        self.model.n_features()
    }

    /// モデルの読みラベル数。
    pub fn n_classes(&self) -> u32 {
        self.model.n_classes()
    }

    /// 文字列を予測してかなに変換する。
    ///
    /// C++ 版 `Predictor::predict()` とフィーチャーパリティ:
    ///
    /// - bypass (記号系)
    /// - ALPHA (読みは素通し・境界だけ境界モデルに委ねる)
    /// - JAPANESE_NUMERIC ルールベース変換 (`digit_table` / `kurai_fallback`)
    /// - 々フォールバック (直前漢字の読みを繰り返す)
    /// - LABEL_CONTINUE 救済 (孤立、NUMERIC、小書き仮名)
    /// - LABEL_SKIP 救済 (NUMERIC)
    /// - 境界モデルによるスペース挿入
    pub fn predict(&self, text: &str) -> Result<PredictionResult> {
        let _total = phase::Guard::new(Phase::Total);
        // --- 正規化 ---
        // 康煕部首・CJK互換漢字等の畳み込みに加え、欧文リガチャ等の1→N展開を
        // 行う。Python 版 predict() の normalize_input() 呼び出しと対応。
        // パイプラインは正規化後テキスト基準で動かし、最後に原文基準へ戻す。
        let t = phase::start();
        let normalized = crate::normalize::normalize_input(text);
        phase::add(Phase::Normalize, t);
        // 読みの別推論器は、括弧の注釈も含めた行全体を一度に読む（学習時と同じ入力）。
        let t = phase::start();
        let line = match &self.slot_reader {
            Some(r) => Some(r.read_line(&normalized.text)?),
            None => None,
        };
        phase::add(Phase::SlotReader, t);
        let mut result =
            self.predict_with_brackets(&normalized.text, ReadingView::new(line.as_ref()))?;
        if let Some(byte_map) = &normalized.byte_map {
            remap_result_to_source(&mut result, text, byte_map);
        }
        Ok(result)
    }

    /// 括弧を扱いつつ推論する。
    ///
    /// 括弧種によって扱いが2通りある（[`crate::bracket::Treatment`]）:
    ///
    /// - **Aside（注釈系）**: span ごと本文から抜き、中身は独立に推論して前の語へ
    ///   食いつけて合成する。フラット化すると `オケオーケストラ` のような実在しない
    ///   隣接ができ、特徴量ウィンドウが偽の文脈をまたぐため。
    /// - **Inline（引用系）**: 本文からは外さない。中身と一緒にそのまま推論へ
    ///   乗せる ─ 読みは他の記号と同じく bypass、直後のマスあけは境界モデルに
    ///   委ねる（ALPHA・カタカナと同型。`CharType::skips_boundary_check` 参照）。
    ///   これにより閉じ括弧自身が自分の直後のマスあけを判定できる
    ///   （直前の実文字の判定を借用する必要が無い）。
    ///
    /// どちらも特徴量計算（bigram/trigram/kanji_run等）は実文字ではなく
    /// `INLINE_OPEN_TOKEN`/`INLINE_CLOSE_TOKEN`/`ASIDE_TOKEN`
    /// （[`crate::bracket`] 参照）に置き換えたビューから取る。個々の括弧字形は
    /// 特徴量にとって希少すぎて汎化しないため。出力・ctype分岐・境界判定は
    /// 常に実文字ベースの `text`/`outer.text` 基準のまま。
    ///
    /// 入出力の座標系は引数 `text` 基準。括弧が無ければ最終的に
    /// [`predict_normalized_with_feature_text`] へオーバーヘッドゼロで届く。
    /// Aside の中身は本関数を再帰的に通すので、入れ子や中身の引用符も扱える。
    ///
    /// [`predict_normalized_with_feature_text`]: Predictor::predict_normalized_with_feature_text
    ///
    /// `readings` は `text` の座標で見た、別推論器の読みの候補。
    fn predict_with_brackets(
        &self,
        text: &str,
        readings: ReadingView<'_>,
    ) -> Result<PredictionResult> {
        // --- Aside span を本文から抜く ---
        let (outer, spans) = extract_aside_spans(text);

        // --- 特徴量計算専用ビューを組み立てる ---
        // Aside span は ASIDE_TOKEN に、Inline括弧は INLINE_OPEN/CLOSE_TOKEN に
        // 置換する（出力・ctype分岐・境界判定は常に outer.text 基準の実文字の
        // まま、一切変えない）。
        let feature_text = if spans.is_empty() {
            replace_inline_brackets_with_token(text)
        } else {
            replace_inline_brackets_with_token(&replace_aside_spans_with_token(text, &spans))
        };
        let outer_readings = if spans.is_empty() {
            readings
        } else {
            readings.mapped(&outer.byte_map)
        };
        let mut result =
            self.predict_normalized_with_feature_text(&outer.text, &feature_text, outer_readings)?;
        if !spans.is_empty() {
            // outer 座標 → text 座標
            remap_result_to_source(&mut result, text, &outer.byte_map);
        }

        // --- 各 Aside span の中身を独立に推論して原子を組む ---
        let mut atoms = Vec::with_capacity(spans.len());
        for sp in &spans {
            let inner = self.predict_with_brackets(
                &text[sp.content.clone()],
                readings.shifted(sp.content.start),
            )?;
            let offset = sp.content.start;
            let mut kana = String::new();
            let mut srcs = Vec::new();
            let mut confs = Vec::new();
            let mut decs = Vec::new();
            // 開き括弧
            kana.push(sp.open);
            srcs.extend(std::iter::repeat_n(sp.pos, sp.open.len_utf8()));
            confs.extend(std::iter::repeat_n(1.0, sp.open.len_utf8()));
            decs.extend(std::iter::repeat_n(
                DecisionSource::Bypass,
                sp.open.len_utf8(),
            ));
            // 中身（インデックスは text 座標へずらす）
            kana.push_str(&inner.kana_text);
            srcs.extend(inner.kana_to_src_index.iter().map(|&s| s + offset));
            confs.extend_from_slice(&inner.confidences);
            decs.extend_from_slice(&inner.decision_sources);
            // 閉じ括弧
            kana.push(sp.close);
            srcs.extend(std::iter::repeat_n(sp.close_pos, sp.close.len_utf8()));
            confs.extend(std::iter::repeat_n(1.0, sp.close.len_utf8()));
            decs.extend(std::iter::repeat_n(
                DecisionSource::Bypass,
                sp.close.len_utf8(),
            ));

            atoms.push(Atom {
                pos: sp.pos,
                kana,
                srcs,
                confs,
                decs,
            });
        }
        splice_atoms(&mut result, text, atoms);
        Ok(result)
    }

    /// 正規化済みテキストに対する推論本体。
    ///
    /// 結果の source_text とインデックスは正規化後テキスト基準。
    ///
    /// `feature_text` は `text` と同じ実文字を同じ相対順序で含むが、括弧の
    /// 位置が INLINE_OPEN_TOKEN/INLINE_CLOSE_TOKEN/ASIDE_TOKEN
    /// （bracket.rs参照）に置き換えられている場合がある。これにより
    /// bigram/trigram/kanji_run/kanji_pos_first 等の特徴量が「括弧がそこに
    /// あった」ことを認識できる。出力・ctype分岐・境界判定は常に `text` 基準。
    /// `feature_text` 側で `ASIDE_TOKEN` になっている位置は `text` 側に対応する
    /// 実文字が無い（span丸ごと1トークンに圧縮されている）ため特徴量計算後に
    /// フィルタして除くが、`INLINE_OPEN_TOKEN`/`INLINE_CLOSE_TOKEN` は
    /// `text` 側にも同じ位置に実文字（括弧そのもの）が1:1で存在するので
    /// フィルタしない。
    /// `feature_text == text` のとき（大多数のケース、括弧の無い通常入力）は
    /// 従来と全く同じ経路を通る（オーバーヘッドゼロ）。
    ///
    /// `readings` は `text` の座標で見た、別推論器の読みの候補（無ければ空）。
    fn predict_normalized_with_feature_text(
        &self,
        text: &str,
        feature_text: &str,
        readings: ReadingView<'_>,
    ) -> Result<PredictionResult> {
        // --- 初期化 ---
        let mut result = PredictionResult {
            source_text: text.to_string(),
            kana_text: String::new(),
            confidences: Vec::new(),
            decision_sources: Vec::new(),
            kana_to_src_index: Vec::new(),
            src_to_kana_index: vec![Vec::new(); text.len()],
        };

        if text.is_empty() {
            return Ok(result);
        }

        // --- 前処理 ---
        let t = phase::start();
        let source_seq = to_source_seq(text);
        let n = source_seq.len();
        if n == 0 {
            return Ok(result);
        }

        // 人名辞書マッチ (B/I フラグ + ユニット別固定読み)。辞書なしモデルでは
        // 全て O で、NameFlag* 特徴量は発火しない。name_readings（読みの
        // フォールバックに使う）は常に実文字ベースの source_seq から計算する。
        let (name_flags, name_readings) =
            crate::name_dict::compute_name_matches(&source_seq, self.model.name_dict());
        phase::add(Phase::Source, t);
        let t = phase::start();

        let all_feat_keys: Vec<Vec<FeatureKey>> = if feature_text == text {
            compute_source_features(&source_seq, &name_flags)
        } else {
            // 特徴量専用ビュー: ASIDE_TOKEN（span丸ごと1文字に圧縮したプレース
            // ホルダ）の行だけをフィルタして除く。INLINE_OPEN_TOKEN/
            // INLINE_CLOSE_TOKEN は `text` 側にも同じ位置に実文字（括弧そのもの）
            // が1:1で存在するのでフィルタしない ─ そのままその行自身の
            // feat_keysとして使う。
            let feat_seq = to_source_seq(feature_text);
            let (feat_name_flags, _) =
                crate::name_dict::compute_name_matches(&feat_seq, self.model.name_dict());
            let feat_keys = compute_source_features(&feat_seq, &feat_name_flags);
            let filtered: Vec<Vec<FeatureKey>> = feat_seq
                .iter()
                .zip(feat_keys)
                .filter(|(entry, _)| entry.cp != crate::bracket::ASIDE_TOKEN as u32)
                .map(|(_, keys)| keys)
                .collect();
            debug_assert_eq!(
                filtered.len(),
                n,
                "特徴量専用ビューのフィルタ後の行数が実テキストの文字数と一致しません"
            );
            filtered
        };
        phase::add(Phase::Featurize, t);
        let t = phase::start();
        let (all_feat_ids, all_feat_refs) = resolve_all(&all_feat_keys, &self.model);
        phase::add(Phase::Resolve, t);

        let n_cls = self.model.n_classes() as usize;
        let mut read_scratch = self.model.new_scratch();
        let mut scores = vec![0f32; n_cls];

        // --- 状態変数 ---
        // 々フォールバック用の「直前漢字の読み」記憶。
        // KANJI 出力時に更新、それ以外で clear する。
        let mut last_fallback = String::new();

        // 親追跡: 小書き仮名 + CONTINUE 救済で親ラベルに後付け挿入するために必要。
        // 「親」とは「現在の文字が CONTINUE のときに、その読みを統合される側」のこと。
        let mut parent_src_idx: Option<usize> = None;
        let mut parent_is_bypass = false;
        let mut parent_is_kanji = false;
        let mut parent_has_small_kana = false;
        // 親ラベル出力直後の kana_text / kana_to_src_index 末尾位置。
        // 小書き仮名はこの位置に挿入する。
        let mut parent_kana_byte_end: usize = 0;

        // 日付助数詞パスがユニット（「N日」）を丸ごと消費したとき、その末尾までの
        // インデックスをここまで飛ばす（この位置未満は処理済みとして読み飛ばす）。
        let mut skip_until: usize = 0;

        // 各位置の「確定した読み」のクラス id（`read_p*` 特徴量の元）。意味は
        // 「学習データでその位置に付くラベル」: ユニット先頭は出力した読み、
        // 先頭以外は CONTINUE、記号など出力しない位置は SKIP。学習に行が無い位置
        // （空白・skip 文字種）と、モデルのクラスに無い読みは None（特徴量を出さない）。
        // skip_until で飛ばす範囲は分岐内で先に埋める。
        let mut decided: Vec<Option<u32>> = vec![None; n];
        let cls_continue = self.read_class_id(LABEL_CONTINUE);
        let cls_skip = self.read_class_id(LABEL_SKIP);
        let mut feat_buf: Vec<u32> = Vec::with_capacity(64);

        // --- 各文字を処理 ---
        let loop_guard = phase::Guard::new(Phase::Loop);
        for i in 0..n {
            // 日付助数詞パスが消費済みのインデックスは読み飛ばす。
            if i < skip_until {
                continue;
            }

            // ============================================================
            // カスタム辞書（フレーズ辞書）: マッチしたら読みを完全に上書きする
            //
            // 他のどの分岐よりも手前で判定する（辞書は完全に推論へ優先する）。
            // エントリ内部の境界は辞書が確定済みなので boundary_split は
            // 呼ばない。末尾（次の文字との境界）だけは他の複合ユニット
            // （助数詞ラン等）と同様、通常どおり境界モデルに委ねる ─
            // 辞書は読みだけを上書きし、境界モデルの入力特徴量（実文字ベースの
            // all_feat_keys）には一切触れないため、これで十分。
            // ============================================================
            if let Some(m) = crate::custom_dict::match_at(&source_seq, &self.custom_dict, i) {
                let last = i + m.units.len() - 1;
                for (k, reading) in m.readings.iter().enumerate() {
                    let idx = i + k;
                    decided[idx] = self.read_class_id(reading);
                    self.emit_label(
                        &source_seq[idx],
                        reading,
                        1.0,
                        DecisionSource::DictCustom,
                        &mut result,
                    );
                    if k + 1 < m.readings.len() && m.forced_split_after[k] {
                        result.push_split(
                            source_seq[idx].orig_idx as usize,
                            Split {
                                prob: 1.0,
                                source: DecisionSource::DictCustom,
                            },
                        );
                    }
                }
                // 末尾の切れ目はモデルが決める（確率もモデルのもの）。
                if let Some(split) =
                    self.boundary_split(&all_feat_refs[last], &source_seq, last, readings)
                {
                    result.push_split(source_seq[last].orig_idx as usize, split);
                }

                parent_src_idx = Some(last);
                parent_is_bypass = false;
                parent_is_kanji = false;
                parent_has_small_kana = false;
                parent_kana_byte_end = result.kana_text.len();
                last_fallback.clear();

                skip_until = last + 1;
                continue;
            }

            let entry = &source_seq[i];

            // ============================================================
            // skip（仮名に現れない、インデックスのみ保持）
            // ============================================================
            if entry.ctype.is_skip() {
                continue;
            }

            // ============================================================
            // bypass (素通し): 読みは常に素通しだが、境界（マスあけ）は
            // skips_boundary_check() が false の文字種（Symbol/SymbolOpen/
            // SymbolClose、括弧類を含む）だけ境界モデルに問い合わせる
            // （ALPHA・カタカナと同型の「読み素通し＋境界モデル」扱い）。
            // 文末記号でも、英字の語に付いた半角の . ! ? の後に日本語が続くとき
            // （Inc.は・Yahoo!で）は、英字の後と同じく問い合わせる。
            // ============================================================
            if entry.ctype.is_bypass() {
                // 学習では記号類は LABEL_SKIP、空白は行そのものが無い。
                if entry.ctype != CharType::Space {
                    decided[i] = cls_skip;
                }
                self.emit_char_passthrough(entry, 1.0, DecisionSource::Bypass, &mut result);
                parent_src_idx = Some(i);
                parent_is_bypass = true;
                parent_is_kanji = false;
                parent_has_small_kana = false;
                parent_kana_byte_end = result.kana_text.len();
                last_fallback.clear();
                if (!entry.ctype.skips_boundary_check()
                    || ends_latin_word_before_japanese(&source_seq, i))
                    && let Some(split) =
                        self.boundary_split(&all_feat_refs[i], &source_seq, i, readings)
                {
                    result.push_split(entry.orig_idx as usize, split);
                }
                continue;
            }

            // ============================================================
            // ALPHA（英字）: 読みは素通し・境界だけモデルに委ねる
            //
            // 英字自身の読みは原文のまま（bypass）だが、直後のマスあけは境界モデルに
            // 委ねる。英字↔和文のマスあけを点字段階の固定クラス遷移ではなくデータで
            // 学習させるため。カタカナ分岐と同型（読み素通し＋境界モデル）。
            // ============================================================
            if entry.ctype == CharType::Alpha {
                decided[i] = cls_skip;
                self.emit_char_passthrough(entry, 1.0, DecisionSource::Bypass, &mut result);
                parent_src_idx = Some(i);
                parent_is_bypass = true;
                parent_is_kanji = false;
                parent_has_small_kana = false;
                parent_kana_byte_end = result.kana_text.len();
                last_fallback.clear();
                if let Some(split) =
                    self.boundary_split(&all_feat_refs[i], &source_seq, i, readings)
                {
                    result.push_split(entry.orig_idx as usize, split);
                }
                continue;
            }

            // ============================================================
            // カタカナ: 原文のまま出力（モデル不要）
            // ヵ (U+30F5) / ヶ (U+30F6) は助数詞用の小書きカタカナで拗音ではないため
            // パススルーせずモデルに委ねる。
            // ============================================================
            if entry.ctype == CharType::Katakana && !is_counter_small_kana(entry.cp) {
                let direct = katakana_passthrough(entry);
                decided[i] = self.read_class_id(&direct);
                self.emit_label(entry, &direct, 1.0, DecisionSource::Lr, &mut result);
                parent_src_idx = Some(i);
                parent_is_bypass = false;
                parent_is_kanji = false;
                parent_has_small_kana = entry.compound_len >= 2 && is_small_kana(entry.cp2);
                parent_kana_byte_end = result.kana_text.len();
                last_fallback.clear();
                if let Some(split) =
                    self.boundary_split(&all_feat_refs[i], &source_seq, i, readings)
                {
                    result.push_split(entry.orig_idx as usize, split);
                }
                continue;
            }

            // ============================================================
            // 助数詞パス: 「多桁の算用数字ラン＋助数詞」を一桁の読みから守る
            //
            // 一桁の読み（2日→ふつか・1人→ひとり）はモデル＝データが正本。ルールは
            // 触らない。文字単位モデルは多桁で下一桁へ特殊読みを漏らす（21人→2ヒトリ・
            // 22日→2ミッカ）ので、二桁以上のランだけ値から読みを確定して守る。
            //
            // 例外表（counter.rs）: 10/20日は綴る（トオカ/ハツカ）・14/24日は数字＋カ・
            // 他は数字＋接尾（21日→21ニチ）。日は「2024日本」の日→ニを弾くゲート付き。
            // ラン先頭でのみ判定し、一桁ランは素通し（モデルに委ねる）。
            // ============================================================
            if entry.ctype == CharType::Numeric
                && (i == 0 || source_seq[i - 1].ctype != CharType::Numeric)
                && let Some((value, run_end)) = arabic_run(&source_seq, i)
                && run_end - i >= 2 // 多桁のみ（一桁はモデルに委ねる）
                && run_end < n
            {
                let counter_cp = source_seq[run_end].cp;
                // ゲートが要る助数詞（日）だけ、助数詞文字のモデル読みを見る。
                let model_reading = if counter_needs_gate(counter_cp) {
                    let pick = self.pick_reading(
                        &source_seq[run_end],
                        readings.get(&source_seq[run_end]),
                        self.read_feat_ids(
                            &all_feat_ids[run_end],
                            &decided,
                            run_end,
                            &mut feat_buf,
                        ),
                        &mut read_scratch,
                        &mut scores,
                        self.resolved_read_label(&decided, run_end - 1),
                    );
                    self.model.read_class(pick.cls as u32).unwrap_or("")
                } else {
                    ""
                };

                if let Some(action) = resolve_multi(counter_cp, value, model_reading) {
                    let split = self.boundary_split(
                        &all_feat_refs[run_end],
                        &source_seq,
                        run_end,
                        readings,
                    );
                    match action {
                        CounterAction::Spell(kana) => {
                            // 綴り読みは分解できない（トオカ・ハツカ）。ラン先頭に束ねる。
                            decided[i] = self.read_class_id(kana);
                            decided[i + 1..=run_end].fill(cls_continue);
                            self.emit_label(
                                entry,
                                kana,
                                1.0,
                                DecisionSource::FallbackCounter,
                                &mut result,
                            );
                        }
                        CounterAction::DigitsPlus(suffix) => {
                            // 数字はそのまま（原文の桁）＋接尾。下一桁への特殊読み漏れを断つ。
                            for (j, digit) in source_seq[i..run_end].iter().enumerate() {
                                decided[i + j] = self.read_class_id_cp(digit.cp);
                                self.emit_char_passthrough(
                                    digit,
                                    1.0,
                                    DecisionSource::FallbackCounter,
                                    &mut result,
                                );
                            }
                            decided[run_end] = self.read_class_id(suffix);
                            self.emit_label(
                                &source_seq[run_end],
                                suffix,
                                1.0,
                                DecisionSource::FallbackCounter,
                                &mut result,
                            );
                        }
                    }

                    // 親追跡・状態更新（ユニット末尾＝助数詞を親にする）
                    parent_src_idx = Some(run_end);
                    parent_is_bypass = false;
                    parent_is_kanji = false;
                    parent_has_small_kana = false;
                    parent_kana_byte_end = result.kana_text.len();
                    last_fallback.clear();

                    if let Some(split) = split {
                        result.push_split(source_seq[run_end].orig_idx as usize, split);
                    }

                    skip_until = run_end + 1;
                    continue;
                }
            }

            // ============================================================
            // 音韻助数詞パス: 「算用数字ラン＋匹/階/本/版/歩/分/世」の読みを数の最後の語から確定する
            //
            // 日/人と違い一桁からも発火する（学習データを桁数分書かずに済ませるのが
            // 狙い）。ゲートは無い（「2024日本」のような衝突語がこれらの助数詞には
            // 実質無いため）。数字自体の読みには触れない（点字は数符で綴るため）。
            // 分だけは一桁が歩合（ブ）と衝突するため min_digits により一桁で
            // 発火しない（resolve_phono 側でガード、モデル＝学習データに委ねる）。
            // ============================================================
            if entry.ctype == CharType::Numeric
                && (i == 0 || source_seq[i - 1].ctype != CharType::Numeric)
                && let Some((value, run_end)) = arabic_run(&source_seq, i)
                && run_end < n
                && let Some(reading) = resolve_phono(
                    source_seq[run_end].cp,
                    value,
                    run_end - i,
                    source_seq.get(run_end + 1).map(|e| e.cp),
                )
            {
                let split =
                    self.boundary_split(&all_feat_refs[run_end], &source_seq, run_end, readings);

                for (j, digit) in source_seq[i..run_end].iter().enumerate() {
                    decided[i + j] = self.read_class_id_cp(digit.cp);
                    self.emit_char_passthrough(
                        digit,
                        1.0,
                        DecisionSource::FallbackCounter,
                        &mut result,
                    );
                }
                decided[run_end] = self.read_class_id(reading);
                self.emit_label(
                    &source_seq[run_end],
                    reading,
                    1.0,
                    DecisionSource::FallbackCounter,
                    &mut result,
                );

                parent_src_idx = Some(run_end);
                parent_is_bypass = false;
                parent_is_kanji = false;
                parent_has_small_kana = false;
                parent_kana_byte_end = result.kana_text.len();
                last_fallback.clear();

                if let Some(split) = split {
                    result.push_split(source_seq[run_end].orig_idx as usize, split);
                }

                skip_until = run_end + 1;
                continue;
            }

            // ============================================================
            // 算用数字の直後の万・億・兆（kanji_number.rs）
            //
            // 読みは文字だけで決まる（3万→マン・1兆→チョー）。モデルに任せると、データの
            // 兆 がほとんど「兆し」「兆候」なので 1兆→1キザ になる。後ろのマスあけ
            // （3万 5000）は境界モデルに委ねる。
            // ============================================================
            if i > 0
                && source_seq[i - 1].ctype == CharType::Numeric
                && let Some(kana) = big_unit_kana(entry.cp)
            {
                let split = self.boundary_split(&all_feat_refs[i], &source_seq, i, readings);
                decided[i] = self.read_class_id(kana);
                self.emit_label(
                    entry,
                    kana,
                    1.0,
                    DecisionSource::FallbackNumeric,
                    &mut result,
                );
                parent_src_idx = Some(i);
                parent_is_bypass = false;
                parent_is_kanji = false;
                parent_has_small_kana = false;
                parent_kana_byte_end = result.kana_text.len();
                last_fallback.clear();
                if let Some(split) = split {
                    result.push_split(entry.orig_idx as usize, split);
                }
                continue;
            }

            // ============================================================
            // スコア計算 + argmax（単一文字辞書制約付き）
            // ============================================================
            let prev_read_label = i
                .checked_sub(1)
                .and_then(|j| self.resolved_read_label(&decided, j));
            let pick = self.pick_reading(
                entry,
                readings.get(entry),
                self.read_feat_ids(&all_feat_ids[i], &decided, i, &mut feat_buf),
                &mut read_scratch,
                &mut scores,
                prev_read_label,
            );

            let conf = pick.conf;
            let label = self.model.read_class(pick.cls as u32).unwrap_or("");
            // 以降の分岐が読みを差し替えない限り、この位置の確定読みはモデルのラベル。
            decided[i] = Some(pick.cls as u32);

            // ============================================================
            // 漢数字ランの規則（kanji_number.rs）
            //
            // ラン先頭のモデル読みが数の読み（数字・セン・ヒャク等）なら、ラン全体を
            // 位取りの規則で書く（千八百五十二→1852・二千→2セン・三百→300）。
            // 数か言葉か（八百屋・二十日）はモデル、数の書き方は規則が決める。
            // 数の内部のマスあけも規則（万・億・兆の後ろだけ：三万五千→3マン 5セン）。
            // 末尾の切れ目だけ境界モデルに委ねる。
            // ============================================================
            if entry.ctype == CharType::JapaneseNumeric
                && (i == 0 || source_seq[i - 1].ctype != CharType::JapaneseNumeric)
                && reads_as_number(entry.cp, label)
                && let Some(number) = kanji_number_labels(&source_seq, i)
            {
                let run_end = number.end;
                let last = run_end - 1;
                let split = self.boundary_split(&all_feat_refs[last], &source_seq, last, readings);
                for (k, (&run_label, &split_after)) in
                    number.labels.iter().zip(&number.split_after).enumerate()
                {
                    let idx = i + k;
                    if run_label == LABEL_SKIP {
                        decided[idx] = cls_skip;
                        continue;
                    }
                    decided[idx] = self.read_class_id(run_label);
                    self.emit_label(
                        &source_seq[idx],
                        run_label,
                        1.0,
                        DecisionSource::FallbackNumeric,
                        &mut result,
                    );
                    if split_after {
                        result.push_split(
                            source_seq[idx].orig_idx as usize,
                            Split {
                                prob: 1.0,
                                source: DecisionSource::FallbackNumeric,
                            },
                        );
                    }
                }

                parent_src_idx = Some(last);
                parent_is_bypass = false;
                parent_is_kanji = false;
                parent_has_small_kana = false;
                parent_kana_byte_end = result.kana_text.len();
                last_fallback.clear();

                if let Some(split) = split {
                    result.push_split(source_seq[last].orig_idx as usize, split);
                }

                skip_until = run_end;
                continue;
            }

            // ============================================================
            // JAPANESE_NUMERIC ルールベース変換（低自信度の救済）
            //
            // 上の漢数字ランの規則が当たらなかった漢数字（位を含まない並び・位取りとして
            // 読めない並び・モデルが言葉として読んだ並び）だけがここに来る。
            //
            // 助数詞コヒーレンス: 低自信度でも、直後が訓読み助数詞（日→カ・つ→ツ・
            // 人→リ 等）ならば数字化せずモデルの読み（ミッ 等）を信用する。
            // 助数詞の読み自体が曖昧性を解決する（人→リ＝ふたり は信用、
            // 人→ニン＝さんにん は数字化）。漢数字専用（アラビアは別ロジック）。
            //
            // ユニットコヒーレンス: 自分の読みが数字ラベルでなく（オトトイ・ハツカ等）、
            // かつ直後の文字の予測が CONTINUE なら、モデルは「ここから複数文字ユニット
            // （熟字訓）が始まる」と言っているので同様に信用する。直後の予測は仮確定した
            // 自分の読みを read_p1 として見るため、一昨日の「昨」が --- に倒れる根拠と
            // 「一」を数字化しない根拠が同じ特徴量で噛み合う。自分の読みが数字（三→3）の
            // ときは従来どおり数字化するので、数の合成経路には触れない。
            // ============================================================
            let next_keeps_model_reading = if entry.ctype == CharType::JapaneseNumeric
                && conf < self.config.numeric_confidence_threshold
                && i + 1 < n
            {
                let next = self.pick_reading(
                    &source_seq[i + 1],
                    readings.get(&source_seq[i + 1]),
                    self.read_feat_ids(&all_feat_ids[i + 1], &decided, i + 1, &mut feat_buf),
                    &mut read_scratch,
                    &mut scores,
                    self.resolved_read_label(&decided, i),
                );
                let next_label = self.model.read_class(next.cls as u32).unwrap_or("");
                let next_char = char::from_u32(source_seq[i + 1].cp)
                    .map(|c| c.to_string())
                    .unwrap_or_default();
                is_kun_counter_signal(&next_char, next_label)
                    || (!is_digit_label(label) && next_label == LABEL_CONTINUE)
            } else {
                false
            };

            if entry.ctype == CharType::JapaneseNumeric
                && conf < self.config.numeric_confidence_threshold
                && !next_keeps_model_reading
            {
                match convert_japanese_numeric(i, &source_seq) {
                    NumericFallback::Skip => {
                        // 出力せずにスキップ (「三百二十」の「十」など)
                        decided[i] = cls_skip;
                        continue;
                    }
                    NumericFallback::Output(fallback) => {
                        let split =
                            self.boundary_split(&all_feat_refs[i], &source_seq, i, readings);
                        decided[i] = self.read_class_id(fallback);
                        self.emit_label(
                            entry,
                            fallback,
                            conf,
                            DecisionSource::FallbackNumeric,
                            &mut result,
                        );
                        parent_src_idx = Some(i);
                        parent_is_bypass = false;
                        parent_is_kanji = false;
                        parent_has_small_kana = false;
                        parent_kana_byte_end = result.kana_text.len();
                        last_fallback.clear();
                        if let Some(split) = split {
                            result.push_split(entry.orig_idx as usize, split);
                        }
                        continue;
                    }
                }
            }

            // ============================================================
            // NUMERIC (アラビア数字) の採否（モデルを信用する）
            //
            //   - モデルが数字を返した: 原文と一致→採用 / 不一致→原文に戻す（数の崩壊防止）
            //   - モデルがかなを返した: 直後が既知の訓読み助数詞シグナル（日→カ・タチ、
            //                          つ→ツ、人→リ）→採用（みっか・はつか等） /
            //                          それ以外→原文に戻す
            //
            // 助数詞シグナルが立つのは直後が具体的な訓読みの助数詞のときだけなので、
            // 数字が隣接する場合（多桁数の内部、例「120日」の 0）や、直後に何もない
            // 孤立した数字（例「3:5」の 5）は自然に revert される。
            // CONTINUE/SKIP は後段の救済に委ねる。
            // ============================================================
            if entry.ctype == CharType::Numeric && label != LABEL_CONTINUE && label != LABEL_SKIP {
                let src_ch = char::from_u32(entry.cp)
                    .map(|c| c.to_string())
                    .unwrap_or_default();
                let revert = if is_digit_label(label) {
                    label != src_ch
                } else {
                    let next_is_kun_counter = if i + 1 < n {
                        let next = self.pick_reading(
                            &source_seq[i + 1],
                            readings.get(&source_seq[i + 1]),
                            self.read_feat_ids(
                                &all_feat_ids[i + 1],
                                &decided,
                                i + 1,
                                &mut feat_buf,
                            ),
                            &mut read_scratch,
                            &mut scores,
                            self.resolved_read_label(&decided, i),
                        );
                        let next_label = self.model.read_class(next.cls as u32).unwrap_or("");
                        let next_char = char::from_u32(source_seq[i + 1].cp)
                            .map(|c| c.to_string())
                            .unwrap_or_default();
                        is_kun_counter_signal(&next_char, next_label)
                    } else {
                        false
                    };
                    !next_is_kun_counter
                };
                if revert {
                    let split = self.boundary_split(&all_feat_refs[i], &source_seq, i, readings);
                    decided[i] = self.read_class_id_cp(entry.cp);
                    self.emit_char_passthrough(
                        entry,
                        conf,
                        DecisionSource::FallbackNumeric,
                        &mut result,
                    );
                    parent_src_idx = Some(i);
                    parent_is_bypass = false;
                    parent_is_kanji = false;
                    parent_has_small_kana = false;
                    parent_kana_byte_end = result.kana_text.len();
                    last_fallback.clear();
                    if let Some(split) = split {
                        result.push_split(entry.orig_idx as usize, split);
                    }
                    continue;
                }
                // revert しない場合は下の通常ラベル出力へ流す（label をそのまま emit）。
            }

            // ============================================================
            // LABEL_CONTINUE 救済
            // ============================================================
            if label == LABEL_CONTINUE {
                // 1. 孤立 CONTINUE 救済: 親がない・bypass・KANJI以外が親の場合は
                //    現在の文字を「親」にして、文字をそのまま出力する。
                if parent_src_idx.is_none() || parent_is_bypass || !parent_is_kanji {
                    decided[i] = self.read_class_id_cp(entry.cp);
                    self.emit_char_passthrough(
                        entry,
                        conf,
                        DecisionSource::FallbackOrphan,
                        &mut result,
                    );
                    parent_src_idx = Some(i);
                    parent_is_bypass = false;
                    parent_is_kanji = entry.ctype == CharType::Kanji;
                    parent_has_small_kana = false;
                    parent_kana_byte_end = result.kana_text.len();
                    if let Some(split) =
                        self.boundary_split(&all_feat_refs[i], &source_seq, i, readings)
                    {
                        result.push_split(entry.orig_idx as usize, split);
                    }
                    continue;
                }

                // 2. NUMERIC + CONTINUE 救済: 数字 (1, 2, ...) を素通し
                if entry.ctype == CharType::Numeric {
                    decided[i] = self.read_class_id_cp(entry.cp);
                    self.emit_char_passthrough(entry, conf, pick.source(), &mut result);
                    continue;
                }

                // 3. 小書き仮名 + CONTINUE 救済: 親ラベル末尾に追記
                if is_small_kana(entry.cp) && !parent_has_small_kana {
                    self.insert_small_kana_into_parent(
                        entry.cp,
                        conf,
                        pick.source(),
                        &source_seq,
                        parent_src_idx.unwrap(),
                        &mut parent_kana_byte_end,
                        &mut result,
                    );
                    parent_has_small_kana = true;
                    continue;
                }

                // 4. 通常の CONTINUE（複合ユニットの非先頭文字、例:「今日」の「日」）:
                //    読みは親（ユニット先頭文字）にまとめて出力済みだが、このユニット
                //    直後のマスあけは自分の位置で学習されている（trainer.py の +S は
                //    複合ユニット最終文字の行に付く）。ここで境界モデルを問い合わせず
                //    単純スキップすると、学習された境界ラベルが推論から一切参照されず
                //    「今日」「昨日」直後のマスあけが構造的に欠落する（要修正前の挙動）。
                if let Some(split) =
                    self.boundary_split(&all_feat_refs[i], &source_seq, i, readings)
                {
                    result.push_split(entry.orig_idx as usize, split);
                }
                continue;
            }

            // ============================================================
            // LABEL_SKIP 救済
            // ============================================================
            if label == LABEL_SKIP {
                // NUMERIC + SKIP 救済: 数字を素通し
                if entry.ctype == CharType::Numeric {
                    decided[i] = self.read_class_id_cp(entry.cp);
                    self.emit_char_passthrough(entry, conf, pick.source(), &mut result);
                    continue;
                }
                // それ以外の SKIP は単純スキップ (親情報は更新しない)
                continue;
            }

            // ============================================================
            // 通常ラベル出力 (々フォールバックも含む)
            // ============================================================

            // 境界判定
            let split = self.boundary_split(&all_feat_refs[i], &source_seq, i, readings);

            // 々フォールバック: 低自信度の「々」は直前漢字の読みを繰り返す
            //
            // 借用の都合上、`effective_label` は `&str` ではなく所有値の `String` で持つ。
            // - 々発動時: `last_fallback` から複製
            // - 通常時:   `label` から複製
            // これにより、後段の `last_fallback` 更新時に借用が競合しない。
            // 文字列は通常短い (数バイト) のでコピーのオーバーヘッドは小さい。
            // 決定根拠タグ（trace 用）。LR の既定は自信度で LR / LR_LOW を分ける。
            // 各フォールバック分岐が発火したら上書きする。
            let mut dec = if pick.by_reader {
                DecisionSource::Bert
            } else if conf < LR_LOW_THRESHOLD {
                DecisionSource::LrLow
            } else {
                DecisionSource::Lr
            };
            let effective_label: String = if entry.cp == CHAR_NOMA
                && !last_fallback.is_empty()
                && !is_valid_repeat(label, &last_fallback)
            {
                dec = DecisionSource::FallbackRepeat;
                last_fallback.clone()
            } else if entry.ctype == CharType::Hiragana {
                let direct = hiragana_direct(entry);
                let at_word_start = starts_word(&result.kana_text, &source_seq, i);
                if is_valid_kana_prediction(entry, label, &direct, at_word_start) {
                    label.to_string()
                } else {
                    dec = DecisionSource::FallbackKana;
                    direct
                }
            } else if let Some(reading) = name_readings[i]
                .as_deref()
                .filter(|r| conf < NAME_READING_CONF_THRESHOLD && *r != label)
            {
                // 人名辞書読みフォールバック:
                // 人名スパン内 かつ モデルが低自信度のときだけ、辞書の固定読みで
                // 置換する（Python 版 DICT_NAME と対応）。自信のある予測は尊重する
                // ので、人名と同表層の別語（森林・関係など）を壊さない。
                dec = DecisionSource::DictName;
                reading.to_string()
            } else {
                label.to_string()
            };

            if effective_label != label {
                decided[i] = self.read_class_id(&effective_label);
            }
            self.emit_label(entry, &effective_label, conf, dec, &mut result);

            // 親情報更新
            parent_src_idx = Some(i);
            parent_is_bypass = false;
            // 漢数字がかな読みでユニット先頭になる熟字訓（一昨日・二十日）の後続
            // CONTINUE を孤立救済で潰さないよう、漢数字も「漢字の親」として扱う。
            parent_is_kanji = matches!(entry.ctype, CharType::Kanji | CharType::JapaneseNumeric);
            // 親ラベルに小書き仮名が含まれているか確認（C++ 版と同じ判定）
            parent_has_small_kana = effective_label.chars().any(|c| is_small_kana(c as u32));
            parent_kana_byte_end = result.kana_text.len();

            // last_fallback の更新: KANJI のラベルだけ記憶する
            // (LR が高自信度でも、々のために伝播させる)
            if entry.ctype == CharType::Kanji {
                // 所有権を移譲することで余計な clone を避ける
                last_fallback = effective_label;
            } else {
                last_fallback.clear();
            }

            if let Some(split) = split {
                result.push_split(entry.orig_idx as usize, split);
            }
        }

        // --- 末尾の境界スペースを落とす（src_to_kana_index を組む前に） ---
        drop(loop_guard);
        let _finalize = phase::Guard::new(Phase::Finalize);
        trim_trailing_boundary_spaces(&mut result, text);

        // --- src_to_kana_index 構築 (kana_to_src_index から逆引き) ---
        let src_size = text.len();
        for (j, &src_pos) in result.kana_to_src_index.iter().enumerate() {
            if src_pos < src_size {
                result.src_to_kana_index[src_pos].push(j);
            }
        }
        Ok(result)
    }

    // ============================================================
    // private helpers
    // ============================================================

    /// `decided[i]` があれば、その読みラベルを返す（LABEL_CONTINUE/LABEL_SKIP は除く）。
    fn resolved_read_label<'b>(&'b self, decided: &[Option<u32>], i: usize) -> Option<&'b str> {
        let label = self.model.read_class(decided[i]?)?;
        (label != LABEL_CONTINUE && label != LABEL_SKIP).then_some(label)
    }

    /// 位置の読みを選ぶ。別推論器の候補 `reader` があればそこから選び（LR は計算しない）、
    /// 無いか、候補の中に許される読みが無ければ LR（[`read_argmax`]）で選ぶ。
    ///
    /// [`read_argmax`]: Predictor::read_argmax
    #[allow(clippy::too_many_arguments)]
    fn pick_reading(
        &self,
        entry: &SourceEntry,
        reader: Option<&[(u32, f32)]>,
        feat_ids: &[u32],
        scratch: &mut M::Scratch,
        scores: &mut [f32],
        prev_read_label: Option<&str>,
    ) -> ReadPick {
        if let Some((cls, conf)) =
            reader.and_then(|c| self.reader_argmax(entry, c, prev_read_label))
        {
            return ReadPick {
                cls,
                conf,
                by_reader: true,
            };
        }
        let (cls, score) = self.read_argmax(entry, feat_ids, scratch, scores, prev_read_label);
        ReadPick {
            cls,
            conf: sigmoid(score),
            by_reader: false,
        }
    }

    /// 別推論器の候補（確率の降順）から、[`read_argmax`] と同じ制約で読みを選ぶ。
    ///
    /// - 「々」: 直前の確定読みとその連濁形（または単独出現の固定読み）だけ。
    ///   どちらも候補に無ければ `None`（LR の規則に任せる）。
    /// - 漢字: 単一文字辞書の読みに絞る。辞書の読みが候補に無ければ、候補の 1 位。
    ///
    /// [`read_argmax`]: Predictor::read_argmax
    fn reader_argmax(
        &self,
        entry: &SourceEntry,
        candidates: &[(u32, f32)],
        prev_read_label: Option<&str>,
    ) -> Option<(usize, f32)> {
        let _g = phase::Guard::new(Phase::Read);
        if entry.ctype == CharType::Kanji && entry.cp == CHAR_NOMA {
            let (allowed, n) = self.noma_candidates(prev_read_label);
            return candidates
                .iter()
                .find(|(c, _)| allowed[..n].contains(&(*c as usize)))
                .map(|&(c, p)| (c as usize, p));
        }
        if entry.ctype == CharType::Kanji
            && let Some(allowed) = char::from_u32(entry.cp)
                .and_then(|ch| lookup_single_char_dict(&self.single_char_dict, ch))
            && let Some(&(c, p)) = candidates
                .iter()
                .find(|(c, _)| allowed.binary_search(&(*c as usize)).is_ok())
        {
            return Some((c as usize, p));
        }
        candidates.first().map(|&(c, p)| (c as usize, p))
    }

    /// 「々」に許す読みのクラス id（最大 2 つ）と、その個数。
    ///
    /// 直前の確定読みがあればそれと連濁形、無ければ単独出現（文頭・記号直後など、
    /// 記号自体への言及）の固定読み。
    fn noma_candidates(&self, prev_read_label: Option<&str>) -> ([usize; 2], usize) {
        let mut candidates = [0usize; 2];
        let mut n = 0;
        if let Some(base) = prev_read_label {
            if let Some(id) = self.read_class_id(base) {
                candidates[n] = id as usize;
                n += 1;
            }
            if let Some(id) = rendaku_form(base)
                .as_deref()
                .and_then(|v| self.read_class_id(v))
            {
                candidates[n] = id as usize;
                n += 1;
            }
        } else if let Some(id) = self.read_class_id(NOMA_STANDALONE_READING) {
            candidates[0] = id as usize;
            n = 1;
        }
        (candidates, n)
    }

    /// 1文字分の読みスコアを計算し、（単一文字辞書制約付き）argmax のクラスとスコアを返す。
    /// `scratch` / `scores` は使い回しのバッファ。`scores` は制約なしで選ぶときだけ書くので、
    /// 呼び出し後の中身を当てにしないこと。
    /// `prev_read_label` は直前の文字の確定読み（「々」の連濁判定に使う）。
    fn read_argmax(
        &self,
        entry: &SourceEntry,
        feat_ids: &[u32],
        scratch: &mut M::Scratch,
        scores: &mut [f32],
        prev_read_label: Option<&str>,
    ) -> (usize, f32) {
        let _g = phase::Guard::new(Phase::Read);
        let t = phase::start();
        self.model.accumulate_read(feat_ids, scratch);
        phase::add(Phase::ReadSum, t);
        // 候補が決まっている文字では、候補のクラスだけスコアを求める。全クラス
        // （約 1,600）を f32 に直すのは、制約なしで選ぶときだけでよい。
        let score_of = |cls: usize| self.model.read_score(scratch, cls);

        // 「々」（漢字の繰返し記号）: 単一文字辞書のフラットな読み一覧ではなく、
        // 直前の文字の確定読みそのもの、またはその連濁形の2つだけに候補を絞る。
        // 「々」の読みは本来「々」固有の性質ではなく直前の漢字の読みを機械的に
        // 引き継ぐだけなので、学習データに出た読み文字列を集めた辞書（データが
        // 増えるほど候補が膨らみ続け、未見の熟語は原理的に候補外になる）より、
        // その場で確定読みから候補を作る方が構造的に正しい。braille_basic_raw.tsv への
        // データ追加だけで対応できる従来の入力フローは変えない。
        if entry.ctype == CharType::Kanji && entry.cp == CHAR_NOMA {
            let (candidates, n) = self.noma_candidates(prev_read_label);
            if n > 0
                && let Some(result) = constrained_argmax_cls(score_of, &candidates[..n])
            {
                return result;
            }
        }

        // 単一文字辞書制約付き argmax（漢字・算用数字1文字が対象）。
        // 算用数字は「1」→{"1","ヒト","ツイ"} のように辞書の候補外の読み
        // （他の数字の読みの誤爆）を弾き、数の崩壊を防ぐ。
        if matches!(entry.ctype, CharType::Kanji | CharType::Numeric)
            && !self.single_char_dict.is_empty()
        {
            if let Some(ch) = char::from_u32(entry.cp) {
                if let Some(candidates) = lookup_single_char_dict(&self.single_char_dict, ch) {
                    // 辞書の読みが1つもモデルのクラスに存在しない場合は None。
                    // その場合は制約なし argmax にフォールバックする。
                    if let Some(result) = constrained_argmax_cls(score_of, candidates) {
                        return result;
                    }
                }
            }
        }

        let t = phase::start();
        self.model.fill_read_scores(scratch, scores);
        phase::add(Phase::ReadFill, t);
        let _g = phase::Guard::new(Phase::ReadPick);
        unconstrained_argmax(scores)
    }

    /// 位置 `i` の直後に境界スペース（マスあけ）を入れるか判定する。
    ///
    /// マスをあける確率が閾値を超え、**かつ**英数字ラン内部でないときだけ `Some`。
    /// 確率は、別推論器（BERT など、[`SlotReader`]）がこの切れ目に確率を付けていれば
    /// それを使い、無ければ境界モデルで計算する。返す [`Split`] は、その確率と
    /// 出どころ（空白の自信度・決定根拠として出す）。
    ///
    /// 英数字ラン内部（現在も次も英字/算用数字）を割るのは、点訳のどんな文脈でも
    /// 正しくない不変条件なので、モデル判定より優先して抑制する（`AB345` を
    /// `AB 345` にしない・`50Hz` の内部も割らない）。ランの外側（塊↔かな/漢字/記号、
    /// 助詞の前）はこれまでどおりモデルに委ねる。線形モデルは疎な文字特徴に外挿で
    /// 振り回されてラン内部を誤分割しがちなため、ここは構造で保証する。
    fn boundary_split(
        &self,
        feat_refs: &[VocabRef],
        source_seq: &[SourceEntry],
        i: usize,
        readings: ReadingView<'_>,
    ) -> Option<Split> {
        let _g = phase::Guard::new(Phase::Boundary);
        let split = match source_seq
            .get(i + 1)
            .and_then(|next| readings.split_before(next))
        {
            Some(prob) => Split {
                prob,
                source: DecisionSource::Bert,
            },
            None => Split {
                prob: sigmoid(self.model.compute_boundary_score_resolved(feat_refs)),
                source: DecisionSource::Lr,
            },
        };
        if split.prob < 0.5 || is_alnum_run_internal(source_seq, i) {
            return None;
        }
        Some(split)
    }

    /// 原文の `entry.cp` をそのまま結果に書き出す (bypass / 救済共通)。
    fn emit_char_passthrough(
        &self,
        entry: &SourceEntry,
        conf: f32,
        dec: DecisionSource,
        result: &mut PredictionResult,
    ) {
        let ch = char::from_u32(entry.cp).unwrap_or('\u{FFFD}');
        let mut buf = [0u8; 4];
        let ch_utf8 = ch.encode_utf8(&mut buf);
        result.kana_text.push_str(ch_utf8);
        for _ in 0..ch_utf8.len() {
            result.kana_to_src_index.push(entry.orig_idx as usize);
            result.confidences.push(conf);
            result.decision_sources.push(dec);
        }
    }

    /// ラベル文字列を結果に書き出す (通常ラベル / フォールバック共通)。
    fn emit_label(
        &self,
        entry: &SourceEntry,
        label: &str,
        conf: f32,
        dec: DecisionSource,
        result: &mut PredictionResult,
    ) {
        result.kana_text.push_str(label);
        for _ in 0..label.len() {
            result.kana_to_src_index.push(entry.orig_idx as usize);
            result.confidences.push(conf);
            result.decision_sources.push(dec);
        }
    }

    /// 親ラベル末尾に小書き仮名を挿入する (LABEL_CONTINUE 救済の 3 番目)。
    ///
    /// `parent_kana_byte_end` を呼び出し側で更新する必要がある (`&mut` 経由)。
    #[allow(clippy::too_many_arguments)]
    fn insert_small_kana_into_parent(
        &self,
        small_cp: u32,
        conf: f32,
        dec: DecisionSource,
        source_seq: &[SourceEntry],
        parent_idx: usize,
        parent_kana_byte_end: &mut usize,
        result: &mut PredictionResult,
    ) {
        // ひらがな小書きはカタカナ小書きに変換 (+0x60)、カタカナはそのまま
        let kana_cp = small_kana_to_kana(small_cp);
        let kana_ch = char::from_u32(kana_cp).unwrap_or('\u{FFFD}');
        let mut buf = [0u8; 4];
        let kana_utf8 = kana_ch.encode_utf8(&mut buf).to_string();

        // 親の orig_idx を取得 (この文字の orig_idx ではなく親のものを使う)
        let parent_orig_idx = source_seq[parent_idx].orig_idx as usize;

        // 挿入: kana_text の parent_kana_byte_end バイト目に kana_utf8 を入れ、
        //       kana_to_src_index / confidences も対応する位置に挿入する。
        // (kana_to_src_index の要素数 = kana_text のバイト数なので、
        //  parent_kana_byte_end は両方のインデックスとして使える)
        result
            .kana_text
            .insert_str(*parent_kana_byte_end, &kana_utf8);
        for offset in 0..kana_utf8.len() {
            result
                .kana_to_src_index
                .insert(*parent_kana_byte_end + offset, parent_orig_idx);
            result
                .confidences
                .insert(*parent_kana_byte_end + offset, conf);
            result
                .decision_sources
                .insert(*parent_kana_byte_end + offset, dec);
        }
        *parent_kana_byte_end += kana_utf8.len();
    }

    // ============================================================
    // 診断 API（trace / label スキャナ）
    // ============================================================

    /// テキストを推論し、原文文字ごとに「かな・決定根拠・自信度・上位特徴量寄与度」を
    /// まとめた [`TraceResult`] を返す（`momo-inspect trace` 用）。
    ///
    /// `top_n` は各文字で表示する特徴量寄与度の上位件数（0 で寄与度を計算しない）。
    /// 寄与度は LR / LR_LOW（読みモデル駆動）の文字にのみ付く。
    ///
    /// 寄与度は原文テキストを再度特徴量化して各位置の argmax クラスに対して算出する。
    /// 欧文リガチャ等の正規化や括弧を含む入力では、かな・決定根拠・自信度は正しいが、
    /// 寄与度の位置対応がずれる場合がある（プレーンな和文では一致する）。
    pub fn trace(&self, text: &str, top_n: usize) -> Result<TraceResult> {
        let pred = self.predict(text)?;
        let explain = self.explain_by_source_byte(&pred.source_text, top_n);

        // かな列のバイト位置のうち「文字の先頭」であるものの集合（複合バイトの
        // 継続バイトを除いて1文字ずつ取り出すため）。
        let kana_char_starts: std::collections::HashSet<usize> = pred
            .kana_text
            .char_indices()
            .map(|(byte, _)| byte)
            .collect();

        let mut rows = Vec::new();
        for (b, ch) in pred.source_text.char_indices() {
            let kana_bytes = &pred.src_to_kana_index[b];

            // この原文文字に対応するかな文字と、その自信度・決定根拠を集める。
            // 原文の空白でない文字に付いた空白はマスあけ。読みとは分けて `split` に入れる
            // （自信度がマスあけの確率なので、読みの自信度の最小値に混ぜない）。
            let own_space = get_char_type(ch) == CharType::Space;
            let mut kana = String::new();
            let mut min_conf: Option<f32> = None;
            let mut first_dec: Option<DecisionSource> = None;
            let mut split: Option<TraceSplit> = None;
            for &kb in kana_bytes {
                if !own_space && pred.kana_text.as_bytes()[kb] == b' ' {
                    split.get_or_insert(TraceSplit {
                        decision: pred.decision_sources[kb],
                        confidence: pred.confidences[kb],
                    });
                    continue;
                }
                // バイト位置がかな文字の先頭のときだけ1文字取り出す。
                if kana_char_starts.contains(&kb) {
                    kana.extend(pred.kana_text[kb..].chars().next());
                }
                let c = pred.confidences[kb];
                min_conf = Some(min_conf.map_or(c, |m| m.min(c)));
                if first_dec.is_none() {
                    first_dec = Some(pred.decision_sources[kb]);
                }
            }

            // 寄与度は読みモデル駆動（LR / LR_LOW）の文字にのみ付ける。
            let contributions = match first_dec {
                Some(DecisionSource::Lr) | Some(DecisionSource::LrLow) => {
                    explain.get(&b).cloned().unwrap_or_default()
                }
                _ => Vec::new(),
            };

            rows.push(TraceRow {
                source: ch,
                kana,
                decision: first_dec,
                confidence: min_conf,
                split,
                contributions,
            });
        }

        Ok(TraceResult {
            source_text: pred.source_text.clone(),
            kana_text: pred.kana_text.clone(),
            rows,
        })
    }

    /// 特徴量名に対する読みモデルのクラス別重みを、重みの降順で返す
    /// （`momo-inspect label` 用）。
    ///
    /// `feature` は完全な特徴量名（`char_s=金` / `type_trans_p1_s=KANJI->KANJI` 等）、
    /// または単一文字。単一文字は `char_s=<文字>` として扱う（Python 版が `char=`
    /// を引いて形骸化していたのを、現行の特徴量名に合わせて修正したもの）。
    /// 未知・不正な特徴量名、または語彙に無い特徴量は空 Vec。
    pub fn feature_label_weights(&self, feature: &str) -> Vec<(String, f32)> {
        let key = match self.parse_feature_name(feature) {
            Some(k) => k,
            None => {
                // 特徴量名として解釈できなければ、単一（複合）文字の char_s とみなす。
                match FeatureKey::parse_name(&format!("char_s={feature}")) {
                    Some(k) => k,
                    None => return Vec::new(),
                }
            }
        };
        let Some(id) = self.model.vocab_find(&key) else {
            return Vec::new();
        };
        let mut weights: Vec<(String, f32)> = self
            .model
            .read_feature_column(id)
            .into_iter()
            .filter_map(|(cls, w)| self.model.read_class(cls).map(|name| (name.to_string(), w)))
            .collect();
        weights.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        weights
    }

    /// 原文の各文字（バイト位置）→ 上位特徴量寄与度、のマップを作る。
    ///
    /// 各位置を argmax して、その採用クラスに対する発火特徴量の重みを寄与度とする。
    /// Python 版 `_explain_position` に対応。
    fn explain_by_source_byte(
        &self,
        text: &str,
        top_n: usize,
    ) -> std::collections::HashMap<usize, Vec<Contribution>> {
        let mut map = std::collections::HashMap::new();
        if top_n == 0 || text.is_empty() {
            return map;
        }
        let source_seq = to_source_seq(text);
        if source_seq.is_empty() {
            return map;
        }
        let (name_flags, _) =
            crate::name_dict::compute_name_matches(&source_seq, self.model.name_dict());
        let all_keys = compute_source_features(&source_seq, &name_flags);

        let n_cls = self.model.n_classes() as usize;
        let mut scratch = self.model.new_scratch();
        let mut scores = vec![0f32; n_cls];

        // 確定済みの前方読み（read_p*）は、この診断経路では各位置の argmax を
        // そのまま確定読みとみなす（本経路のフォールバックや括弧処理は再現しない。
        // 寄与度は元々 LR 駆動の文字にしか付けないので、診断用途には十分）。
        let mut decided: Vec<Option<u32>> = vec![None; source_seq.len()];

        for (i, entry) in source_seq.iter().enumerate() {
            // 発火特徴量の (FeatureKey, feature_id) ペアを集める。
            let mut pairs: Vec<(FeatureKey, u32)> = Vec::new();
            let mut ids: Vec<u32> = Vec::new();
            for k in &all_keys[i] {
                if let Some(id) = self.model.vocab_find(k) {
                    pairs.push((*k, id));
                    ids.push(id);
                }
            }
            for k in 1..=3 {
                let Some(cls) = i.checked_sub(k).and_then(|j| decided[j]) else {
                    continue;
                };
                let key = FeatureKey::char_1(FeatureType::read_prev(k).unwrap(), cls);
                if let Some(id) = self.model.vocab_find(&key) {
                    pairs.push((key, id));
                    ids.push(id);
                }
            }
            let prev_read_label = i
                .checked_sub(1)
                .and_then(|j| self.resolved_read_label(&decided, j));
            let (best_cls, _) =
                self.read_argmax(entry, &ids, &mut scratch, &mut scores, prev_read_label);
            let best_cls = best_cls as u32;
            decided[i] = Some(best_cls);

            // 採用クラスに対して非ゼロ重みを持つ特徴量だけを寄与度に集める。
            let mut contribs: Vec<Contribution> = Vec::new();
            for (key, id) in &pairs {
                if let Some((_, w)) = self
                    .model
                    .read_feature_column(*id)
                    .into_iter()
                    .find(|(cls, _)| *cls == best_cls)
                {
                    contribs.push(Contribution {
                        feature: self.feature_name(key),
                        weight: w,
                    });
                }
            }
            // 寄与度の降順（Python と同じく符号付き値でソート）で上位 top_n。
            contribs.sort_by(|a, b| {
                b.weight
                    .partial_cmp(&a.weight)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            contribs.truncate(top_n);
            map.insert(entry.orig_idx as usize, contribs);
        }
        map
    }
}

// ============================================================
// 自由関数
// ============================================================

/// 正規化テキスト基準の予測結果を原文（正規化前）基準へ戻す。
///
/// `normalize_input()` は欧文リガチャ等で 1→N 展開を行うため、パイプラインが
/// 参照するバイト位置は原文とずれ得る。source_text を原文へ差し替え、
/// kana_to_src_index / src_to_kana_index を原文のバイト位置へ変換する。
/// 展開で同じ原文文字に複数の正規化後文字が対応する場合、その仮名位置は
/// すべて原文の1文字（の先頭バイト位置）に集約される。
///
/// `byte_map` は正規化後テキストの各バイト位置 → 原文バイト位置の対応
/// （[`crate::normalize::NormalizedText::byte_map`]）。
fn remap_result_to_source(result: &mut PredictionResult, source_text: &str, byte_map: &[usize]) {
    for v in &mut result.kana_to_src_index {
        *v = byte_map[*v];
    }
    let mut src_to_kana: Vec<Vec<usize>> = vec![Vec::new(); source_text.len()];
    for (norm_byte, kana_positions) in std::mem::take(&mut result.src_to_kana_index)
        .into_iter()
        .enumerate()
    {
        if !kana_positions.is_empty() {
            src_to_kana[byte_map[norm_byte]].extend(kana_positions);
        }
    }
    result.src_to_kana_index = src_to_kana;
    result.source_text = source_text.to_string();
}

// ============================================================
// 括弧の処理（Aside span 抽出 / Inline 括弧の除去 / 合成）
// ============================================================

/// かな列へ挿入する「原子」（Aside span 一式）。常に直前の語へ食いつく
/// （注釈は前の語を修飾するため）。
struct Atom {
    /// 挿入位置。この原子が本来あったテキストの **UTF-8 バイト位置**。
    pos: usize,
    /// 挿入するかな（`（` + 中身のかな + `）`）。
    kana: String,
    /// `kana` のバイトごとの原文位置。
    srcs: Vec<usize>,
    /// `kana` のバイトごとの自信度。
    confs: Vec<f32>,
    /// `kana` のバイトごとの決定根拠（trace 用）。
    decs: Vec<DecisionSource>,
}

/// 本文から抜き出した Aside span（注釈系括弧とその中身）。
struct AsideSpan {
    /// 開き括弧の先頭バイト位置（= 抜いた跡の位置）。
    pos: usize,
    open: char,
    close: char,
    /// 中身のバイト範囲（括弧の内側）。
    content: std::ops::Range<usize>,
    /// 閉じ括弧の先頭バイト位置。
    close_pos: usize,
}

/// テキストの各バイト → 元テキストのバイト位置、の対応を作りながら
/// 部分文字列を取り除いた結果。
struct Removed {
    text: String,
    /// `text` の各バイト → 元テキストの対応文字の先頭バイト位置。
    byte_map: Vec<usize>,
}

/// 最も外側の Aside span を抜き出し、残りの本文と対応表を返す。
///
/// 入れ子（`（a（b）c）`）は外側だけを span とし、中身は再帰的な推論に委ねる。
/// 対応する閉じが無い開き括弧は span にせず本文に残す（後段で単独括弧として
/// 処理される）。
fn extract_aside_spans(text: &str) -> (Removed, Vec<AsideSpan>) {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut spans: Vec<AsideSpan> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let (b, c) = chars[i];
        if let Some((Role::Open, Treatment::Aside)) = bracket::lookup(c) {
            // 付く相手（ホスト）の無い括弧は注釈ではなくタグ・見出し番号などの
            // 本文の一部として本文に残す（`bracket::lacks_host` 参照）。
            // 対応する閉じ括弧は、開きしか見ないこのループでは単独括弧のまま
            // 本文に残り、Inline括弧と同じくトークン化される。
            let prev = i.checked_sub(1).map(|k| chars[k].1);
            if bracket::lacks_host(prev) {
                i += 1;
                continue;
            }
            // 対応する閉じを探す（同種の Aside 括弧の入れ子を数える）
            let mut depth = 0usize;
            let mut close_at: Option<usize> = None;
            for (j, &(_, cj)) in chars.iter().enumerate().skip(i) {
                match bracket::lookup(cj) {
                    Some((Role::Open, Treatment::Aside)) => depth += 1,
                    Some((Role::Close, Treatment::Aside)) => {
                        depth -= 1;
                        if depth == 0 {
                            if bracket::is_pair(c, cj) {
                                close_at = Some(j);
                            }
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(j) = close_at {
                let (cb, cc) = chars[j];
                spans.push(AsideSpan {
                    pos: b,
                    open: c,
                    close: cc,
                    content: (b + c.len_utf8())..cb,
                    close_pos: cb,
                });
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }

    // span の範囲を除いた本文を組み立てる
    let mut out = String::with_capacity(text.len());
    let mut byte_map = Vec::with_capacity(text.len());
    let mut span_iter = spans.iter().peekable();
    let mut b = 0usize;
    while b < text.len() {
        if let Some(sp) = span_iter.next_if(|sp| sp.pos == b) {
            b = sp.close_pos + sp.close.len_utf8();
            continue;
        }
        let c = text[b..].chars().next().expect("char boundary");
        out.push(c);
        for _ in 0..c.len_utf8() {
            byte_map.push(b);
        }
        b += c.len_utf8();
    }
    (
        Removed {
            text: out,
            byte_map,
        },
        spans,
    )
}

/// [`extract_aside_spans`] の特徴量専用ビュー版。span を完全に除去せず、
/// 1個の ASIDE_TOKEN（bracket.rs参照）に置き換えたテキストを返す。
///
/// 出力・マスあけの決定には使わない（それは [`extract_aside_spans`] が
/// 引き続き担う）。隣接する実文字の bigram/trigram/kanji_run/kanji_pos_first
/// 等の特徴量が「注釈がそこにあった」ことを認識できるようにするためだけの
/// テキストを作る。`spans` は `extract_aside_spans(text)` の戻り値をそのまま
/// 渡すこと（同じ `text` に対して計算したものであること）。
fn replace_aside_spans_with_token(text: &str, spans: &[AsideSpan]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut span_iter = spans.iter().peekable();
    let mut b = 0usize;
    while b < text.len() {
        if let Some(sp) = span_iter.next_if(|sp| sp.pos == b) {
            out.push(bracket::ASIDE_TOKEN);
            b = sp.close_pos + sp.close.len_utf8();
            continue;
        }
        let c = text[b..].chars().next().expect("char boundary");
        out.push(c);
        b += c.len_utf8();
    }
    out
}

/// 特徴量計算専用ビューを作る: 括弧文字を除去せず、その場で
/// INLINE_OPEN_TOKEN/INLINE_CLOSE_TOKEN（bracket.rs参照）に置き換えたテキスト
/// を返す（1文字対1文字の置換なので文字数は変わらない）。出力・ctype分岐・
/// 境界判定には使わない（それは実文字ベースの `text` 側が担う）。個々の
/// 括弧字形はbigram/trigram特徴量にとって希少すぎて汎化しないため、圧縮
/// トークンに置き換える。
fn replace_inline_brackets_with_token(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if let Some((role, _)) = bracket::lookup(c) {
            out.push(match role {
                Role::Open => bracket::INLINE_OPEN_TOKEN,
                Role::Close => bracket::INLINE_CLOSE_TOKEN,
            });
        } else {
            out.push(c);
        }
    }
    out
}

/// かな列の空白のうち、`src` が指すものが原文由来（バイパスで素通しされた
/// 「内容」）かどうか。
///
/// かな列の空白には性質の違う2つが混ざっている:
///
/// - **境界スペース**: 境界モデルが挿入した分かち書きの「判断」。src は直前の
///   内容文字を指すので false になる。
/// - **原文の空白**: 書き手が書いた「内容」。src は自分自身を指すので true。
///
/// 空白判定は 0x20 の直接比較ではなく char_type に委ねる。get_char_type は
/// Unicode の空白全体（タブ・NBSP・全角スペース等）を Space = バイパス対象と
/// するので、「原文由来か＝バイパスされたか」をその基準で見分けられる。
fn is_source_space(text: &str, src: usize) -> bool {
    text[src..]
        .chars()
        .next()
        .is_some_and(|c| get_char_type(c) == CharType::Space)
}

/// かな列の末尾から境界スペースを落とす。原文の空白（[`is_source_space`]）は残す。
///
/// 境界スペースの役割は前の語と「次の語」を分けること。後ろに残るのが空白だけなら
/// 次の語は存在しないので、その境界スペースは区切りとして意味を持たない。一方で
/// 原文の空白は書き手が書いた内容なので、何マスあっても、境界スペースの手前でも
/// 後ろでも、そのまま残す。
///
/// 結果として行末の空白は常に「原文が持つぶんちょうど」に落ち着き、境界モデルが
/// 最終文字に何を返しても増減しない。エディタは編集行末の空白にキャレットを置く
/// ので、この安定性がそのまま行末キャレット表示の安定性になる。
///
/// `text` は `result` のインデックスが基準にしている原文。
fn trim_trailing_boundary_spaces(result: &mut PredictionResult, text: &str) {
    // bypass 分岐は境界スペースを出さないので、末尾の空白列に境界スペースは実際には
    // 高々1個（列の先頭）しか現れないが、位置に依存しない形で書いておく。
    let mut cuts: Vec<usize> = Vec::new();
    for (kb, ch) in result.kana_text.char_indices().rev() {
        if get_char_type(ch) != CharType::Space {
            break;
        }
        if !is_source_space(text, result.kana_to_src_index[kb]) {
            cuts.push(kb);
        }
    }
    // 末尾側から積んだので cuts は降順。この順に消せば残りの添字がずれない。
    // 境界スペースは必ず1バイトの ' ' なので、3列とも同じ位置を1つずつ消す。
    for kb in cuts {
        result.kana_text.remove(kb);
        result.kana_to_src_index.remove(kb);
        result.confidences.remove(kb);
        result.decision_sources.remove(kb);
    }
}

/// かな列へ Aside span の原子を挿入する。常に直前の語へ食いつける
/// （文頭で直前の語が無ければ先頭に置く）。
///
/// **境界モデルが入れたマスあけには一切触らない。** Aside span は本文から
/// 抜いてあるため、本文側の境界判断は括弧が無かったときのまま正しい
/// （`週末カラオケ` の語境界がそのまま `週末（3連休）␣カラオケ` の空きになる）。
fn splice_atoms(result: &mut PredictionResult, text: &str, mut atoms: Vec<Atom>) {
    if atoms.is_empty() {
        return;
    }
    atoms.sort_by_key(|a| a.pos);

    // --- かな列をセル（1かな文字＝1セル）へ分解 ---
    struct Cell {
        ch: char,
        src: usize,
        conf: f32,
        dec: DecisionSource,
        space: bool,
    }
    let mut cells: Vec<Cell> = Vec::with_capacity(result.kana_text.len());
    for (kb, ch) in result.kana_text.char_indices() {
        let src = result.kana_to_src_index[kb];
        cells.push(Cell {
            ch,
            src,
            conf: result.confidences[kb],
            dec: result.decision_sources[kb],
            // 原文の空白は書き手が書いたデータなので内容セルとして扱う。
            space: get_char_type(ch) == CharType::Space && !is_source_space(text, src),
        });
    }
    // 内容セル（境界スペース以外）の index。src は左→右で非減少。
    let content: Vec<usize> = cells
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.space)
        .map(|(i, _)| i)
        .collect();

    // --- 原子を直前の内容セルへ割り付ける（常に前の語へ食いつく） ---
    use std::collections::HashMap;
    let mut suffix: HashMap<usize, Vec<&Atom>> = HashMap::new();
    // 内容セルが手前に無い退化ケース（文頭の Aside span）。
    let mut leading: Vec<&Atom> = Vec::new();
    for atom in &atoms {
        match content.iter().rev().find(|&&ci| cells[ci].src < atom.pos) {
            Some(&ci) => suffix.entry(ci).or_default().push(atom),
            None => leading.push(atom),
        }
    }

    // --- 再構築 ---
    let mut kana = String::new();
    let mut k2s: Vec<usize> = Vec::new();
    let mut conf: Vec<f32> = Vec::new();
    let mut decs: Vec<DecisionSource> = Vec::new();

    struct Sink<'a> {
        kana: &'a mut String,
        k2s: &'a mut Vec<usize>,
        conf: &'a mut Vec<f32>,
        decs: &'a mut Vec<DecisionSource>,
    }
    let mut sink = Sink {
        kana: &mut kana,
        k2s: &mut k2s,
        conf: &mut conf,
        decs: &mut decs,
    };

    let push_text = |sink: &mut Sink, s: &str, src: usize, c: f32, dec: DecisionSource| {
        sink.kana.push_str(s);
        for _ in 0..s.len() {
            sink.k2s.push(src);
            sink.conf.push(c);
            sink.decs.push(dec);
        }
    };
    let push_atom = |sink: &mut Sink, a: &Atom| {
        sink.kana.push_str(&a.kana);
        sink.k2s.extend_from_slice(&a.srcs);
        sink.conf.extend_from_slice(&a.confs);
        sink.decs.extend_from_slice(&a.decs);
    };

    if content.is_empty() {
        for a in &atoms {
            push_atom(&mut sink, a);
        }
    } else {
        for a in &leading {
            push_atom(&mut sink, a);
        }

        for j in 0..content.len() {
            let ci = content[j];

            let mut buf = [0u8; 4];
            push_text(
                &mut sink,
                cells[ci].ch.encode_utf8(&mut buf),
                cells[ci].src,
                cells[ci].conf,
                cells[ci].dec,
            );
            if let Some(closes) = suffix.get(&ci) {
                for a in closes {
                    push_atom(&mut sink, a);
                }
            }

            // 次の内容セルとの境界。モデルの判断をそのまま通す。
            if j + 1 < content.len() {
                let next_ci = content[j + 1];
                if let Some(sp) = cells[ci + 1..next_ci].iter().find(|c| c.space) {
                    // 境界スペースは「直前に出したもの」へ帰属させる。かなの並び順と
                    // 原文位置の順序を一致させておかないと、src_to_kana から原文順に
                    // 組み立て直す format_segmented がスペースを括弧より前に見せる。
                    let space_src = suffix
                        .get(&ci)
                        .and_then(|v| v.last())
                        .and_then(|a| a.srcs.last().copied())
                        .unwrap_or(cells[ci].src);
                    // 自信度・決定根拠は、境界モデル（または BERT）が付けたものを引き継ぐ。
                    push_text(&mut sink, " ", space_src, sp.conf, sp.dec);
                }
            }
        }
    }

    // --- 結果を確定し、逆引きを作り直す ---
    result.kana_text = kana;
    result.kana_to_src_index = k2s;
    result.confidences = conf;
    result.decision_sources = decs;
    result.source_text = text.to_string();
    let mut src_to_kana: Vec<Vec<usize>> = vec![Vec::new(); text.len()];
    for (j, &src) in result.kana_to_src_index.iter().enumerate() {
        if src < text.len() {
            src_to_kana[src].push(j);
        }
    }
    result.src_to_kana_index = src_to_kana;
}

/// スコア配列の argmax を返す。同点ならクラス id の大きい方を選ぶ。
///
/// `BLOCK` 個ずつ最大値だけを求め、最大のブロックを覚えておいて、位置はその中だけで探す。
/// 位置を持ち回りながら探すと 1 要素ごとに前の結果を待つことになって遅い。ブロック内は
/// 独立した `LANES` 本に分け、コンパイラが SIMD 命令にできる形にしてある。
///
/// `n_classes >= 1` は loader (`MomoModel` 読み込み時) が保証する不変条件。
fn unconstrained_argmax(scores: &[f32]) -> (usize, f32) {
    const LANES: usize = 8;
    const BLOCK: usize = 64;

    // 大きい方を分岐なしの 1 命令で選べる書き方が CPU で違う（値はどちらも同じ）。
    // RISC-V は `f32::max` が fmax.s に、x86-64 は比較の形が maxps になり、
    // 逆にすると ESP32-P4 では分岐が、x86-64 では NaN の扱いのぶんの命令が増えて遅い。
    let larger = |a: f32, b: f32| {
        if cfg!(target_arch = "riscv32") {
            a.max(b)
        } else if b > a {
            b
        } else {
            a
        }
    };

    let mut best = f32::NEG_INFINITY;
    let mut best_start = 0;
    for (b, block) in scores.chunks(BLOCK).enumerate() {
        let mut lanes = [f32::NEG_INFINITY; LANES];
        let mut chunks = block.chunks_exact(LANES);
        for chunk in &mut chunks {
            for (m, &s) in lanes.iter_mut().zip(chunk) {
                *m = larger(*m, s);
            }
        }
        let max = lanes
            .iter()
            .chain(chunks.remainder())
            .fold(f32::NEG_INFINITY, |m, &s| larger(m, s));
        if max >= best {
            best = max;
            best_start = b * BLOCK;
        }
    }

    // 見つからないのは全要素が NaN のときだけ（壊れたモデル）。落とさずに末尾を返す。
    let block = &scores[best_start..scores.len().min(best_start + BLOCK)];
    let i = block
        .iter()
        .rposition(|&s| s == best)
        .map_or(scores.len() - 1, |i| best_start + i);
    (i, scores[i])
}

/// 辞書の読み候補 `readings` のいずれかと一致するクラスの中で、
/// 最もスコアが高いものを返す。一致するクラスが1つも無ければ `None`
/// （呼び出し側で `unconstrained_argmax` にフォールバックする）。
#[cfg(test)]
fn constrained_argmax(
    scores: &[f32],
    class_labels: &[String],
    readings: &[String],
) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (cls, lbl) in class_labels.iter().enumerate() {
        if readings.iter().any(|r| r == lbl) {
            let s = scores[cls];
            if best.is_none_or(|(_, best_s)| s > best_s) {
                best = Some((cls, s));
            }
        }
    }
    best
}

/// 候補クラス id（昇順・重複なし）の中でスコア最大のものを返す。
///
/// スコアは `score_of(クラス id)` で、候補のぶんだけ求める。
/// 同点なら id の小さい方（= 文字列版 [`constrained_argmax`] がクラス順に走査して
/// 最初に見つけたもの）を選ぶ。候補が空なら None。
fn constrained_argmax_cls(
    score_of: impl Fn(usize) -> f32,
    candidates: &[usize],
) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for &cls in candidates {
        let s = score_of(cls);
        if best.is_none_or(|(_, best_s)| s > best_s) {
            best = Some((cls, s));
        }
    }
    best
}

/// 単一文字辞書の読み文字列をモデルのクラス id（昇順・重複なし）へ解決する。
/// モデルのクラスに無い読みは落とす。同じラベルが複数クラスにある場合は小さい id を採る。
fn resolve_single_char_dict(
    dict: Vec<(char, Vec<String>)>,
    class_labels: &[String],
) -> Vec<(char, Vec<usize>)> {
    let mut index: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (cls, lbl) in class_labels.iter().enumerate() {
        index.entry(lbl.as_str()).or_insert(cls);
    }
    dict.into_iter()
        .map(|(ch, readings)| {
            let mut ids: Vec<usize> = readings
                .iter()
                .filter_map(|r| index.get(r.as_str()).copied())
                .collect();
            ids.sort_unstable();
            ids.dedup();
            (ch, ids)
        })
        .collect()
}

/// 単一文字辞書 TSV を読み込み、char でソートされた Vec を返す。
///
/// フォーマット: 文字(漢字・数字1文字)[TAB]読み1[TAB]読み2[TAB]...
/// ロード後に sort_unstable_by_key でソートするので、TSV の行順は問わない。
fn load_single_char_dict(path: &Path) -> Result<Vec<(char, Vec<String>)>> {
    let content = std::fs::read_to_string(path).map_err(|e| Error::DictIo {
        path: path.to_path_buf(),
        source: e,
    })?;
    let mut dict: Vec<(char, Vec<String>)> = content
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let mut parts = l.splitn(2, '\t');
            let ch_str = parts.next()?;
            let ch = ch_str.chars().next()?;
            let readings: Vec<String> = parts
                .next()
                .unwrap_or("")
                .split('\t')
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .collect();
            if readings.is_empty() {
                return None;
            }
            Some((ch, readings))
        })
        .collect();
    dict.sort_unstable_by_key(|(k, _)| *k);
    Ok(dict)
}

/// ソート済み単一文字辞書から文字をバイナリサーチで引く。
fn lookup_single_char_dict<'a, T>(dict: &'a [(char, Vec<T>)], ch: char) -> Option<&'a [T]> {
    dict.binary_search_by_key(&ch, |(k, _)| *k)
        .ok()
        .map(|i| dict[i].1.as_slice())
}

/// シグモイド関数 σ(x) = 1 / (1 + exp(-x))
#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// 英字（Alpha）または算用数字（Numeric）か。全角も含む（`CharType::is_latin` 相当）。
/// 漢数字（JapaneseNumeric）は和文扱いのため含めない。
#[inline]
fn is_alnum(ct: CharType) -> bool {
    matches!(ct, CharType::Alpha | CharType::Numeric)
}

/// ASCII/欧文トークンを構成する可視文字か。
///
/// 日本語に混ざった ASCII・Latin-1 の連続は、原文どおり1トークンとして保つための
/// 判定。文字・数字・記号（`-` `.` `=` `&` `#` …）を問わず含む。
/// - 可視 ASCII: `0x21..=0x7E`（空白・制御を除く）
/// - Latin-1 可視文字: `0xA1..=0xFF`（NBSP `0xA0`・軟ハイフン `0xAD` を除く。
///   é ñ ü « ° 等の欧文文字）
#[inline]
fn is_western_runner(cp: u32) -> bool {
    matches!(cp, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// 位置 `i` の直後が ASCII/欧文トークンの内部境界か。
///
/// 日本語に混ざった ASCII・欧文の連続は原文どおりに保つ（意味的に分割可能でも、
/// 原文が繋げているなら分けない＝原文忠実）。`test=hogehoge` や `CRISPR-Cas9` の
/// 内部を割らない。割れ得るのは英数字の直後だけ（記号は bypass で境界を出さない）
/// なので「`i` が英数字 かつ 次が可視 ASCII/Latin-1 または全角英数字」で判定する。
/// ランの末尾（次が日本語）だけモデルが決める（X線=続ける / Recボタン=分ける）。
///
/// `i` 自身が英数字でなければ false（末尾も false）。
#[inline]
fn is_alnum_run_internal(source_seq: &[SourceEntry], i: usize) -> bool {
    if !is_alnum(source_seq[i].ctype) {
        return false;
    }
    source_seq
        .get(i + 1)
        .is_some_and(|next| is_alnum(next.ctype) || is_western_runner(next.cp))
}

/// 各位置の特徴量キーを統合語彙で一度だけ引き、読みモデル用の feature_id 列と
/// 境界モデル用の [`VocabRef`] 列を同時に作る（二分探索は位置×キーにつき 1 回）。
fn resolve_all<M: WeightModel>(
    all_feat_keys: &[Vec<FeatureKey>],
    model: &M,
) -> (Vec<Vec<u32>>, Vec<Vec<VocabRef>>) {
    let mut all_ids = Vec::with_capacity(all_feat_keys.len());
    let mut all_refs = Vec::with_capacity(all_feat_keys.len());
    for keys in all_feat_keys {
        let refs: Vec<VocabRef> = keys.iter().filter_map(|k| model.resolve(k)).collect();
        all_ids.push(refs.iter().map(|r| r.feature_id).collect());
        all_refs.push(refs);
    }
    (all_ids, all_refs)
}

/// ひらがなコードポイントをカタカナに変換する (+0x60)。
/// ひらがな範囲 (U+3041..=U+3096) 以外はそのまま返す。
#[inline]
fn hiragana_to_katakana(cp: u32) -> u32 {
    if (0x3041..=0x3096).contains(&cp) {
        cp + 0x60
    } else {
        cp
    }
}

/// ひらがなユニットをカタカナに直接変換して返す。
fn hiragana_direct(entry: &SourceEntry) -> String {
    let mut s = String::new();
    if let Some(c) = char::from_u32(hiragana_to_katakana(entry.cp)) {
        s.push(c);
    }
    if entry.compound_len >= 2 {
        if let Some(c) = char::from_u32(hiragana_to_katakana(entry.cp2)) {
            s.push(c);
        }
    }
    s
}

/// カタカナユニットを原文のまま文字列化する。
fn katakana_passthrough(entry: &SourceEntry) -> String {
    let mut s = String::new();
    if let Some(c) = char::from_u32(entry.cp) {
        s.push(c);
    }
    if entry.compound_len >= 2 {
        if let Some(c) = char::from_u32(entry.cp2) {
            s.push(c);
        }
    }
    s
}

/// 々の繰り返し判定: 先頭音節の連濁マップ（カタカナ）。
fn rendaku_first(c: char) -> Option<char> {
    match c {
        'カ' => Some('ガ'),
        'キ' => Some('ギ'),
        'ク' => Some('グ'),
        'ケ' => Some('ゲ'),
        'コ' => Some('ゴ'),
        'サ' => Some('ザ'),
        'シ' => Some('ジ'),
        'ス' => Some('ズ'),
        'セ' => Some('ゼ'),
        'ソ' => Some('ゾ'),
        'タ' => Some('ダ'),
        'チ' => Some('ヂ'),
        'ツ' => Some('ヅ'),
        'テ' => Some('デ'),
        'ト' => Some('ド'),
        'ハ' => Some('バ'),
        'ヒ' => Some('ビ'),
        'フ' => Some('ブ'),
        'ヘ' => Some('ベ'),
        'ホ' => Some('ボ'),
        _ => None,
    }
}

/// ライマンの法則チェック用: 有声阻害音（濁音）の判定。
fn is_voiced_obstruent(c: char) -> bool {
    matches!(
        c,
        'ガ' | 'ギ'
            | 'グ'
            | 'ゲ'
            | 'ゴ'
            | 'ザ'
            | 'ジ'
            | 'ズ'
            | 'ゼ'
            | 'ゾ'
            | 'ダ'
            | 'ヂ'
            | 'ヅ'
            | 'デ'
            | 'ド'
            | 'バ'
            | 'ビ'
            | 'ブ'
            | 'ベ'
            | 'ボ'
    )
}

/// `reading` の連濁形（先頭モーラを濁音化した文字列）を返す。
/// 先頭モーラが濁音化できない、または `reading` が既に濁音を含む
/// （ライマンの法則: 二重連濁は起きない）場合は `None`。
fn rendaku_form(reading: &str) -> Option<String> {
    let mut chars = reading.chars();
    let first = chars.next()?;
    let voiced = rendaku_first(first)?;
    if reading.chars().any(is_voiced_obstruent) {
        return None;
    }
    Some(std::iter::once(voiced).chain(chars).collect())
}

/// 々の予測として妥当かどうかを検証する。
///
/// `label` が `last_fallback` そのまま、または連濁形（ライマンの法則に反しない場合）なら true。
fn is_valid_repeat(label: &str, last_fallback: &str) -> bool {
    label == last_fallback || rendaku_form(last_fallback).as_deref() == Some(label)
}

/// モデル予測がひらがなユニットに対して合法的かどうかを判定する。
///
/// 合法的な逸脱:
/// - は (U+306F) → ワ  (助詞。ただしマスの頭では不可)
/// - へ (U+3078) → エ  (助詞。ただしマスの頭では不可)
/// - う (U+3046) → ー  (長音)
///
/// 助詞は前の語に続けて書くので、マスの頭には来ない。`at_word_start`（[`starts_word`]
/// で判定する）が真なら、は・へ を助詞と読む予測は通さない（ハ・ヘに戻る）。どこが
/// マスの頭かは境界モデルが決めているので、データで直す余地は残る。
fn is_valid_kana_prediction(
    entry: &SourceEntry,
    label: &str,
    direct: &str,
    at_word_start: bool,
) -> bool {
    if label == direct {
        return true;
    }
    if entry.compound_len == 1 {
        match entry.cp {
            0x306F if label == "ワ" => return !at_word_start,
            0x3078 if label == "エ" => return !at_word_start,
            0x3046 if label == "ー" => return true,
            _ => {}
        }
    }
    false
}

/// 位置 `i` のユニットがマス（点字の語）の頭に来るか。`kana_text` はそこまでに
/// 書き出したかな（`i - 1` の後のマスあけも含む）。
///
/// マスの頭とみなすのは次のとき:
/// - 行頭（まだ何も書き出していない）
/// - 直前が空白（推論したマスあけ・規則で入れたマスあけ・原文の空白）。ただし
///   空白の前が英字の語（Inc. のように後ろに付いた半角の記号を含む）なら除く
/// - 直前の文字が開き括弧か、読点・句点（、。）。読点・句点の後のマスあけは
///   点字の段で入るので、かなには空白が出ない
///
/// 英字の後は、助詞の前でもあけることがある（英字とかなが1語ならつなぎ符で続け、
/// 助詞は1語とは言いがたいのであける）。1語か助詞かはモデルに任せるので、英字の後の
/// 空白はマスの頭の根拠にしない。
///
/// 閉じ括弧の後（「はし」は）と、半角の `!` `.` を含む文末記号の後（Yahoo!は・
/// Inc.は）には助詞が続くので含めない。その他の記号の後は、境界モデルがマスあけを
/// 決めるので「直前が空白」で拾える。
fn starts_word(kana_text: &str, source_seq: &[SourceEntry], i: usize) -> bool {
    if kana_text.is_empty() {
        return true;
    }
    let mut before = source_seq[..i].iter().rev().filter(|e| !e.ctype.is_skip());
    if kana_text.ends_with(char::is_whitespace) {
        // 空白の前の文字（原文の空白も飛ばす）が英字なら、助詞かもしれない。
        return !ends_latin_word(before.filter(|e| e.ctype != CharType::Space));
    }
    before.next().is_some_and(|prev| {
        prev.ctype == CharType::SymbolOpen || matches!(prev.cp, 0x3001 | 0x3002)
    })
}

/// 後ろから前へ並べた原文の文字 `rev_entries` が、英字の語で終わるか。
///
/// Inc. の `.` や Yahoo! の `!` のように、英字の後に付いた半角の記号は英字の語の
/// 一部とみて飛ばす。
fn ends_latin_word<'a>(mut rev_entries: impl Iterator<Item = &'a SourceEntry>) -> bool {
    rev_entries
        .find(|e| !(e.ctype.is_symbol() && is_western_runner(e.cp)))
        .is_some_and(|e| e.ctype == CharType::Alpha)
}

/// 位置 `i` が英字の語の後ろに付いた半角の `.` `!` `?` で、その直後に空白を挟まず
/// 日本語が続くか（Inc.は・Yahoo!で）。
///
/// 文末記号の後は境界モデルに問い合わせない（文の区切りのマスあけは点字の段で入る）。
/// しかし Inc. や Yahoo! の記号は英字の語の一部で、文の終わりとは限らない。後ろの
/// かなを助詞としてあけるか（Inc. ワ）、1語として続けるかは、英字の後と同じく
/// 境界モデルに決めさせる。後ろが英数字や半角の記号なら英字の語の内部（e.g. や
/// U.S.A.）なので問い合わせず、原文どおり続ける。後ろが空白なら原文があけている。
fn ends_latin_word_before_japanese(source_seq: &[SourceEntry], i: usize) -> bool {
    if !matches!(source_seq[i].cp, 0x21 | 0x2E | 0x3F) {
        return false;
    }
    let japanese_follows = source_seq[i + 1..]
        .iter()
        .find(|e| !e.ctype.is_skip())
        .is_some_and(|next| next.ctype != CharType::Space && !is_western_runner(next.cp));
    japanese_follows && ends_latin_word(source_seq[..i].iter().rev().filter(|e| !e.ctype.is_skip()))
}

/// 助数詞用小書きカタカナの判定。
///
/// ヵ (U+30F5) と ヶ (U+30F6) は拗音形成に使わないため、
/// カタカナパススルーの対象から除外してモデルに委ねる。
#[inline]
fn is_counter_small_kana(cp: u32) -> bool {
    matches!(cp, 0x30F5 | 0x30F6)
}

/// 小書き仮名 (拗音・促音など) の判定。
///
/// C++ 版 `SMALL_KANA_LIST` および Python 版 `_SMALL_KANA` と一致:
/// ひらがな: ぁぃぅぇぉ っ ゃゅょ ゎ
/// カタカナ: ァィゥェォ ッ ャュョ ヮ
#[inline]
fn is_small_kana(cp: u32) -> bool {
    matches!(
        cp,
        0x3041 | 0x3043 | 0x3045 | 0x3047 | 0x3049  // ぁぃぅぇぉ
            | 0x3063                                 // っ
            | 0x3083 | 0x3085 | 0x3087               // ゃゅょ
            | 0x308E                                 // ゎ
            | 0x30A1 | 0x30A3 | 0x30A5 | 0x30A7 | 0x30A9  // ァィゥェォ
            | 0x30C3                                  // ッ
            | 0x30E3 | 0x30E5 | 0x30E7                // ャュョ
            | 0x30EE // ヮ
    )
}

/// ひらがな小書き → カタカナ小書き変換 (+0x60)。
/// ひらがな範囲外はそのまま返す。
///
/// C++ 版 `small_kana_to_kana()` と一致。
/// `parent_idx` の親ラベルがカタカナで書かれている前提で、追記する小書きも
/// カタカナ化する。
#[inline]
fn small_kana_to_kana(cp: u32) -> u32 {
    // ぁ (U+3041) 〜 ん (U+3093) の範囲ならカタカナ化
    if (0x3041..=0x3093).contains(&cp) {
        cp + 0x60
    } else {
        cp
    }
}

// ============================================================
// テスト
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================
    // 括弧: Aside span 抽出 / Inline 括弧の除去 / 合成
    // ============================================================

    /// テキストに対する推論結果を手で組み立てるヘルパ。
    /// `kana` の各文字が `srcs[i]`（そのテキストのバイト位置）に対応するとみなす。
    fn make_result(text: &str, kana: &str, srcs: &[usize]) -> PredictionResult {
        let chars: Vec<char> = kana.chars().collect();
        assert_eq!(
            chars.len(),
            srcs.len(),
            "kana 文字数と srcs 長が一致すること"
        );
        let mut kana_to_src = Vec::new();
        for (ch, &s) in chars.iter().zip(srcs) {
            for _ in 0..ch.len_utf8() {
                kana_to_src.push(s);
            }
        }
        PredictionResult {
            source_text: text.to_string(),
            kana_text: kana.to_string(),
            confidences: vec![0.9; kana_to_src.len()],
            decision_sources: vec![DecisionSource::Lr; kana_to_src.len()],
            kana_to_src_index: kana_to_src,
            src_to_kana_index: vec![Vec::new(); text.len()],
        }
    }

    // --- Aside span 抽出 ---

    #[test]
    fn extract_aside_pulls_whole_span_out() {
        // 注釈系は span ごと抜けるので、本文は括弧が無かったときの自然文になる
        let (outer, spans) = extract_aside_spans("週末（３連休）カラオケ");
        assert_eq!(outer.text, "週末カラオケ");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].open, '（');
        assert_eq!(spans[0].close, '）');
        assert_eq!(
            &"週末（３連休）カラオケ"[spans[0].content.clone()],
            "３連休"
        );
    }

    #[test]
    fn extract_aside_leaves_inline_brackets_in_text() {
        // 引用系は span にせず本文に残す（フラット化して一緒に推論するため）
        let (outer, spans) = extract_aside_spans("朝「おはよう」と");
        assert_eq!(outer.text, "朝「おはよう」と");
        assert!(spans.is_empty());
    }

    #[test]
    fn extract_aside_outermost_only_when_nested() {
        // 入れ子は外側だけを span にし、中身は再帰的な推論に委ねる
        let (outer, spans) = extract_aside_spans("a（b（c）d）e");
        assert_eq!(outer.text, "ae");
        assert_eq!(spans.len(), 1);
        assert_eq!(&"a（b（c）d）e"[spans[0].content.clone()], "b（c）d");
    }

    #[test]
    fn extract_aside_skips_brackets_without_host() {
        // 文頭・空白の直後・読点の直後の括弧は注釈ではないので本文に残す
        for text in [
            "（一）点字",
            "未読 （東京都）防災",
            "この問題は、（１）の状況",
        ] {
            let (outer, spans) = extract_aside_spans(text);
            assert_eq!(outer.text, text);
            assert!(spans.is_empty(), "{text}");
        }
    }

    #[test]
    fn extract_aside_without_host_still_finds_nested_with_host() {
        // 外側がホスト無しで本文に残っても、内側がホスト付きなら span にする
        let text = "（東京都（旧）の）";
        let (outer, spans) = extract_aside_spans(text);
        assert_eq!(outer.text, "（東京都の）");
        assert_eq!(spans.len(), 1);
    }

    #[test]
    fn extract_aside_multiple_spans() {
        let (outer, spans) = extract_aside_spans("a（b）c（d）e");
        assert_eq!(outer.text, "ace");
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn extract_aside_unmatched_open_is_not_a_span() {
        // 対応する閉じが無い開き括弧は本文に残し、単独括弧として後段で処理する
        let (outer, spans) = extract_aside_spans("a（bc");
        assert_eq!(outer.text, "a（bc");
        assert!(spans.is_empty());
    }

    #[test]
    fn extract_aside_byte_map_points_at_source() {
        // a（b）c : a=0 （=1(3B) b=4 ）=5(3B) c=8
        let (outer, _) = extract_aside_spans("a（b）c");
        assert_eq!(outer.text, "ac");
        assert_eq!(outer.byte_map, vec![0, 8]);
    }

    // --- 特徴量専用ビュー（圧縮アイデンティティ・トークン） ---

    #[test]
    fn replace_inline_brackets_with_token_keeps_content_and_position() {
        let out = replace_inline_brackets_with_token("a「b」c");
        assert_eq!(
            out,
            format!(
                "a{}b{}c",
                bracket::INLINE_OPEN_TOKEN,
                bracket::INLINE_CLOSE_TOKEN
            )
        );
    }

    #[test]
    fn replace_inline_brackets_with_token_none_when_absent() {
        let out = replace_inline_brackets_with_token("あいう");
        assert_eq!(out, "あいう");
    }

    #[test]
    fn replace_aside_spans_with_token_drops_content() {
        let text = "週末（３連休）カラオケ";
        let (_, spans) = extract_aside_spans(text);
        let out = replace_aside_spans_with_token(text, &spans);
        assert_eq!(out, format!("週末{}カラオケ", bracket::ASIDE_TOKEN));
    }

    #[test]
    fn replace_aside_spans_with_token_combines_with_inline_replacement() {
        // predict_with_brackets が実際に組み立てる順序（Aside→ASIDE_TOKEN、
        // その後Inline→INLINE_*_TOKEN）を通しで確認する。
        let text = "オケ（オーケストラ）の「団員」募集";
        let (_, spans) = extract_aside_spans(text);
        let feature_text = replace_aside_spans_with_token(text, &spans);
        let feature_text = replace_inline_brackets_with_token(&feature_text);
        assert_eq!(
            feature_text,
            format!(
                "オケ{}の{}団員{}募集",
                bracket::ASIDE_TOKEN,
                bracket::INLINE_OPEN_TOKEN,
                bracket::INLINE_CLOSE_TOKEN
            )
        );
    }

    // --- 合成（splice_atoms、Aside専用） ---

    #[test]
    fn splice_keeps_source_space() {
        // 原文の空白は「内容」なので消さない（span の直前の空白は注釈の対象外に
        // なるので、span の直後の空白で確認する）
        let text = "a（b） c";
        let (outer, spans) = extract_aside_spans(text);
        assert_eq!(outer.text, "a c");
        let mut r = make_result(&outer.text, "a c", &[0, 1, 2]);
        remap_result_to_source(&mut r, text, &outer.byte_map);
        let sp = &spans[0];
        let atom = Atom {
            pos: sp.pos,
            kana: "（b）".to_string(),
            srcs: vec![
                sp.pos,
                sp.pos,
                sp.pos,
                sp.content.start,
                sp.close_pos,
                sp.close_pos,
                sp.close_pos,
            ],
            confs: vec![1.0; 7],
            decs: vec![DecisionSource::Bypass; 7],
        };
        splice_atoms(&mut r, text, vec![atom]);
        assert_eq!(r.kana_text, "a（b） c");
    }

    #[test]
    fn splice_keeps_non_ascii_source_whitespace() {
        // 空白判定は char_type 基準なので 0x20 以外の原文空白も保存される
        for ws in ['\u{3000}', '\u{00A0}', '\t'] {
            let text: String = format!("a（b）{ws}c");
            let (outer, spans) = extract_aside_spans(&text);
            assert_eq!(outer.text, format!("a{ws}c"));
            let mut r = make_result(&outer.text, &format!("a{ws}c"), &[0, 1, 1 + ws.len_utf8()]);
            remap_result_to_source(&mut r, &text, &outer.byte_map);
            let sp = &spans[0];
            let atom = Atom {
                pos: sp.pos,
                kana: "（b）".to_string(),
                srcs: vec![
                    sp.pos,
                    sp.pos,
                    sp.pos,
                    sp.content.start,
                    sp.close_pos,
                    sp.close_pos,
                    sp.close_pos,
                ],
                confs: vec![1.0; 7],
                decs: vec![DecisionSource::Bypass; 7],
            };
            splice_atoms(&mut r, &text, vec![atom]);
            assert_eq!(r.kana_text, text, "原文空白 {ws:?} が保存されること");
        }
    }

    #[test]
    fn splice_aside_span_hugs_left_and_keeps_outer_boundary() {
        // 週末（３連休）カラオケ 型。本文 "ac" の語境界（a␣c）はモデルの判断そのままで、
        // span は前の語へ食いつくので空きは span の右に残る。
        // a（b）c : a=0 （=1(3B) b=4 ）=5(3B) c=8
        let text = "a（b）c";
        let (outer, spans) = extract_aside_spans(text);
        assert_eq!(outer.text, "ac");
        // 本文はモデルが "a c" と分割したと仮定
        let mut r = make_result(&outer.text, "a c", &[0, 0, 1]);
        remap_result_to_source(&mut r, text, &outer.byte_map);
        // span の中身 "b" は独立推論済みとして原子を組む
        let sp = &spans[0];
        let atom = Atom {
            pos: sp.pos,
            kana: "（b）".to_string(),
            srcs: vec![1, 1, 1, 4, 5, 5, 5],
            confs: vec![1.0; 7],
            decs: vec![DecisionSource::Bypass; 7],
        };
        splice_atoms(&mut r, text, vec![atom]);
        assert_eq!(r.kana_text, "a（b） c");
        // スペースは span の閉じ括弧に帰属し、原文順とかな順が一致する
        assert_eq!(r.format_segmented(), "a/（/b/）/ /c");
        let mut prev = 0usize;
        for &s in &r.kana_to_src_index {
            assert!(s >= prev, "kana_to_src が非減少であること");
            prev = s;
        }
    }

    #[test]
    fn splice_aside_span_no_outer_boundary() {
        // オケ（オーケストラ）の団員 型。本文の語境界が無ければ span の右も詰まる。
        let text = "a（b）c";
        let (outer, spans) = extract_aside_spans(text);
        let mut r = make_result(&outer.text, "ac", &[0, 1]);
        remap_result_to_source(&mut r, text, &outer.byte_map);
        let sp = &spans[0];
        let atom = Atom {
            pos: sp.pos,
            kana: "（b）".to_string(),
            srcs: vec![1, 1, 1, 4, 5, 5, 5],
            confs: vec![1.0; 7],
            decs: vec![DecisionSource::Bypass; 7],
        };
        splice_atoms(&mut r, text, vec![atom]);
        assert_eq!(r.kana_text, "a（b）c");
    }

    #[test]
    fn config_builder_chains() {
        let config = PredictorConfig::new("fixture.mbm").with_numeric_confidence_threshold(0.4);

        assert_eq!(config.model_path(), Path::new("fixture.mbm"));
        assert!((config.numeric_confidence_threshold() - 0.4).abs() < 1e-6);
    }

    #[test]
    fn sigmoid_basics() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(10.0) > 0.99);
        assert!(sigmoid(-10.0) < 0.01);
    }

    #[test]
    fn unconstrained_argmax_matches_simple_scan() {
        // 1 要素ずつ比べる素直な実装（同点は後ろ）と、長さ・同点の位置を変えて突き合わせる。
        let simple = |scores: &[f32]| {
            scores
                .iter()
                .copied()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .unwrap()
        };
        let mut x = 12345u32;
        for len in (1..=50).chain([63, 64, 65, 127, 128, 129, 200, 1943]) {
            for _ in 0..50 {
                let scores: Vec<f32> = (0..len)
                    .map(|_| {
                        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                        // 値の種類を少なくして同点を起こす。負だけの列も混ざる。
                        ((x >> 16) % 7) as f32 - 6.5
                    })
                    .collect();
                assert_eq!(unconstrained_argmax(&scores), simple(&scores), "{scores:?}");
            }
        }
    }

    #[test]
    fn unconstrained_argmax_does_not_panic_on_nan() {
        assert_eq!(unconstrained_argmax(&[f32::NAN, 1.0, f32::NAN]), (1, 1.0));
        assert_eq!(unconstrained_argmax(&[f32::NAN; 9]).0, 8);
        assert_eq!(unconstrained_argmax(&[f32::NAN; 100]).0, 99);
    }

    #[test]
    fn constrained_argmax_picks_best_matching_class() {
        let scores = vec![1.0, 5.0, 3.0];
        let labels = vec!["カ".to_string(), "キ".to_string(), "ク".to_string()];
        // 「キ」と「ク」が辞書候補 → スコアが高い「キ」(index 1) を選ぶ
        let readings = vec!["キ".to_string(), "ク".to_string()];
        assert_eq!(
            constrained_argmax(&scores, &labels, &readings),
            Some((1, 5.0))
        );
    }

    #[test]
    fn constrained_argmax_returns_none_when_no_reading_matches() {
        let scores = vec![1.0, 5.0, 3.0];
        let labels = vec!["カ".to_string(), "キ".to_string(), "ク".to_string()];
        // 辞書の読みがモデルのどのクラスラベルとも一致しない
        let readings = vec!["ケ".to_string(), "コ".to_string()];
        assert_eq!(constrained_argmax(&scores, &labels, &readings), None);
    }

    #[test]
    fn read_argmax_falls_back_to_unconstrained_when_dict_readings_absent_from_model() {
        // fixture.mbm はクラス [カ, キ, ク] のみを持つ。
        // 辞書の読みがどれとも一致しない場合、read_argmax は
        // best_s=NEG_INFINITY のまま class 0 を返してはならず、
        // unconstrained_argmax と同じ結果にフォールバックすること。
        let dict_path = std::env::temp_dir().join(format!(
            "momors_test_single_char_dict_no_match_{}.tsv",
            std::process::id()
        ));
        // "漢" (U+6F22) の読みを、モデルに存在しない読みだけにする
        std::fs::write(&dict_path, "漢\tケ\tコ\n").unwrap();

        let config =
            PredictorConfig::new(fixture_model_path()).with_single_char_dict_path(&dict_path);
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("漢").unwrap();
        std::fs::remove_file(&dict_path).ok();
        // フォールバックが機能していれば、confidence は NEG_INFINITY 由来の
        // sigmoid(-inf)=0.0 ではなく、モデルの素の argmax に基づく値になる。
        assert!(result.confidences[0] > 0.0);
    }

    #[test]
    fn read_argmax_constrains_numeric_char_using_single_char_dict() {
        // fixture.mbm には算用数字向けの語彙 (char_s=1 等) が無いため、
        // 数字 "1" では BIAS 特徴量しか発火せず、制約なし argmax は
        // カ=0.6・キ=0.85・ク=0.0（intercept 込み）で常に「キ」になる。
        // 辞書で "1" の候補を「ク」だけに絞ったとき、CharType::Kanji だけでなく
        // CharType::Numeric でも同じ候補制約 argmax が効くことを確認する。
        let dict_path = std::env::temp_dir().join(format!(
            "momors_test_single_char_dict_numeric_{}.tsv",
            std::process::id()
        ));
        std::fs::write(&dict_path, "1\tク\n").unwrap();

        let config =
            PredictorConfig::new(fixture_model_path()).with_single_char_dict_path(&dict_path);
        let predictor: Predictor = Predictor::load(config).unwrap();
        std::fs::remove_file(&dict_path).ok();

        let source_seq = to_source_seq("1");
        let (name_flags, _) =
            crate::name_dict::compute_name_matches(&source_seq, predictor.model.name_dict());
        let all_keys = compute_source_features(&source_seq, &name_flags);
        let ids: Vec<u32> = all_keys[0]
            .iter()
            .filter_map(|k| predictor.model.vocab_find(k))
            .collect();

        let mut scratch = predictor.model.new_scratch();
        let mut scores = vec![0f32; predictor.model.n_classes() as usize];
        let (cls, _) = predictor.read_argmax(&source_seq[0], &ids, &mut scratch, &mut scores, None);
        assert_eq!(predictor.model.read_class(cls as u32), Some("ク"));
    }

    // --- マスの頭の は・へ（助詞と読まない） ---

    #[test]
    fn starts_word_at_line_start_and_after_space() {
        let seq = to_source_seq("はし");
        assert!(starts_word("", &seq, 0), "行頭");
        // か れ は へ た: へ は 3 番目のユニット
        let seq = to_source_seq("かれはへた");
        assert!(starts_word("カレワ ", &seq, 3), "推論したマスあけの後");
        assert!(starts_word("カレワ\u{3000}", &seq, 3), "原文の全角空白の後");
        assert!(!starts_word("カレワ", &seq, 3), "マスあけ無しなら語の途中");
    }

    #[test]
    fn starts_word_not_after_alpha_and_space() {
        // 英字の後は助詞の前でもあけることがあるので、空白があってもマスの頭としない
        let seq = to_source_seq("MOMOは");
        assert!(!starts_word("MOMO ", &seq, 4), "推論したマスあけ");
        let seq = to_source_seq("MOMO は");
        assert!(!starts_word("MOMO ", &seq, 5), "原文の空白");
        // 英字の後に付いた半角の記号も英字の語の一部
        let seq = to_source_seq("Inc. は");
        assert!(!starts_word("Inc. ", &seq, 5), "Inc. の後の原文の空白");
        let seq = to_source_seq("Inc.は");
        assert!(
            !starts_word("Inc. ", &seq, 4),
            "Inc. の後の推論したマスあけ"
        );
        // 全角の閉じ括弧は英字の語に含めない
        let seq = to_source_seq("（Apple） はし");
        assert!(starts_word("（Apple） ", &seq, 8));
        // 数字の後の空白はこれまでどおりマスの頭
        let seq = to_source_seq("3はし");
        assert!(starts_word("3 ", &seq, 1));
    }

    #[test]
    fn starts_word_after_open_bracket_and_punctuation() {
        for (text, kana, i) in [
            ("「はし」", "「", 1),
            ("それは、はじめて", "ソレワ、", 4),
            ("終わり。はじめ", "オワリ。", 4),
        ] {
            let seq = to_source_seq(text);
            assert!(starts_word(kana, &seq, i), "{text}");
        }
    }

    #[test]
    fn starts_word_not_after_close_bracket_or_halfwidth_stop() {
        // 閉じ括弧・半角の ! . の後には助詞が続く
        for (text, kana, i) in [
            ("「はし」は", "「ハシ」", 4),
            ("Yahoo!は", "Yahoo!", 6),
            ("Inc.は", "Inc.", 4),
            ("これは", "コレ", 2),
        ] {
            let seq = to_source_seq(text);
            assert!(!starts_word(kana, &seq, i), "{text}");
        }
    }

    #[test]
    fn latin_word_end_asks_boundary_before_japanese() {
        // 英字の語に付いた半角の . ! ? の後に、空白を挟まず日本語が続く
        for (text, i) in [
            ("Inc.は", 3),
            ("Yahoo!で", 5),
            ("What?と", 4),
            ("U.S.A.の", 5),
            ("vs.人間", 2),
            ("Wow...すごい", 5),
        ] {
            let seq = to_source_seq(text);
            assert!(ends_latin_word_before_japanese(&seq, i), "{text}");
        }
    }

    #[test]
    fn latin_word_end_does_not_ask_otherwise() {
        for (text, i) in [
            // 英字の語の内部・後ろが空白・行末
            ("e.g.", 1),
            ("U.S.A.", 1),
            ("Inc. は", 3),
            ("Inc.", 3),
            // 英字の語でない
            ("3.は", 1),
            ("すごい!は", 3),
            // 全角の文末記号・半角の , は対象外
            ("Yahoo！で", 5),
            ("A,は", 1),
        ] {
            let seq = to_source_seq(text);
            assert!(!ends_latin_word_before_japanese(&seq, i), "{text}");
        }
    }

    #[test]
    fn particle_reading_rejected_at_word_start() {
        let ha = &to_source_seq("は")[0];
        let he = &to_source_seq("へ")[0];
        assert!(is_valid_kana_prediction(ha, "ワ", "ハ", false));
        assert!(!is_valid_kana_prediction(ha, "ワ", "ハ", true));
        assert!(is_valid_kana_prediction(he, "エ", "ヘ", false));
        assert!(!is_valid_kana_prediction(he, "エ", "ヘ", true));
        // 原文どおりの読みはマスの頭でも通る
        assert!(is_valid_kana_prediction(ha, "ハ", "ハ", true));
        // 長音の う はマスの頭かどうかに関わらない
        let u = &to_source_seq("う")[0];
        assert!(is_valid_kana_prediction(u, "ー", "ウ", true));
    }

    #[test]
    fn is_small_kana_works() {
        // 小書きひらがな
        for c in "ぁぃぅぇぉっゃゅょゎ".chars() {
            assert!(is_small_kana(c as u32), "{c} should be small kana");
        }
        // 小書きカタカナ
        for c in "ァィゥェォッャュョヮ".chars() {
            assert!(is_small_kana(c as u32), "{c} should be small kana");
        }
        // 通常仮名は false
        for c in "あいうえおかきくけこアイウエオ".chars() {
            assert!(!is_small_kana(c as u32), "{c} should NOT be small kana");
        }
    }

    #[test]
    fn small_kana_to_kana_converts() {
        // ぁ (U+3041) → ァ (U+30A1)
        assert_eq!(small_kana_to_kana(0x3041), 0x30A1);
        // っ (U+3063) → ッ (U+30C3)
        assert_eq!(small_kana_to_kana(0x3063), 0x30C3);
        // ゎ (U+308E) → ヮ (U+30EE)
        assert_eq!(small_kana_to_kana(0x308E), 0x30EE);
        // 既にカタカナならそのまま
        assert_eq!(small_kana_to_kana(0x30A1), 0x30A1);
        // 範囲外もそのまま
        assert_eq!(small_kana_to_kana('A' as u32), 'A' as u32);
    }

    // --- 末尾の境界スペース削除 ---

    #[test]
    fn trim_drops_boundary_space_at_end() {
        // 境界スペース (src = 直前の内容文字) は、後ろに語が無いので落とす
        let mut r = make_result("あ", "ア ", &[0, 0]);
        trim_trailing_boundary_spaces(&mut r, "あ");
        assert_eq!(r.kana_text, "ア");
        // 3列が揃ったまま縮むこと (ずれると後段の逆引きが壊れる)
        assert_eq!(r.kana_to_src_index.len(), r.kana_text.len());
        assert_eq!(r.confidences.len(), r.kana_text.len());
    }

    #[test]
    fn trim_keeps_source_space_at_end() {
        // 原文の空白 (src = 自分自身) は書き手が書いた内容なので残す。
        // 消すとエディタの行末キャレット表示が消える。
        let mut r = make_result("あ ", "ア ", &[0, 3]);
        trim_trailing_boundary_spaces(&mut r, "あ ");
        assert_eq!(r.kana_text, "ア ");
    }

    #[test]
    fn trim_drops_boundary_space_before_source_space() {
        // 原文の空白より手前にある境界スペースも「次の語」が無いので落とす。
        // 行末の空白は原文が持つぶんちょうどに落ち着き、モデルの判断でぶれない。
        let mut r = make_result("あ ", "ア  ", &[0, 0, 3]);
        trim_trailing_boundary_spaces(&mut r, "あ ");
        assert_eq!(r.kana_text, "ア ");
        // 残った空白は原文由来のもの (src が自分自身を指す) そのもの
        assert_eq!(r.kana_to_src_index, vec![0, 0, 0, 3]);
    }

    #[test]
    fn trim_keeps_multiple_source_spaces() {
        let mut r = make_result("あ  ", "ア   ", &[0, 0, 3, 4]);
        trim_trailing_boundary_spaces(&mut r, "あ  ");
        assert_eq!(r.kana_text, "ア  ");
    }

    #[test]
    fn trim_keeps_non_ascii_source_space() {
        // 空白判定は char_type 基準なので 0x20 以外の原文空白でも、
        // その手前の境界スペースだけを落とせる
        for ws in ['\u{3000}', '\u{00A0}', '\t'] {
            let text = format!("あ{ws}");
            let kana = format!("ア {ws}");
            let mut r = make_result(&text, &kana, &[0, 0, 3]);
            trim_trailing_boundary_spaces(&mut r, &text);
            assert_eq!(r.kana_text, format!("ア{ws}"), "原文空白 {ws:?} が残ること");
        }
    }

    #[test]
    fn trim_keeps_boundary_space_in_the_middle() {
        // 後ろに語が続く境界スペースは分かち書きの判断そのものなので触らない
        let mut r = make_result("あい", "ア イ", &[0, 0, 3]);
        trim_trailing_boundary_spaces(&mut r, "あい");
        assert_eq!(r.kana_text, "ア イ");
    }

    #[test]
    fn trim_noop_without_trailing_space() {
        let mut r = make_result("あい", "アイ", &[0, 3]);
        trim_trailing_boundary_spaces(&mut r, "あい");
        assert_eq!(r.kana_text, "アイ");
    }

    // --- 確定済みの前方読み特徴量 (read_p*) ---

    /// `read_p1` を持つ最小のインメモリモデルで予測器を組む。
    ///
    /// クラス: `---` / `カン` / `ジ`。語彙: `char_s=字` → ジ、`char_s=漢` → カン、
    /// `read_p1=カン` → `---`（`char_s=字` より強い）。つまり「漢字」は
    /// 「漢→カン、字→前の読みがカンなので CONTINUE」＝「カン」になり、
    /// 「字」単独は「ジ」になる。
    fn predictor_with_read_prev() -> Predictor {
        use crate::vocab::{VocabBuilder, pack_key};
        // ラベルのバイト順（np.unique と同じ）: --- < オトトイ < カン < ジ
        let classes = ["---", "オトトイ", "カン", "ジ"];
        let cls_ototoi = 1u32;
        let cls_kan = 2u32;

        let mut b = VocabBuilder::new();
        b.begin_section(FeatureType::CharSelf, 3, crate::model::NO_CAT_COLUMN, 0)
            .unwrap();
        // 詰めたキーは昇順: 一 (U+4E00) < 字 (U+5B57) < 漢 (U+6F22)
        for ch in ['一', '字', '漢'] {
            b.push_key(pack_key(&FeatureKey::char_1(
                FeatureType::CharSelf,
                ch as u32,
            )))
            .unwrap();
        }
        b.begin_section(FeatureType::ReadPrev1, 2, crate::model::NO_CAT_COLUMN, 0)
            .unwrap();
        for cls in [cls_ototoi, cls_kan] {
            b.push_key(pack_key(&FeatureKey::char_1(FeatureType::ReadPrev1, cls)))
                .unwrap();
        }
        let vocab = b.finish(5).unwrap();

        let model = MomoModel {
            vocab,
            read_classes: classes.iter().map(|s| s.to_string()).collect(),
            read_scale: vec![0.01; 4],
            // 列 0 (一)→オトトイ=95（intercept 込みで score<0＝低自信度）、列 1 (字)→ジ=80、
            // 列 2 (漢)→カン=80、列 3/4 (read_p1=オトトイ / カン)→---=120
            csc_colptr: vec![0, 1, 2, 3, 4, 5],
            csc_rowind: vec![1, 3, 2, 0, 0],
            csc_data: vec![95, 80, 80, 120, 120],
            // 発火しないクラスが argmax に勝たないよう全体を負に寄せる。
            intercept_read: vec![-1.0; 4],
            // 境界は常に「区切らない」（intercept 負）。
            boundary: crate::boundary::Boundary::Linear {
                scale: 1.0,
                data: Vec::new(),
                intercept: [0.0, -1.0],
            },
            n_classes: 4,
            n_features: 5,
            ..MomoModel::default()
        };
        let class_order = build_class_order(model.read_classes());
        Predictor {
            config: PredictorConfig::new("<memory>"),
            model,
            single_char_dict: Vec::new(),
            custom_dict: crate::custom_dict::CustomDictIndex::new(),
            class_order,
            slot_reader: None,
        }
    }

    #[test]
    fn read_class_id_resolves_labels_regardless_of_file_order() {
        let p = predictor_with_read_prev();
        assert_eq!(p.read_class_id("---"), Some(0));
        assert_eq!(p.read_class_id("オトトイ"), Some(1));
        assert_eq!(p.read_class_id("カン"), Some(2));
        assert_eq!(p.read_class_id("ジ"), Some(3));
        assert_eq!(p.read_class_id("ナシ"), None);
        assert_eq!(p.read_class_id_cp('ジ' as u32), Some(3));
        assert_eq!(p.read_class_id_cp('漢' as u32), None);
    }

    #[test]
    fn read_prev_feature_turns_second_char_into_continue() {
        let p = predictor_with_read_prev();
        // 「字」単独: read_p1 は無い（先頭）ので char_s=字 → ジ。
        assert_eq!(p.predict("字").unwrap().kana_text(), "ジ");
        // 「漢字」: 漢→カン が確定した後、字は read_p1=カン で --- に倒れる。
        assert_eq!(p.predict("漢字").unwrap().kana_text(), "カン");
    }

    #[test]
    fn low_confidence_kanji_numeral_keeps_reading_when_next_is_continue() {
        let p = predictor_with_read_prev();
        // 「一」は JAPANESE_NUMERIC。モデルの読み（オトトイ）は低自信度なので従来は
        // 数字化（1）されていたが、仮確定したオトトイを read_p1 として見た「字」が
        // --- を返す＝複数文字ユニットの先頭なので、モデルの読みを信用する。
        assert_eq!(p.predict("一字").unwrap().kana_text(), "オトトイ");
        // 直後が無ければ従来どおり数字化する（このトイモデルは read_p1=オトトイ だけで
        // 次を --- に倒すので、直後がある否定例は実モデルの regression に委ねる）。
        assert_eq!(p.predict("一").unwrap().kana_text(), "1");
    }

    // --- 読みの別推論器（SlotReader） ---

    /// 文字ごとに決まったラベルを返す、テスト用の別推論器。
    struct FakeReader {
        labels: Vec<String>,
        /// (文字, ラベル番号, 確率)。同じ文字が複数あれば、その順で候補に並べる。
        table: Vec<(char, u32, f32)>,
        /// (文字, 確率)。行頭以外のその文字の直前の切れ目に、マスあけの確率を付ける。
        split_before: Vec<(char, f32)>,
    }

    impl SlotReader for FakeReader {
        fn labels(&self) -> &[String] {
            &self.labels
        }

        fn read_line(&self, text: &str) -> std::result::Result<crate::LineScores, String> {
            let slots = text
                .char_indices()
                .filter_map(|(b, ch)| {
                    let candidates: Vec<(u32, f32)> = self
                        .table
                        .iter()
                        .filter(|(c, _, _)| *c == ch)
                        .map(|&(_, l, p)| (l, p))
                        .collect();
                    (!candidates.is_empty()).then_some(crate::SlotScores {
                        byte_pos: b,
                        candidates,
                    })
                })
                .collect();
            let splits = text
                .char_indices()
                .skip(1)
                .filter_map(|(b, ch)| {
                    let &(_, prob) = self.split_before.iter().find(|(c, _)| *c == ch)?;
                    Some(crate::SplitScore { byte_pos: b, prob })
                })
                .collect();
            Ok(crate::LineScores { slots, splits })
        }
    }

    /// 切れ目の確率も付ける別推論器。
    fn fake_reader_with_splits(
        table: &[(char, &str, f32)],
        split_before: &[(char, f32)],
    ) -> Box<FakeReader> {
        let mut r = fake_reader(table);
        r.split_before = split_before.to_vec();
        r
    }

    fn fake_reader(table: &[(char, &str, f32)]) -> Box<FakeReader> {
        let mut labels: Vec<String> = Vec::new();
        let table = table
            .iter()
            .map(|&(ch, label, p)| {
                let idx = labels.iter().position(|l| l == label).unwrap_or_else(|| {
                    labels.push(label.to_string());
                    labels.len() - 1
                });
                (ch, idx as u32, p)
            })
            .collect();
        Box::new(FakeReader {
            labels,
            table,
            split_before: Vec::new(),
        })
    }

    #[test]
    fn slot_reader_overrides_kanji_reading() {
        let mut p = predictor_with_read_prev();
        // LR では「字」→ジ。別推論器がカンを付ければカンになり、根拠は BERT。
        let unknown = p.set_slot_reader(fake_reader(&[('字', "カン", 0.9)]));
        assert!(unknown.is_empty());
        let r = p.predict("字").unwrap();
        assert_eq!(r.kana_text(), "カン");
        assert!(
            r.decision_sources()
                .iter()
                .all(|&d| d == DecisionSource::Bert)
        );
        assert!((r.confidences()[0] - 0.9).abs() < 1e-6);
    }

    #[test]
    fn slot_reader_reading_feeds_read_prev_of_following_lr_char() {
        let mut p = predictor_with_read_prev();
        // 漢 だけ別推論器（カン）。字 は LR で、read_p1=カン を見て --- に倒れる。
        p.set_slot_reader(fake_reader(&[('漢', "カン", 0.8)]));
        assert_eq!(p.predict("漢字").unwrap().kana_text(), "カン");
    }

    #[test]
    fn slot_reader_skips_labels_unknown_to_the_model() {
        let mut p = predictor_with_read_prev();
        // 1 位のラベル（ナシ）はモデルのクラスに無いので落ち、2 位のカンが選ばれる。
        let unknown = p.set_slot_reader(fake_reader(&[('字', "ナシ", 0.7), ('字', "カン", 0.2)]));
        assert_eq!(unknown, vec!["ナシ".to_string()]);
        assert_eq!(p.predict("字").unwrap().kana_text(), "カン");
    }

    #[test]
    fn slot_reader_positions_follow_aside_brackets() {
        let mut p = predictor_with_read_prev();
        assert_eq!(p.predict("漢（字）").unwrap().kana_text(), "カン（ジ）");
        // 注釈の中身は本文から抜いて別に推論するが、別推論器の候補は行全体の座標で
        // 付くので、中身の 字 にも届く。
        p.set_slot_reader(fake_reader(&[('字', "カン", 0.9)]));
        assert_eq!(p.predict("漢（字）").unwrap().kana_text(), "カン（カン）");
        // 注釈の後ろの本文（行の座標とずれる位置）にも届く。
        assert_eq!(
            p.predict("漢（漢）字").unwrap().kana_text(),
            p.predict("漢（漢）").unwrap().kana_text().to_owned() + "カン"
        );
    }

    #[test]
    fn slot_reader_splits_replace_boundary_model() {
        let mut p = predictor_with_read_prev();
        // このトイモデルの境界モデルは常に「区切らない」。
        assert_eq!(p.predict("字字").unwrap().kana_text(), "ジジ");
        p.set_slot_reader(fake_reader_with_splits(&[], &[('字', 0.9)]));
        assert_eq!(p.predict("字字").unwrap().kana_text(), "ジ ジ");
        // 確率が閾値未満なら区切らない。
        p.set_slot_reader(fake_reader_with_splits(&[], &[('字', 0.3)]));
        assert_eq!(p.predict("字字").unwrap().kana_text(), "ジジ");
    }

    #[test]
    fn slot_reader_splits_keep_alnum_run_guard() {
        let mut p = predictor_with_read_prev();
        // 英数字ランの内部は、推論器の確率が高くても割らない。
        p.set_slot_reader(fake_reader_with_splits(&[], &[('B', 0.9), ('3', 0.9)]));
        assert_eq!(p.predict("AB3").unwrap().kana_text(), "AB3");
    }

    #[test]
    fn slot_reader_splits_follow_aside_brackets() {
        let mut p = predictor_with_read_prev();
        // 注釈を抜いた本文「字字」の切れ目は、行では「）」と後ろの「字」の間に当たる。
        p.set_slot_reader(fake_reader_with_splits(&[], &[('字', 0.9)]));
        assert_eq!(p.predict("字（字）字").unwrap().kana_text(), "ジ（ジ） ジ");
        // 「（」の直前の切れ目（注釈は前の語に食いつく）の確率は、本文の切れ目には使わない。
        p.set_slot_reader(fake_reader_with_splits(&[], &[('（', 0.9)]));
        assert_eq!(p.predict("字（字）字").unwrap().kana_text(), "ジ（ジ）ジ");
    }

    /// かなの中の、マスあけの空白（原文に無い空白）の (自信度, 決定根拠) を並べる。
    fn split_spaces(r: &PredictionResult) -> Vec<(f32, DecisionSource)> {
        r.kana_text()
            .char_indices()
            .filter(|&(_, ch)| ch == ' ')
            .map(|(b, _)| (r.confidences()[b], r.decision_sources()[b]))
            .collect()
    }

    #[test]
    fn split_space_carries_split_probability() {
        let mut p = predictor_with_read_prev();
        let reading_conf = p.predict("字字").unwrap().confidences()[0];
        p.set_slot_reader(fake_reader_with_splits(&[], &[('字', 0.75)]));
        let r = p.predict("字字").unwrap();
        assert_eq!(r.kana_text(), "ジ ジ");
        // 空白の自信度はマスあけの確率・根拠は確率を出した BERT。
        assert_eq!(split_spaces(&r), vec![(0.75, DecisionSource::Bert)]);
        // 読みの自信度は変わらない。
        assert_eq!(r.confidences()[0], reading_conf);
    }

    #[test]
    fn split_space_probability_survives_aside_splice() {
        let mut p = predictor_with_read_prev();
        // 注釈を差し込み直すときも、空白の確率と根拠を引き継ぐ。
        p.set_slot_reader(fake_reader_with_splits(&[], &[('字', 0.75)]));
        let r = p.predict("字（字）字").unwrap();
        assert_eq!(r.kana_text(), "ジ（ジ） ジ");
        assert_eq!(split_spaces(&r), vec![(0.75, DecisionSource::Bert)]);
    }

    #[test]
    fn trace_shows_split_apart_from_reading() {
        let mut p = predictor_with_read_prev();
        p.set_slot_reader(fake_reader_with_splits(&[], &[('字', 0.75)]));
        let pred = p.predict("字字").unwrap();
        let t = p.trace("字字", 0).unwrap();
        // 1 文字目の行は読みだけ。マスあけは split に分ける。
        assert_eq!(t.rows[0].kana, "ジ");
        assert_eq!(t.rows[0].confidence, Some(pred.confidences()[0]));
        assert_eq!(t.rows[0].decision, Some(pred.decision_sources()[0]));
        let split = t.rows[0].split.expect("1 文字目の後ろにマスあけ");
        assert_eq!(split.decision, DecisionSource::Bert);
        assert_eq!(split.confidence, 0.75);
        // 行末にはマスあけが無い。
        assert!(t.rows[1].split.is_none());
    }

    #[test]
    fn read_prev_feature_is_silent_after_unknown_reading() {
        let p = predictor_with_read_prev();
        // 「字字」: 1 文字目はジ（クラスあり）だが read_p1=ジ は語彙に無いので沈黙し、
        // 2 文字目も生文字特徴量だけでジ。読みが伝播しないことの確認。
        assert_eq!(p.predict("字字").unwrap().kana_text(), "ジジ");
        // 記号を挟むと決定読みは `_`（クラスに無い→None）で、read_p1 は出ない。
        assert_eq!(p.predict("漢、字").unwrap().kana_text(), "カン、ジ");
    }

    #[test]
    fn read_prev_feature_name_roundtrip_via_predictor() {
        let p = predictor_with_read_prev();
        let key = FeatureKey::char_1(FeatureType::ReadPrev1, 2);
        assert_eq!(p.feature_name(&key), "read_p1=カン");
        assert_eq!(p.parse_feature_name("read_p1=カン"), Some(key));
        assert_eq!(p.parse_feature_name("read_p1=#2"), Some(key));
        assert_eq!(p.parse_feature_name("read_p1=ナシ"), None);
        assert_eq!(p.parse_feature_name("read_p9=カン"), None);
        // 語彙にある特徴量の重みが引ける（momo-inspect label 用）。
        let w = p.feature_label_weights("read_p1=カン");
        assert_eq!(w.first().map(|(l, _)| l.as_str()), Some("---"));
        // 通常の特徴量名は従来どおり。
        assert_eq!(
            p.feature_name(&FeatureKey::char_1(FeatureType::CharSelf, '漢' as u32)),
            "char_s=漢"
        );
    }

    #[test]
    fn explain_shows_read_prev_contribution_with_label_name() {
        let p = predictor_with_read_prev();
        // 字 は UTF-8 バイト位置 3（漢 が 3 バイト）。診断経路も左から順に確定読みを
        // 持ち回るので、字 の採用クラス（---）への寄与に read_p1=カン が現れる。
        let explain = p.explain_by_source_byte("漢字", 5);
        let contribs = &explain[&3];
        assert!(
            contribs.iter().any(|c| c.feature == "read_p1=カン"),
            "{contribs:?}"
        );
        // 先頭の 漢 には前方読みが無い。
        assert!(!explain[&0].iter().any(|c| c.feature.starts_with("read_p")));
    }

    // --- predict() の動作確認テスト (テスト用モデルで) ---

    fn fixture_model_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/fixture.mbm")
    }

    /// `fixture_model_path()` の量子化前 (`.mbmf`) 版。
    /// `gen_fixture_mbmf.py` が `int8_val * scale` を機械的に導出しているため、
    /// `fixture.mbm` と厳密に同じ重みを持つ。
    fn fixture_model_path_float() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/fixture.mbmf")
    }

    #[test]
    fn predict_empty_string() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).expect("fixture.mbm が読めること");

        let result = predictor.predict("").unwrap();
        assert_eq!(result.source_text(), "");
        assert_eq!(result.kana_text(), "");
        assert!(result.confidences().is_empty());
    }

    #[test]
    fn predict_bypass_symbol() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("、").unwrap();
        assert_eq!(result.kana_text(), "、");
        assert!(result.confidences().iter().all(|&c| (c - 1.0).abs() < 1e-6));
        assert_eq!(result.source_to_kana().len(), "、".len());
    }

    #[test]
    fn predict_alpha_reading_passthrough() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // 英字の読みは素通し（原文のまま）。直後のマスあけは境界モデルに委ねるが、
        // fixture モデルは "abc" 内で割らないのでスペースは出ない。読み素通しの
        // アサートはスペースを除いて確認する（境界はモデル依存なので固定しない）。
        let result = predictor.predict("abc").unwrap();
        assert_eq!(result.kana_text().replace(' ', ""), "abc");
    }

    #[test]
    fn predict_alnum_run_not_split_internally() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // 日本語に混ざった ASCII/欧文の連続は原文どおり1トークンとして保ち、内部は
        // 境界モデルが何を出しても割らない（構造ガード）。連結記号・演算子（- . / _
        // = & # + @ :）も欧文文字（é ñ ü）も含む。末尾に非トークン文字が無いので、
        // 正しく動けばスペースは1つも出ない。
        for code in [
            "AB345",
            "IPv6",
            "50Hz",
            "CRISPR-Cas9",
            "COVID-19",
            "3.14",
            "TCP/IP",
            "foo_bar",
            "test=hogehoge",
            "File&&text==true",
            "user@host.com",
            "C++",
            "café",
            "naïve",
        ] {
            let out = predictor.predict(code).unwrap();
            assert!(
                !out.kana_text().contains(' '),
                "英数字トークン内部を割ってはいけない: {code} -> {}",
                out.kana_text()
            );
        }
    }

    #[test]
    fn predict_sentence_period_not_treated_as_token_internal() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // 文末ピリオドは英数字に挟まれていないので、トークン内連結記号として
        // 扱わない（`abc. 次` の `.` は 3.14 の `.` とは別物）。ここでは
        // クラッシュせず素通しされること・ピリオドが保持されることだけ確認する。
        let out = predictor.predict("abc.").unwrap();
        assert!(out.kana_text().contains('.'), "文末ピリオドは保持される");
    }

    #[test]
    fn predict_mixed_bypass() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("a、b").unwrap();
        assert_eq!(result.kana_text(), "a、b");
    }

    #[test]
    fn predict_keeps_original_source_text_for_compat_ideographs() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // ⺟ (U+2E9F, CJK部首補助) は内部で「母」(U+6BCD) に畳み込んで推論するが、
        // 結果の source_text とインデックスは原文（入力そのまま）基準で返す。
        let result = predictor.predict("⺟").unwrap();
        assert_eq!(result.source_text(), "⺟");
        assert_eq!(result.source_to_kana().len(), "⺟".len());
    }

    #[test]
    fn predict_expands_latin_ligature() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // ﬃ (U+FB03) は "ffi" に展開され ALPHA としてバイパスされる。
        // source_text とインデックスは原文基準。
        let src = "o\u{FB03}ce";
        let result = predictor.predict(src).unwrap();
        assert_eq!(result.source_text(), src);
        assert_eq!(
            result.kana_text().replace(' ', ""),
            "office",
            "リガチャが展開されて仮名（バイパス）に現れること"
        );
        assert_eq!(result.source_to_kana().len(), src.len());

        // ﬃ（原文バイト1〜3）に展開後の f/f/i すべてが対応する
        let ligature_kana: Vec<char> = result.source_to_kana()[1]
            .iter()
            .map(|&kb| result.kana_text()[kb..].chars().next().unwrap())
            .filter(|&c| c != ' ')
            .collect();
        assert_eq!(ligature_kana, vec!['f', 'f', 'i']);

        // kana_to_src_index はすべて原文の有効な文字境界を指す
        for &src_byte in result.kana_to_source() {
            assert!(src.is_char_boundary(src_byte));
        }
    }

    #[test]
    fn predict_source_to_kana_indices() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("a").unwrap();
        assert_eq!(result.kana_to_source(), &[0usize]);
        assert_eq!(result.source_to_kana()[0], vec![0usize]);
    }

    #[test]
    fn predict_does_not_crash_on_complex_input() {
        // fixture.mbm では意味のあるカナは出ないが、ロジックが落ちないことを確認
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // 小書き仮名、々、漢数字、句読点 - 全ロジックパスを通す
        let inputs = ["きょう", "学校々", "三百二十一円。", "abc、漢字!"];
        for text in &inputs {
            let _ = predictor.predict(text).expect("crash しないこと");
        }
    }

    #[test]
    fn predict_with_brackets_uses_feature_view_without_crashing_on_old_model() {
        // fixture.mbm は圧縮アイデンティティ・トークン（bracket.rs参照）の
        // 語彙を持たない旧モデルだが、特徴量専用ビューの構築・フィルタ・
        // lookup_feature_ids への受け渡しが、未知語彙（OOV）を無視するだけで
        // クラッシュしないことを確認する（後方互換）。読みは常にbypassなので
        // Inline括弧の字形はそのまま出力される。境界（マスあけ）は括弧自身の
        // 位置でも境界モデルに問い合わせるようになったが、旧モデルはこの特徴量
        // キーを知らずOOV＝スコア寄与ゼロになるため、bias頼みの既定判定になる
        // （このfixtureではたまたま非分割のまま、という程度の弱い保証）。
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // Inline（開き括弧の直後）
        let inline = predictor.predict("a「b」c").expect("crash しないこと");
        assert_eq!(inline.kana_text(), "a「b」c");

        // Aside（span丸ごと）
        let aside = predictor
            .predict("週末（３連休）カラオケ")
            .expect("crash しないこと");
        assert!(!aside.kana_text().is_empty());

        // 入れ子・複数括弧
        let nested = predictor
            .predict("オケ（オーケストラ）の「団員」募集")
            .expect("crash しないこと");
        assert!(!nested.kana_text().is_empty());
    }

    #[test]
    fn quantized_and_float_predictors_agree_on_fixture() {
        // fixture.mbm (量子化) と fixture.mbmf (量子化前) は
        // gen_fixture_mbmf.py が int8_val * scale を機械的に導出しているため
        // 厳密に同じ重みを持つ。よって predict() の結果も完全一致するはず
        // （WeightModel トレイトによる一般化が量子化パスの挙動を変えていないことの
        // クロスチェック）。
        let config = PredictorConfig::new(fixture_model_path());
        let quantized: Predictor = Predictor::load(config).unwrap();

        let float_config = PredictorConfig::new(fixture_model_path_float());
        let float_predictor: crate::FloatPredictor =
            crate::FloatPredictor::load(float_config).unwrap();

        assert_eq!(quantized.n_classes(), float_predictor.n_classes());
        assert_eq!(quantized.n_features(), float_predictor.n_features());

        let inputs = ["きょう", "学校々", "三百二十一円。", "abc、漢字!", "漢字"];
        for text in &inputs {
            let q = quantized.predict(text).unwrap();
            let f = float_predictor.predict(text).unwrap();
            assert_eq!(q.kana_text(), f.kana_text(), "text={text}");
        }
    }

    // ============================================================
    // get_source_segments / format_source_segmented / format_segmented
    // ============================================================

    #[test]
    fn get_source_segments_no_boundary() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // ASCII バイパスのみ → 境界スペースなし → 全体が 1 セグメント
        let result = predictor.predict("abc").unwrap();
        assert_eq!(result.get_source_segments(), vec!["abc"]);
    }

    #[test]
    fn get_source_segments_empty() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("").unwrap();
        assert!(result.get_source_segments().is_empty());
    }

    #[test]
    fn format_source_segmented_no_boundary() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("abc").unwrap();
        assert_eq!(result.format_source_segmented(), "abc");
    }

    #[test]
    fn format_segmented_ascii() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // ASCII バイパス: 各文字が 1:1 でかなに対応
        let result = predictor.predict("abc").unwrap();
        assert_eq!(result.format_segmented(), "a/b/c");
    }

    #[test]
    fn format_segmented_symbol() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("、").unwrap();
        assert_eq!(result.format_segmented(), "、");
    }

    // ============================================================
    // kana_to_source_char / source_to_kana_char
    // ============================================================

    #[test]
    fn kana_to_source_char_ascii() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("abc").unwrap();
        // a→0, b→1, c→2 のコードポイントインデックス
        assert_eq!(result.kana_to_source_char(), vec![0, 1, 2]);
    }

    #[test]
    fn source_to_kana_char_ascii() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("abc").unwrap();
        // 原文 a(0)→かな 0, b(1)→1, c(2)→2
        assert_eq!(
            result.source_to_kana_char(),
            vec![vec![0], vec![1], vec![2]]
        );
    }

    #[test]
    fn kana_to_source_char_and_source_to_kana_char_roundtrip() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // 記号 (マルチバイト) でも整合性が取れること
        let result = predictor.predict("a、b").unwrap();
        let k2s = result.kana_to_source_char();
        let s2k = result.source_to_kana_char();

        // k2s の長さ = かな文字数 (コードポイント数)
        assert_eq!(k2s.len(), result.kana_text().chars().count());
        // s2k の長さ = 原文文字数
        assert_eq!(s2k.len(), result.source_text().chars().count());

        // 往復整合性: s2k[s][j] = i ならば k2s[i] = s
        for (s, kana_positions) in s2k.iter().enumerate() {
            for &kana_char_idx in kana_positions {
                assert_eq!(k2s[kana_char_idx], s);
            }
        }
    }

    // ============================================================
    // source_to_braille_char
    // ============================================================

    #[test]
    fn source_to_braille_char_one_to_one() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // ASCII バイパス: a→kana[0], b→kana[1], c→kana[2]
        // kana_to_braille が 1:1 のとき、source_to_braille も 1:1 になる
        let result = predictor.predict("abc").unwrap();
        let kana_to_braille = vec![0usize, 1, 2];
        let s2b = result.source_to_braille_char(&kana_to_braille);

        assert_eq!(s2b.len(), 3);
        assert_eq!(s2b[0], vec![0]);
        assert_eq!(s2b[1], vec![1]);
        assert_eq!(s2b[2], vec![2]);
    }

    #[test]
    fn source_to_braille_char_dedup_compound() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // ASCII バイパス: a→kana[0], b→kana[1]
        // kana[0] と kana[1] が同じ点字位置 (複合音を模倣) → dedup されること
        let result = predictor.predict("ab").unwrap();
        let kana_to_braille = vec![0usize, 0]; // 両方とも点字位置 0
        let s2b = result.source_to_braille_char(&kana_to_braille);

        assert_eq!(s2b.len(), 2);
        assert_eq!(s2b[0], vec![0]);
        assert_eq!(s2b[1], vec![0]);
    }

    #[test]
    fn source_to_braille_char_empty() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("").unwrap();
        let s2b = result.source_to_braille_char(&[]);
        assert!(s2b.is_empty());
    }

    // ============================================================
    // braille_char_to_source
    // ============================================================

    #[test]
    fn braille_char_to_source_empty() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("").unwrap();
        assert!(result.braille_char_to_source(&[], 0).is_empty());
    }

    #[test]
    fn braille_char_to_source_one_to_one() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // ASCII バイパス: a→kana[0]→braille[0], b→kana[1]→braille[1], c→kana[2]→braille[2]
        let result = predictor.predict("abc").unwrap();
        let b2s = result.braille_char_to_source(&[0, 1, 2], 3);
        assert_eq!(b2s, vec![0, 1, 2]);
    }

    #[test]
    fn braille_char_to_source_with_flag_cells() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // フラグセルを模倣: kana[0](a→src0) が braille [0,2) を占有（フラグ込み）
        //                   kana[1](b→src1) が braille [2,4) を占有
        let result = predictor.predict("ab").unwrap();
        let b2s = result.braille_char_to_source(&[0, 2], 4);
        assert_eq!(b2s, vec![0, 0, 1, 1]);
    }

    #[test]
    fn braille_char_to_source_compound() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // 複合音を模倣: kana[0](a→src0) と kana[1](b→src1) が同じ braille pos 0 を指す。
        // 先書き優先なので pos 0 は先頭のかな kana[0](a→src0) に帰属する。
        // (実際の キャ では kana[0]=キ と kana[1]=ャ が同一 src を指すためどちらでも同じ。
        //  半角合成 ｷﾞ→ギ のように基字と濁点が別原文のときは先頭=基字が正しい)
        let result = predictor.predict("abc").unwrap();
        let b2s = result.braille_char_to_source(&[0, 0, 2], 3);
        // pos 0   → kana[0](a) → src 0（先書き優先）
        // pos 1   → 穴 → 直前(src 0)を繰り越し
        // pos 2   → kana[2](c) → src 2
        assert_eq!(b2s, vec![0, 0, 2]);
    }

    #[test]
    fn braille_char_to_source_roundtrip_consistency() {
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        // source_to_braille_char と braille_char_to_source の整合性:
        // s2b[s] に bi が含まれるなら b2s[bi] == s でなければならない
        let result = predictor.predict("abc").unwrap();
        let kana_to_braille = vec![0usize, 1, 2];
        let s2b = result.source_to_braille_char(&kana_to_braille);
        let b2s = result.braille_char_to_source(&kana_to_braille, 3);

        for (s, braille_positions) in s2b.iter().enumerate() {
            for &bi in braille_positions {
                assert_eq!(b2s[bi], s, "b2s[{bi}] should be {s}");
            }
        }
    }

    #[test]
    fn braille_char_to_source_halfwidth_voiced() {
        // 半角合成の回帰: 「ｶｷﾞ」は予測器を素通りして kana_text="ｶｷﾞ"(3文字)、
        // japanese_translator が ｷﾞ→ギ を合成し kana_to_braille=[0,1,1]・点字3セル(⠡⠐⠣)。
        // 旧・範囲方式では基字 ｷ が空範囲で取りこぼされ b2s=[0,2,2]（⠐⠣→ﾞ）になっていた。
        let config = PredictorConfig::new(fixture_model_path());
        let predictor: Predictor = Predictor::load(config).unwrap();

        let result = predictor.predict("ｶｷﾞ").unwrap();
        assert_eq!(result.kana_text(), "ｶｷﾞ");
        assert_eq!(result.kana_to_source_char(), vec![0, 1, 2]);

        let kana_to_braille = vec![0usize, 1, 1];
        let b2s = result.braille_char_to_source(&kana_to_braille, 3);
        // ⠡→ｶ(0)、⠐→ｷ(1)、⠣→ｷ(1)。ﾞ に潰れず先頭=基字 ｷ に帰属する。
        assert_eq!(b2s, vec![0, 1, 1]);

        // 順方向。ｷ と ﾞ は合成でどちらも ⠐(セル1) を指す。
        let s2b = result.source_to_braille_char(&kana_to_braille);
        assert_eq!(s2b, vec![vec![0], vec![1], vec![1]]);

        // 基字 ｷ は順逆で整合する（逆引きで消えない）のが今回の修正点。
        // 濁点 ﾞ は ｷ と同じセルに潰れるため、逆引きは先頭の ｷ を採る（往復はしない）。
        assert_eq!(b2s[s2b[1][0]], 1, "ｷ(src1) は往復整合する");
    }
}
