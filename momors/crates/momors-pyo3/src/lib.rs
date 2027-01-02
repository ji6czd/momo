use momors_braille::{
    BrailleResult as RustBrailleResult, BrailleTranslator as RustBrailleTranslator,
    EnglishTranslator, JapaneseTranslator, Language, detect_language,
};
use momors_core::{
    PredictionResult as RustPredictionResult, Predictor as RustPredictor, PredictorConfig,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyType;

// ============================================================
// PredictionResult
// ============================================================

/// 予測結果。`Predictor.predict()` の戻り値。
#[pyclass(get_all)]
struct PredictionResult {
    /// 入力文字列（原文）
    source: String,
    /// 変換後のカナ文字列
    kana: String,
    /// 各カナ文字の自信度（0.0〜1.0）。マスあけの空白は、そこでマスをあける確率（0.5 以上）
    confidences: Vec<f32>,
    /// 各カナ文字の決定根拠（`LR`・`BERT`・`FALLBACK_NUM` など）。
    /// マスあけの空白は、確率を出したもの（`BERT` か境界モデルの `LR`）
    decisions: Vec<String>,
    /// 分かち書きされたカナ（`ワガハイ/ワ/ネコ/デ/アル` 形式）
    segmented: String,
    /// 分かち書きされた原文（`吾輩/は/猫/で/ある` 形式）
    source_segmented: String,
    /// かな文字インデックス → 原文文字インデックス
    kana_to_source: Vec<usize>,
    /// 原文文字インデックス → かな文字インデックスのリスト
    source_to_kana: Vec<Vec<usize>>,
}

impl PredictionResult {
    fn from_rust(r: RustPredictionResult) -> Self {
        let kana_to_source = r.kana_to_source_char();
        let source_to_kana = r.source_to_kana_char();
        let segmented = r.format_segmented();
        let source_segmented = r.format_source_segmented();
        let confidences: Vec<f32> = r
            .kana_text()
            .char_indices()
            .map(|(b, _)| r.confidences()[b])
            .collect();
        let decisions: Vec<String> = r
            .kana_text()
            .char_indices()
            .map(|(b, _)| r.decision_sources()[b].as_str().to_string())
            .collect();
        Self {
            source: r.source_text().to_string(),
            kana: r.kana_text().to_string(),
            confidences,
            decisions,
            segmented,
            source_segmented,
            kana_to_source,
            source_to_kana,
        }
    }
}

#[pymethods]
impl PredictionResult {
    fn __repr__(&self) -> String {
        format!(
            "PredictionResult(source={:?}, kana={:?})",
            self.source, self.kana
        )
    }
}

// ============================================================
// Predictor
// ============================================================

/// 差し込んだ BERT 推論器の様子。
#[derive(Default)]
struct AttachedBert {
    /// BERT のラベルのうち、読みモデルのクラスに無くて使えないもの。
    unknown_labels: Vec<String>,
    /// マスあけも BERT で決めるか（モデルが境界の出力を持ち、`bert_boundary` が真）。
    boundary: bool,
}

/// BERT 読みモードの推論器を読み込んで予測器に差し込む。
#[cfg(feature = "bert")]
fn attach_bert(
    predictor: &mut RustPredictor,
    dir: &str,
    f32_model: bool,
    threads: usize,
    boundary: bool,
) -> PyResult<AttachedBert> {
    let options = momors_bert::BertOptions {
        int8: !f32_model,
        threads,
        boundary,
    };
    let reader = momors_bert::BertReader::load(dir, &options)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let boundary = reader.has_boundary();
    Ok(AttachedBert {
        unknown_labels: predictor.set_slot_reader(Box::new(reader)),
        boundary,
    })
}

#[cfg(not(feature = "bert"))]
fn attach_bert(
    _: &mut RustPredictor,
    _: &str,
    _: bool,
    _: usize,
    _: bool,
) -> PyResult<AttachedBert> {
    Err(PyRuntimeError::new_err(
        "この momors_py は BERT 読みモードなしでビルドされている（feature `bert`）",
    ))
}

/// 日本語テキスト → カナ変換器。
///
/// ```python
/// import momors_py
/// p = momors_py.Predictor("braille_basic_large.mbm")
/// r = p.predict("吾輩は猫である")
/// print(r.kana)           # カタカナ読み
/// print(r.source_segmented)  # 分かち書き原文
/// ```
#[pyclass]
struct Predictor {
    inner: RustPredictor,
    /// 差し込んだ BERT 推論器の様子（BERT なしなら既定値）。
    bert: AttachedBert,
}

#[pymethods]
impl Predictor {
    /// モデルファイルを読み込んで予測器を作成する。
    ///
    /// Args:
    ///     model_path: `.mbm` モデルファイルのパス
    ///     single_char_dict: 単一文字辞書 TSV のパス（省略可）
    ///     custom_dict: カスタム辞書（フレーズ辞書）TSV のパス（省略可）
    ///     numeric_threshold: 数字ルールベース変換を発動させる自信度の上限（デフォルト 0.5）
    ///     bert: BERT 読みモードのモデルディレクトリ（`export_onnx` の出力、省略可）。
    ///         feature `bert` 付きでビルドした wheel だけが受け付ける
    ///     bert_f32: BERT を float32 版で動かす（既定は int8 版）
    ///     bert_threads: BERT の演算スレッド数（0 は ONNX Runtime の既定）
    ///     bert_boundary: 境界も学習した BERT モデルなら、マスあけも BERT で決める
    ///         （偽なら BERT は読みだけに使い、マスあけは境界モデルで決める）
    #[new]
    #[pyo3(signature = (
        model_path,
        *,
        single_char_dict=None,
        custom_dict=None,
        numeric_threshold=0.5,
        bert=None,
        bert_f32=false,
        bert_threads=0,
        bert_boundary=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model_path: &str,
        single_char_dict: Option<&str>,
        custom_dict: Option<&str>,
        numeric_threshold: f32,
        bert: Option<&str>,
        bert_f32: bool,
        bert_threads: usize,
        bert_boundary: bool,
    ) -> PyResult<Self> {
        let mut config =
            PredictorConfig::new(model_path).with_numeric_confidence_threshold(numeric_threshold);
        if let Some(path) = single_char_dict {
            config = config.with_single_char_dict_path(path);
        }
        if let Some(path) = custom_dict {
            config = config.with_custom_dict_path(path);
        }
        #[cfg_attr(not(feature = "bert"), allow(unused_mut))]
        let mut inner =
            RustPredictor::load(config).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let bert = match bert {
            Some(dir) => attach_bert(&mut inner, dir, bert_f32, bert_threads, bert_boundary)?,
            None => AttachedBert::default(),
        };
        Ok(Self { inner, bert })
    }

    /// BERT のラベルのうち、読みモデルのクラスに無くて使えないもの。
    #[getter]
    fn bert_unknown_labels(&self) -> Vec<String> {
        self.bert.unknown_labels.clone()
    }

    /// BERT 読みモードが有効か。
    #[getter]
    fn has_bert(&self) -> bool {
        self.inner.has_slot_reader()
    }

    /// マスあけも BERT で決めているか。モデルが境界も学習していて
    /// （`step9_finetune --boundary`）、`bert_boundary` が真のときだけ真。
    /// 偽ならマスあけは境界モデルで決まる（BERT なしのときも偽）。
    #[getter]
    fn has_bert_boundary(&self) -> bool {
        self.bert.boundary
    }

    /// テキストをカナに変換する。
    fn predict(&self, text: &str) -> PyResult<PredictionResult> {
        let result = self
            .inner
            .predict(text)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PredictionResult::from_rust(result))
    }

    /// 同梱モデルから予測器を作成する。
    ///
    /// Args:
    ///     model: 同梱モデルの名前（"medium" / "large"、`momo --model` と同じ）。
    ///         デフォルトは "large"。medium は large の読みの重みを枝刈りした小さい版、large は w7（標準）。
    ///     single_char_dict: 単一文字辞書 TSV のパス（省略可）
    ///     custom_dict: カスタム辞書（フレーズ辞書）TSV のパス（省略可）
    ///     numeric_threshold: 数字ルールベース変換を発動させる自信度の上限
    #[classmethod]
    #[pyo3(signature = (model="large", *, single_char_dict=None, custom_dict=None, numeric_threshold=0.5))]
    fn from_bundled(
        cls: &Bound<'_, PyType>,
        model: &str,
        single_char_dict: Option<&str>,
        custom_dict: Option<&str>,
        numeric_threshold: f32,
    ) -> PyResult<Self> {
        let model_file = match model {
            "medium" => momors_core::MEDIUM_MODEL_FILE,
            "large" => momors_core::LARGE_MODEL_FILE,
            "small" => {
                return Err(PyValueError::new_err(
                    "the \"small\" model was removed in 0.16.0; use \"medium\", \
                     which is smaller and more accurate",
                ));
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "model must be \"medium\" or \"large\", got {model:?}"
                )));
            }
        };
        let module = cls.py().import("momors_py")?;
        let file: String = module.getattr("__file__")?.extract()?;
        let dir = std::path::Path::new(&file)
            .parent()
            .ok_or_else(|| PyRuntimeError::new_err("Cannot determine module directory"))?;
        let model_path = dir.join(model_file);
        if !model_path.exists() {
            return Err(PyRuntimeError::new_err(format!(
                "Bundled model not found: {}",
                model_path.display()
            )));
        }
        let mut config =
            PredictorConfig::new(&model_path).with_numeric_confidence_threshold(numeric_threshold);
        if let Some(path) = single_char_dict {
            config = config.with_single_char_dict_path(path);
        }
        if let Some(path) = custom_dict {
            config = config.with_custom_dict_path(path);
        }
        let inner =
            RustPredictor::load(config).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            inner,
            bert: AttachedBert::default(),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "Predictor(model={:?})",
            self.inner.config().model_path().display()
        )
    }
}

// ============================================================
// BrailleResult
// ============================================================

/// 点字変換結果。`BrailleTranslator.translate()` の戻り値。
#[pyclass(get_all)]
struct BrailleResult {
    /// 点訳した経路（`"japanese"` / `"english"`）
    language: String,
    /// 点訳したテキスト（日本語=かな / 英語=英文）
    text: String,
    /// 変換後の点字文字列
    braille: String,
    /// テキスト文字インデックス → 点字先頭セルインデックス
    text_to_braille: Vec<usize>,
    /// 点字セルインデックス → テキスト文字インデックス
    braille_to_text: Vec<usize>,
}

/// 点訳経路の名前（`"japanese"` / `"english"`）。
fn language_name(language: Language) -> String {
    match language {
        Language::Japanese => "japanese".to_string(),
        Language::English => "english".to_string(),
    }
}

impl BrailleResult {
    fn from_rust(r: RustBrailleResult) -> Self {
        Self {
            language: language_name(r.language()),
            text: r.text().to_string(),
            braille: r.braille_text().to_string(),
            text_to_braille: r.text_to_braille().to_vec(),
            braille_to_text: r.braille_to_text().to_vec(),
        }
    }
}

#[pymethods]
impl BrailleResult {
    fn __repr__(&self) -> String {
        format!(
            "BrailleResult(language={:?}, braille={:?})",
            self.language, self.braille
        )
    }
}

// ============================================================
// LineResult
// ============================================================

/// 1行の点訳結果（3層 原文/読み/点字 とインデックス）。`BrailleTranslator.translate_line()` の戻り値。
///
/// 予測器の 原文↔かな と点訳器の かな↔点字 を突き合わせて組み立てる（FFI の
/// `momo_braille_translator_translate_w` と同じ規則）。英語行は予測を通さないので、
/// 読み層は原文と同一（恒等写像）になる。インデックスはどれもコードポイント単位。
#[pyclass(get_all)]
struct LineResult {
    /// 点訳した経路（`"japanese"` / `"english"`）
    language: String,
    /// 原文（漢字かな交じり。点訳器へ渡す前のテキスト）
    source: String,
    /// 読み（日本語=かな / 英語=原文）
    reading: String,
    /// 点字文字列
    braille: String,
    /// 読み文字インデックス → 原文文字インデックス
    reading_to_source: Vec<usize>,
    /// 原文文字インデックス → 読み文字インデックスのリスト
    source_to_reading: Vec<Vec<usize>>,
    /// 点字セルインデックス → 原文文字インデックス
    braille_to_source: Vec<usize>,
    /// 原文文字インデックス → 点字セルインデックスのリスト（昇順。点字を生まない文字は空）
    source_to_braille: Vec<Vec<usize>>,
    /// 日本語予測（かな）を通したか。英語行では偽
    has_prediction: bool,
}

impl LineResult {
    /// 点訳結果と（日本語行なら）予測結果から 3層を組み立てる。
    fn new(source: &str, inner: RustBrailleResult, pred: Option<RustPredictionResult>) -> Self {
        let source_count = source.chars().count();
        let braille_count = inner.braille_char_count();
        let (reading_to_source, source_to_reading, braille_to_source) = match &pred {
            // 日本語行: 原文↔かな は予測器が持つ。点字→原文は かな経由で合成する。
            Some(pred) => (
                pred.kana_to_source_char(),
                pred.source_to_kana_char(),
                pred.braille_char_to_source(inner.text_to_braille(), braille_count),
            ),
            // 英語行: 読み層＝原文（恒等）。点字→原文は点訳器の 点字→テキスト そのもの。
            None => (
                (0..source_count).collect(),
                (0..source_count).map(|i| vec![i]).collect(),
                inner.braille_to_text().to_vec(),
            ),
        };
        let mut source_to_braille = vec![Vec::new(); source_count];
        for (cell, &s) in braille_to_source.iter().enumerate() {
            if s < source_count {
                source_to_braille[s].push(cell);
            }
        }
        Self {
            language: language_name(inner.language()),
            source: source.to_owned(),
            reading: inner.text().to_owned(),
            braille: inner.braille_text().to_owned(),
            reading_to_source,
            source_to_reading,
            braille_to_source,
            source_to_braille,
            has_prediction: pred.is_some(),
        }
    }
}

#[pymethods]
impl LineResult {
    fn __repr__(&self) -> String {
        format!(
            "LineResult(language={:?}, source={:?}, braille={:?})",
            self.language, self.source, self.braille
        )
    }
}

// ============================================================
// BrailleConverter
// ============================================================

/// 点訳器。行の言語を判定して日本語（かな→点字）／英語（UEB）へ振り分ける。
///
/// ```python
/// import momors_py
/// t = momors_py.BrailleTranslator()
/// print(t.translate("ワガハイワネコデアル").braille)
/// print(t.translate("you should be here today").braille)  # UEB grade 2
/// ```
#[pyclass]
struct BrailleTranslator {
    inner: RustBrailleTranslator,
}

#[pymethods]
impl BrailleTranslator {
    /// 組み込みテーブルを名前で指定して変換器を作成する。
    ///
    /// Args:
    ///     japanese: 日本語のテーブル名（既定 `"japanese_grade1"`）
    ///     english: 英語（UEB）のテーブル名（既定 `"english_ueb_grade2"`）。`None` なら
    ///         英語エンジンを持たず、英語行も日本語テーブルで点訳する
    #[new]
    #[pyo3(signature = (*, japanese="japanese_grade1", english=Some("english_ueb_grade2")))]
    fn new(japanese: &str, english: Option<&str>) -> PyResult<Self> {
        let japanese = JapaneseTranslator::from_embedded_name(japanese)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let english = english
            .map(EnglishTranslator::from_embedded_name)
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: RustBrailleTranslator::new(japanese, english),
        })
    }

    /// 原文（漢字かな交じり）の1行を点訳し、原文↔点字の対応も返す。
    ///
    /// `routing` が真なら、日本語文字を含まない行は予測を通さず英語（UEB）で点訳する
    /// （英語エンジンを持たない変換器では日本語経路へ落ちる）。偽なら必ず予測してから
    /// 日本語として点訳する。
    #[pyo3(signature = (line, predictor, *, routing=true))]
    fn translate_line(
        &self,
        line: &str,
        predictor: &Predictor,
        routing: bool,
    ) -> PyResult<LineResult> {
        if routing
            && detect_language(line) == Language::English
            && let Some(result) = self.inner.translate_english(line)
        {
            return Ok(LineResult::new(line, result, None));
        }
        let pred = predictor
            .inner
            .predict(line)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let result = self
            .inner
            .translate_japanese(pred.kana_text())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(LineResult::new(line, result, Some(pred)))
    }

    /// 1行を言語判定して点字に変換する（日本語=かな / 英語=UEB）。
    fn translate(&self, text: &str) -> PyResult<BrailleResult> {
        let result = self
            .inner
            .translate(text)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(BrailleResult::from_rust(result))
    }

    /// 言語判定せず、必ず日本語として点訳する（英字は外字符 ⠰ ＋無縮約）。
    fn translate_japanese(&self, kana: &str) -> PyResult<BrailleResult> {
        let result = self
            .inner
            .translate_japanese(kana)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(BrailleResult::from_rust(result))
    }

    /// 言語判定せず、必ず英語（UEB）として点訳する。
    fn translate_english(&self, text: &str) -> PyResult<BrailleResult> {
        let result = self
            .inner
            .translate_english(text)
            .ok_or_else(|| PyRuntimeError::new_err("English translator is not available"))?;
        Ok(BrailleResult::from_rust(result))
    }
}

// ============================================================
// モジュール登録
// ============================================================

#[pymodule]
fn momors_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Predictor>()?;
    m.add_class::<PredictionResult>()?;
    m.add_class::<BrailleTranslator>()?;
    m.add_class::<BrailleResult>()?;
    m.add_class::<LineResult>()?;
    Ok(())
}
