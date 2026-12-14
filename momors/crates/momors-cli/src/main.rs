//! `momo` コマンドの実装。
//!
//! 標準入力から 1 行ずつ読んで予測し、結果を標準出力に書く（デフォルト動作）。
//! `--input` を指定するとファイル整形モードに切り替わる。

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use momors_braille::{BrailleResult, BrailleTranslator, EnglishTranslator, JapaneseTranslator};
use momors_braille_document::{BrailleDocument, DocumentConfig, OutputFormat, read_bes, read_bet};
use momors_braille_format::{CellEncoding, NabccCase, PageSeparation};
use momors_core::{FloatPredictor, PredictionResult, Predictor, PredictorConfig};

#[cfg(feature = "bert")]
mod bert_args;

fn data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MOMO_DATASET_DIR") {
        return PathBuf::from(dir);
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// モデルサイズの選択肢
///
/// - small: w4（組み込み向け・速さ重視）
/// - medium: large の読みの重みを枝刈りした小さい版
/// - large: w7（標準）
#[derive(Debug, Clone, ValueEnum)]
enum ModelSize {
    Small,
    Medium,
    Large,
}

impl ModelSize {
    fn file_path(&self) -> &'static str {
        match self {
            ModelSize::Small => "basic_data_4.mbm",
            ModelSize::Medium => "basic_data_7_compact.mbm",
            ModelSize::Large => "basic_data_7.mbm",
        }
    }
}

/// 日本語の漢字かな交じり文をかなに変換する。
#[derive(Debug, Parser)]
#[command(name = "momo", version, about, long_about = None)]
struct Cli {
    /// モデルファイル (.mbm または量子化前 .mbmf) のパス
    #[arg(long)]
    model_file: Option<String>,

    /// 使用するモデルのサイズ (small, medium, large)
    #[arg(long, default_value = "large")]
    model: ModelSize,

    /// 単一文字辞書ファイル (.tsv) のパス（省略時はモデル .mbm に同梱された辞書を使用）
    #[arg(long)]
    single_dict: Option<String>,

    /// カスタム辞書（フレーズ辞書）ファイル (.tsv) のパス。
    /// マッチしたフレーズの読みを完全に上書きする（docs/dataset_raw_rule.md §8 参照）。
    /// 省略時は無効
    #[arg(long)]
    custom_dict: Option<String>,

    // ---- 標準入力モード専用 ----------------------------------------
    /// 自信度スコアも一緒に出力する
    #[arg(long)]
    confidence: bool,

    /// 各行の処理時間を出力する
    #[arg(long)]
    profile: bool,

    /// 予測結果を原文の文字ごとに分割して出力する
    #[arg(long)]
    segment: bool,

    /// かな変換結果をさらに日本語点字に変換して出力する
    #[arg(long)]
    braille: bool,

    /// 英語（UEB）点字テーブル。埋め込みテーブル名（english_ueb_grade1 / english_ueb_grade2）か、
    /// UEB スキーマの .toml のパス。指定すると行ごとに日本語／英語を判定し、英語行はこのテーブルで
    /// UEB 点訳、日本語行は既定の日本語テーブル（japanese_grade1）で点訳する。省略時は全行を
    /// 既定の日本語テーブルで点訳する（言語判定なし）
    #[arg(long)]
    table: Option<String>,

    // 予測結果→ソースの文字ごとの対応関係を出力する
    #[arg(long)]
    brl_src_index: bool,

    // ---- ファイル整形モード専用 ------------------------------------
    /// 入力ファイル（指定するとファイル整形モードに切り替わる）。
    /// 拡張子が .mbr / .bes / .bet なら点字ファイルとして読み、出力の点字形式へ書き直す
    /// （読みのモデルは使わない）。それ以外は漢字かな交じり文のテキストとして読む
    #[arg(long, short)]
    input: Option<PathBuf>,

    /// 出力ファイル（省略時は標準出力）
    #[arg(long, short)]
    output: Option<PathBuf>,

    /// 1行あたりのマス数（ファイル整形モード、省略時 32）。
    /// 点字ファイルの入力では、省略するとファイルの設定を使う。.brl 出力に指定するとエラー
    #[arg(long)]
    line_width: Option<usize>,

    /// 1ページあたりの行数（ファイル整形モード、省略時 22）。
    /// 点字ファイルの入力では、省略するとファイルの設定を使う。.brl 出力に指定するとエラー
    #[arg(long)]
    lines_per_page: Option<usize>,

    /// ページヘッダのタイトル（日本語テキスト、ファイル整形モード）。
    /// 点字ファイルの入力では、指定したときだけ差し替える（点訳に読みのモデルを使う）。
    /// .brl 出力に指定するとエラー
    #[arg(long)]
    title: Option<String>,

    /// .brf / .brl の NABCC 英字ケース（upper: 規格どおり／lower: 点字ディスプレイで直接読む用）。
    /// .brf / .brl 以外の出力形式に指定するとエラー
    #[arg(long, default_value = "upper")]
    nabcc_case: NabccCaseArg,

    /// .brf / .brl を NABCC でなく Unicode 点字（UTF-8）で書き出す。
    /// NABCC 関連のオプション（--nabcc-case）とは併用できない。.brf / .brl 以外の出力形式に指定するとエラー
    #[arg(long, conflicts_with = "nabcc_case")]
    unicode: bool,

    /// .brf のページの区切りにフォームフィード (FF) を使わず、各ページを 1ページの行数まで
    /// 空行で埋める（最後のページも埋める）。.brf 以外の出力形式に指定するとエラー
    #[arg(long)]
    no_form_feed: bool,

    #[cfg(feature = "bert")]
    #[command(flatten)]
    bert: bert_args::BertArgs,
}

/// `--nabcc-case` の選択肢。
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum NabccCaseArg {
    Upper,
    Lower,
}

impl From<NabccCaseArg> for NabccCase {
    fn from(a: NabccCaseArg) -> Self {
        match a {
            NabccCaseArg::Upper => NabccCase::Upper,
            NabccCaseArg::Lower => NabccCase::Lower,
        }
    }
}

/// `.mbm`（量子化済み）と `.mbmf`（量子化前）のどちらでも読み込めるようにする薄いラッパー。
///
/// `momo` コマンドが使うのは `predict()` のみなので、そこだけ手動でディスパッチする。
/// モデルファイルの拡張子が `.mbmf` なら [`FloatPredictor`]、それ以外は既定の
/// [`Predictor`]（`.mbm`）として読み込む。
enum AnyPredictor {
    Quantized(Predictor),
    Float(FloatPredictor),
}

impl AnyPredictor {
    fn load(config: PredictorConfig) -> momors_core::Result<Self> {
        let is_float = config
            .model_path()
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mbmf"));
        if is_float {
            FloatPredictor::load(config).map(AnyPredictor::Float)
        } else {
            Predictor::load(config).map(AnyPredictor::Quantized)
        }
    }

    fn predict(&self, text: &str) -> momors_core::Result<PredictionResult> {
        match self {
            AnyPredictor::Quantized(p) => p.predict(text),
            AnyPredictor::Float(p) => p.predict(text),
        }
    }

    /// 読みの別推論器（BERT）を設定し、読みモデルに無いラベルの一覧を返す。
    #[cfg(feature = "bert")]
    fn set_slot_reader(&mut self, reader: Box<dyn momors_core::SlotReader>) -> Vec<String> {
        match self {
            AnyPredictor::Quantized(p) => p.set_slot_reader(reader),
            AnyPredictor::Float(p) => p.set_slot_reader(reader),
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    // 読みのモデルは要るときだけ読み込む（点字ファイルから点字ファイルへの書き直しでは使わない）。
    let result = if cli.input.is_some() {
        run_format(&cli).map(|()| ExitCode::SUCCESS)
    } else {
        load_predictor(&cli).map(|predictor| run_stdin(&cli, &predictor))
    };
    match result {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}

/// 読みのモデル（と、指定があれば辞書・BERT）を読み込む。
fn load_predictor(cli: &Cli) -> Result<AnyPredictor, String> {
    let model_path = if let Some(ref path) = cli.model_file {
        PathBuf::from(path)
    } else {
        data_dir().join(cli.model.file_path())
    };

    let mut config = PredictorConfig::new(&model_path);
    // 単一文字辞書は .mbm に同梱されたもの（学習時と同一）を既定とし、
    // --single-dict の明示指定があるときだけ外部ファイルで上書きする。
    if let Some(ref path) = cli.single_dict {
        let p = PathBuf::from(path);
        if !p.exists() {
            return Err(format!(
                "単一文字辞書ファイルが見つかりません: {}",
                p.display()
            ));
        }
        config = config.with_single_char_dict_path(&p);
    }
    // カスタム辞書はモデルに同梱されない（ユーザー/文書固有）ため、
    // --custom-dict の明示指定があるときだけ有効になる。
    if let Some(ref path) = cli.custom_dict {
        let p = PathBuf::from(path);
        if !p.exists() {
            return Err(format!(
                "カスタム辞書ファイルが見つかりません: {}",
                p.display()
            ));
        }
        config = config.with_custom_dict_path(&p);
    }

    #[cfg_attr(not(feature = "bert"), allow(unused_mut))]
    let mut predictor =
        AnyPredictor::load(config).map_err(|e| format!("モデル読み込みエラー: {e}"))?;

    #[cfg(feature = "bert")]
    if let Some(reader) = cli.bert.load(&data_dir())? {
        bert_args::warn_unknown_labels(&predictor.set_slot_reader(Box::new(reader)));
    }

    Ok(predictor)
}

// ============================================================
// 変換パイプライン（ファイル整形モード・標準入力モード共通）
// ============================================================
//
// 経路は常に2段: to_kana() → to_braille()。
// - to_kana(): 漢字かな交じり文 → かな（Predictor）。ASCII 文字はそのまま通る。
// - to_braille(): かな → 点字（BrailleTranslator）。行に日本語文字が含まれるかを
//   内部で判定し、日本語／英語テーブルへ振り分ける（`BrailleTranslator::translate`）。
// 呼び出し側は言語判定やテーブルの出し分けを行わない。

/// テキストを仮名に変換する（漢字かな交じり文 → かな）。空文字列も含め Predictor に委ねる。
fn to_kana(text: &str, predictor: &AnyPredictor) -> Result<PredictionResult, String> {
    predictor
        .predict(text)
        .map_err(|e| format!("仮名変換エラー: {e}"))
}

/// 仮名変換結果を点訳する。日本語／英語の振り分けは `BrailleTranslator` が内部で行う。
fn to_braille(pred: &PredictionResult, lt: &BrailleTranslator) -> Result<BrailleResult, String> {
    lt.translate(pred.kana_text())
        .map_err(|e| format!("点訳エラー: {e}"))
}

/// 漢字かな交じり文を点字にする（to_kana → to_braille）。
fn text_to_braille(
    text: &str,
    predictor: &AnyPredictor,
    lt: &BrailleTranslator,
) -> Result<String, String> {
    let pred = to_kana(text, predictor)?;
    to_braille(&pred, lt).map(|r| r.braille_text().to_owned())
}

/// 点字文字 → 原文文字の対応。
fn braille_to_source(result: &BrailleResult, pred: &PredictionResult) -> Vec<usize> {
    pred.braille_char_to_source(result.text_to_braille(), result.braille_char_count())
}

/// `--table` から点訳器を作る。
///
/// `--table` の役割は「英語（UEB）テーブルの指定」。指定すれば埋め込み名
/// （`english_ueb_grade1` / `english_ueb_grade2`）または UEB スキーマの .toml として読み込み、
/// `BrailleTranslator` に英語エンジンとして渡す（行ごとの言語判定・振り分けは
/// `BrailleTranslator::translate` が内部で行う）。省略時は英語エンジンを持たせない
/// （`None`）ため、全行が既定の日本語テーブルへ流れる。
///
/// 埋め込みカタログは日本語・英語のテーブルを名前だけで共有しているため、
/// `japanese_no_conversion` のような日本語テーブル名を渡してもエラーにはならず、
/// 全行がそのテーブル（英語行も無縮約でそのまま）で点訳される。これは未文書化の
/// 副作用だが実用上そのまま使えるため許容する。
fn make_line_translator(table: Option<&String>) -> Result<BrailleTranslator, String> {
    let japanese = JapaneseTranslator::from_embedded()
        .map_err(|e| format!("点字テーブル読み込みエラー: {e}"))?;

    let Some(spec) = table else {
        return Ok(BrailleTranslator::new(japanese, None));
    };

    let english = if Path::new(spec).exists() {
        EnglishTranslator::from_file(spec)
    } else {
        EnglishTranslator::from_embedded_name(spec)
    }
    .map_err(|_| {
        let names: Vec<&str> = momors_braille::embedded_tables()
            .iter()
            .filter_map(|t| t.name.as_deref())
            .collect();
        format!(
            "点字テーブル \"{spec}\" が見つかりません。\
             ファイルパスか、埋め込みテーブル名 ({}) を指定してください",
            names.join(" / ")
        )
    })?;

    Ok(BrailleTranslator::new(japanese, Some(english)))
}

/// 自信度スコアを1行に出力する。
fn write_confidences(out: &mut impl Write, confidences: &[f32]) {
    for &c in confidences {
        write!(out, "{c} ").ok();
    }
    writeln!(out).ok();
}

// ============================================================
// ファイル整形モード
// ============================================================

fn run_format(cli: &Cli) -> Result<(), String> {
    let input = cli
        .input
        .as_deref()
        .expect("ファイル整形モードは --input があるときだけ");
    let ext = cli
        .output
        .as_ref()
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str());
    let encoding = if cli.unicode {
        CellEncoding::Unicode
    } else {
        CellEncoding::Nabcc(cli.nabcc_case.into())
    };
    let braille_format = match ext {
        Some("brf") => Some(OutputFormat::BrailleText {
            encoding,
            separation: if cli.no_form_feed {
                PageSeparation::Padding
            } else {
                PageSeparation::FormFeed
            },
        }),
        Some("brl") => Some(OutputFormat::UnformattedText { encoding }),
        Some("bse") => Some(OutputFormat::Base),
        Some("bes") => Some(OutputFormat::Bes),
        Some("mbr") => Some(OutputFormat::Mbr),
        _ => None,
    };

    // 効かない指定を黙って無視すると「指定したつもり」の事故になるので弾く。
    // （--unicode と --nabcc-case の併用は clap の conflicts_with で弾いている）
    let is_brf = matches!(braille_format, Some(OutputFormat::BrailleText { .. }));
    let is_brl = matches!(braille_format, Some(OutputFormat::UnformattedText { .. }));
    if cli.nabcc_case != NabccCaseArg::Upper && !(is_brf || is_brl) {
        return Err("--nabcc-case は .brf / .brl 出力にのみ指定できます".to_string());
    }
    if cli.unicode && !(is_brf || is_brl) {
        return Err("--unicode は .brf / .brl 出力にのみ指定できます".to_string());
    }
    if cli.no_form_feed && !is_brf {
        return Err("--no-form-feed は .brf 出力にのみ指定できます".to_string());
    }
    if is_brl && (cli.line_width.is_some() || cli.lines_per_page.is_some() || cli.title.is_some()) {
        return Err(
            "--line-width / --lines-per-page / --title は .brl 出力には指定できません\
             （.brl はページの書式を持たない）"
                .to_string(),
        );
    }

    let out = match read_braille_file(input)? {
        // 点字ファイル → 点字ファイル。かなへの逆変換はしないので、出力も点字の形式に限る。
        Some(mut doc) => {
            let Some(format) = braille_format else {
                return Err("点字ファイル（.mbr / .bes / .bet）の入力は、\
                            点字の形式（.brf / .brl / .bse / .bes / .mbr）にしか書き出せません"
                    .to_string());
            };
            apply_layout_overrides(&mut doc, cli)?;
            format.write(&doc)
        }
        None => format_text(cli, input, braille_format)?,
    };

    match &cli.output {
        Some(path) => {
            std::fs::write(path, &out).map_err(|e| format!("ファイル書き込みエラー: {e}"))
        }
        None => {
            use std::io::Write;
            std::io::stdout()
                .write_all(&out)
                .map_err(|e| format!("標準出力エラー: {e}"))
        }
    }
}

/// 入力の拡張子が点字ファイルの形式（.mbr / .bes / .bet。大文字小文字は問わない）なら、
/// その形式で読んで正本ドキュメントを返す。点字ファイルの形式でなければ `None`
/// （漢字かな交じり文のテキストとして扱う）。
fn read_braille_file(path: &Path) -> Result<Option<BrailleDocument>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let read: fn(&[u8]) -> Option<BrailleDocument> = match ext.as_deref() {
        Some("mbr") => |b| std::str::from_utf8(b).ok().map(BrailleDocument::parse_mbr),
        Some("bes") => read_bes,
        Some("bet") => read_bet,
        _ => return Ok(None),
    };
    let bytes = std::fs::read(path).map_err(|e| format!("ファイル読み込みエラー: {e}"))?;
    read(&bytes).map(Some).ok_or_else(|| {
        format!(
            "点字ファイルとして読めません（壊れているか、形式が違います）: {}",
            path.display()
        )
    })
}

/// 点字ファイルから読んだドキュメントに、指定のあったページ設定だけを上書きする。
/// 省略した設定はファイルのまま。タイトルは日本語テキストなので、指定したときだけ
/// 読みのモデルを読み込んで点訳する。
fn apply_layout_overrides(doc: &mut BrailleDocument, cli: &Cli) -> Result<(), String> {
    if let Some(width) = cli.line_width {
        doc.config.line_width = width;
    }
    if let Some(lines) = cli.lines_per_page {
        doc.config.lines_per_page = lines;
    }
    if let Some(title) = &cli.title {
        let predictor = load_predictor(cli)?;
        let lt = make_line_translator(cli.table.as_ref())?;
        doc.config.title = Some(text_to_braille(title, &predictor, &lt)?);
    }
    Ok(())
}

/// 漢字かな交じり文のテキストファイルを、点字の形式（`braille_format`）か、
/// 点字の形式でなければかなテキストに変換したバイト列にする。
fn format_text(
    cli: &Cli,
    input: &Path,
    braille_format: Option<OutputFormat>,
) -> Result<Vec<u8>, String> {
    let text =
        std::fs::read_to_string(input).map_err(|e| format!("ファイル読み込みエラー: {e}"))?;
    let paragraphs: Vec<&str> = text.lines().collect();
    let predictor = load_predictor(cli)?;

    let Some(format) = braille_format else {
        let kana_lines: Vec<String> = paragraphs
            .iter()
            .map(|p| to_kana(p, &predictor).map(|r| r.kana_text().to_owned()))
            .collect::<Result<_, _>>()?;
        return Ok((kana_lines.join("\n") + "\n").into_bytes());
    };

    let lt = make_line_translator(cli.table.as_ref())?;
    let braille_list: Vec<String> = paragraphs
        .iter()
        .map(|p| text_to_braille(p, &predictor, &lt))
        .collect::<Result<_, _>>()?;
    let title = cli
        .title
        .as_deref()
        .map(|t| text_to_braille(t, &predictor, &lt))
        .transpose()?;
    let defaults = DocumentConfig::default();
    let config = DocumentConfig {
        line_width: cli.line_width.unwrap_or(defaults.line_width),
        lines_per_page: cli.lines_per_page.unwrap_or(defaults.lines_per_page),
        page_header: true,
        title,
        ..defaults
    };
    Ok(format.write(&BrailleDocument::from_paragraphs(&braille_list, config)))
}

// ============================================================
// 標準入力モード
// ============================================================

fn run_stdin(cli: &Cli, predictor: &AnyPredictor) -> ExitCode {
    let lt: Option<BrailleTranslator> = if cli.braille {
        match make_line_translator(cli.table.as_ref()) {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    // 1行だけ不正 (例: 不正な UTF-8 バイト列) でも、それ以降の正常な行の
    // 処理を継続する。ストリーム全体を打ち切らず、その行だけ警告してスキップする。
    let mut had_error = false;

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("入力エラー: {e}");
                had_error = true;
                continue;
            }
        };

        if line.is_empty() {
            writeln!(out).ok();
            continue;
        }

        let start = std::time::Instant::now();
        let pred = match to_kana(&line, predictor) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{e}");
                had_error = true;
                continue;
            }
        };

        if let Some(lt) = &lt {
            match to_braille(&pred, lt) {
                Ok(result) => {
                    if cli.profile {
                        writeln!(
                            out,
                            "処理時間: {:?} ({:?})",
                            start.elapsed(),
                            result.language()
                        )
                        .ok();
                    }
                    writeln!(out, "{}", result.braille_text()).ok();
                    if cli.brl_src_index {
                        for i in braille_to_source(&result, &pred) {
                            write!(out, "{i} ").ok();
                        }
                        writeln!(out).ok();
                    }
                    if cli.confidence {
                        write_confidences(&mut out, pred.confidences());
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    had_error = true;
                }
            }
            continue;
        }

        if cli.profile {
            writeln!(out, "予測時間: {:?}", start.elapsed()).ok();
        }
        if cli.segment {
            writeln!(out, "{}", pred.format_segmented()).ok();
        } else {
            writeln!(out, "{}", pred.kana_text()).ok();
        }
        if cli.confidence {
            write_confidences(&mut out, pred.confidences());
        }
    }

    if had_error {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
