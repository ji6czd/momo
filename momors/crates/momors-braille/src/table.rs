use crate::{Error, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::LazyLock;

/// 点字スペース（U+2800）。
const BRAILLE_SPACE: char = '⠀';

// ============================================================
// クラスパス（ドット区切りの階層クラス名）
// ============================================================
//
// 各文字は「フルパス」を1本持つ。テーブル所属（構造）＋ 句読点の意味クラス
// （あれば末尾に1セグメント）を `.` で連結したもの。
//
//   ア           → "kana"
//   1            → "digit"
//   a            → "latin"                （外字符で書く英字）
//   ⠦ … ⠴      → "latin.quote"          （外国語引用符で囲んだ英語の全体）
//   .（ASCII）   → "punct.latin"          （class なし）
//   。           → "punct.jp.stop"        （[table.punct.jp] + class=stop）
//   未定義文字   → "none"
//
// `[transitions]` のキーはこのパスを**セグメント単位のプレフィックス**で参照する：
//   "punct"        → punct.jp / punct.jp.stop / punct.latin すべてに一致
//   "punct.jp"     → punct.jp と punct.jp.stop
//   "punct.jp.stop"→ それだけ
//   "*"            → すべて（match-all。内部表現は空文字列）
//   "punct.*"      → "punct" と同義（末尾 `.*` は読みやすさのための別表記）
// 特異度＝パターンのセグメント数（深いほど優先）。両側の合計が大きいルールが勝ち、
// 同特異度の競合は値の max（現行の「完全一致 > ワイルドカード、両ワイルドカードは max」
// の厳密な一般化）。

/// 分類を持たない文字（テーブル未定義文字）を表す予約クラスパス。
pub(crate) const CLASS_NONE: &str = "none";
/// `[table.kana.*]` の文字の構造クラスパス（single/compound は区別しない）。
pub(crate) const CLASS_KANA: &str = "kana";
/// `[table.digit]` の文字の構造クラスパス。
pub(crate) const CLASS_DIGIT: &str = "digit";
/// `[table.latin]` の文字の構造クラスパス。
pub(crate) const CLASS_LATIN: &str = "latin";
/// 外国語引用符で囲んだ英語（⠦ … ⠴ の全体）のクラスパス。`latin` の規則も当たる。
pub(crate) const CLASS_LATIN_QUOTE: &str = "latin.quote";
/// `[table.punct.jp]` の構造クラスパス接頭辞。
pub(crate) const CLASS_PUNCT_JP: &str = "punct.jp";
/// `[table.punct.latin]` の構造クラスパス接頭辞。
pub(crate) const CLASS_PUNCT_LATIN: &str = "punct.latin";

/// 句読点の意味クラスのうち、開き括弧・閉じ括弧（`[table.punct] classes` の語彙）。
/// 逆変換は、この二つで開閉の対を見分ける。
pub(crate) const CLASS_OPEN: &str = "open";
pub(crate) const CLASS_CLOSE: &str = "close";
/// 句読点の意味クラスのうち、文字として扱う記号（伏せ字の ○ など）。前後のあきは
/// 読みのモデルに任せ、あけずにかなが続けば `[flags.letter]` のつなぎ符でつなぐ。
/// 逆変換は、かなと同じ文字として読む。
pub(crate) const CLASS_LETTER: &str = "letter";

/// クラスパス `path` が、文字として扱う記号（[`CLASS_LETTER`]）か。
pub(crate) fn is_letter_class(path: &str) -> bool {
    path.starts_with("punct.") && path.rsplit('.').next() == Some(CLASS_LETTER)
}

/// 予約構造クラス名。`[table.punct] classes`（意味クラス）での宣言は不可。
/// `punct` / `punct.jp` / `punct.latin` は構造から決まるパスなので同様に宣言不可。
pub(crate) const RESERVED_CLASSES: [&str; 5] =
    [CLASS_NONE, CLASS_KANA, CLASS_DIGIT, CLASS_LATIN, "punct"];

// ============================================================
// TOML デシリアライズ用の中間型
// ============================================================

/// 句読点エントリ: 文字列だけか、class / back 付きのインラインテーブルか。
/// 前後のスペースはセルには書かず、すべて `[transitions]` でクラス単位に宣言する。
///
/// ```toml
/// "ー" = "⠒"
/// "。" = { braille = "⠲", class = "stop" }
/// "●" = { braille = "⠐⠵", class = "inline", back = false }
/// ```
#[derive(Debug, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum PunctEntry {
    Simple(String),
    WithClass {
        braille: String,
        /// この記号自身の分類（例: "stop", "pause"）。省略時は無分類。
        #[serde(default)]
        class: Option<String>,
        /// 逆変換で点字からこの記号に戻すか。省略時は戻す。
        #[serde(default)]
        back: Option<bool>,
    },
}

impl PunctEntry {
    /// braille 文字列・（あれば）意味クラス名・逆変換で戻すかに分解する。
    fn split(self) -> (String, Option<String>, bool) {
        match self {
            PunctEntry::Simple(braille) => (braille, None, true),
            PunctEntry::WithClass {
                braille,
                class,
                back,
            } => (braille, class, back.unwrap_or(true)),
        }
    }
}

/// かなエントリ: 文字列だけか、back 付きのインラインテーブルか。
///
/// ```toml
/// "ア" = "⠁"
/// "ァ" = { braille = "⠁", back = false }
/// ```
#[derive(Debug, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum KanaEntry {
    Simple(String),
    WithBack {
        braille: String,
        /// 逆変換で点字からこのかなに戻すか。省略時は戻す。
        #[serde(default)]
        back: Option<bool>,
    },
}

/// かなテーブルの 1 エントリ。
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "KanaEntry")]
pub(crate) struct KanaCell {
    pub braille: String,
    /// 逆変換で点字からこのかなに戻すか（TOML の `back`、省略時 true）。
    /// 小文字のかな（ァ＝ア）のように、同じ点字のかなが重なるときの採らない側は false にする。
    pub back: bool,
}

impl From<KanaEntry> for KanaCell {
    fn from(entry: KanaEntry) -> Self {
        match entry {
            KanaEntry::Simple(braille) => Self {
                braille,
                back: true,
            },
            KanaEntry::WithBack { braille, back } => Self {
                braille,
                back: back.unwrap_or(true),
            },
        }
    }
}

/// 句読点テーブルの 1 エントリ。
#[derive(Debug, Clone)]
pub(crate) struct PunctCell {
    pub braille: String,
    /// この記号のフルクラスパス（例: "punct.jp.stop" / "punct.latin"）。
    /// 構造接頭辞（所属テーブル）＋ 意味クラス（あれば末尾）を `.` で連結したもの。
    pub path: String,
    /// 逆変換で点字からこの記号に戻すか（TOML の `back`、省略時 true）。
    /// 同じ点字の記号が重なるときの採らない側や、読みを点字で書いただけのもの
    /// （丸数字・元号など）は false にする。
    pub back: bool,
}

impl PunctCell {
    /// 点字が 2 セル以上か。2 セル以上の記号は、英字の記号でも日本語の文脈で引く。
    pub fn is_multi_cell(&self) -> bool {
        self.braille.chars().nth(1).is_some()
    }
}

#[derive(Debug, Deserialize, Default)]
struct RawMetadata {
    name: Option<String>,
    displayname: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawTable {
    kana: RawKana,
    punct: RawPunct,
    digit: HashMap<String, String>,
    latin: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct RawPunct {
    /// このテーブルで使えるクラス名の宣言。セルの `class` と `[transitions]` に
    /// 現れる名前はここに宣言されていなければロードエラーになる（typo 検出）。
    #[serde(default)]
    classes: Vec<String>,
    /// 日本語（全角）記号。foreign_word フラグが OFF のとき参照する。
    jp: HashMap<String, PunctEntry>,
    /// ASCII 記号。foreign_word フラグが ON のとき参照する。
    latin: HashMap<String, PunctEntry>,
}

#[derive(Debug, Deserialize)]
struct RawKana {
    compound: HashMap<String, KanaCell>,
    single: HashMap<String, KanaCell>,
}

#[derive(Debug, Deserialize)]
struct RawFlags {
    digit: FlagDef,
    foreign_word: FlagDef,
    capital: CapitalFlagDef,
    /// 外国語引用符。省略可。
    #[serde(default)]
    foreign_quote: ForeignQuoteDef,
    /// 文字として扱う記号（伏せ字）。省略可。
    #[serde(default)]
    letter: LetterDef,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct FlagDef {
    #[serde(default)]
    pub entry_prefix: String,
    #[serde(default)]
    pub exit_suffix: String,
    /// 終わりを示さないとかなと読み違える所に書くつなぎ符。`digit` では次のかなが数字と
    /// 同じ形のとき、`foreign_word` では英字にあけずにかなが続くときに書く。
    #[serde(default)]
    pub explicit_exit: String,
    /// このモード中に現れても数字モードを終了させない文字（例: 小数点・桁区切り）。
    #[serde(default)]
    pub exempt_chars: Vec<String>,
}

/// 外国語引用符（`[flags.foreign_quote]`）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ForeignQuoteDef {
    /// 開き。
    #[serde(default)]
    pub entry_prefix: String,
    /// 閉じ。
    #[serde(default)]
    pub exit_suffix: String,
    /// 閉じにあけずにかなが続くときのつなぎ符。
    #[serde(default)]
    pub explicit_exit: String,
    /// 順変換: 小文字を含み、英字がこの数以上の語を囲む。0（省略時）ならこの条件を使わない。
    #[serde(default)]
    pub min_letters: usize,
    /// 順変換: 空白で区切られた英語の語がこの数以上続けば囲む。0（省略時）ならこの条件を
    /// 使わない。二つの条件がどちらも 0 なら、順変換は外国語引用符を書かない。
    #[serde(default)]
    pub min_blocks: usize,
}

/// 文字として扱う記号（`class = "letter"`、伏せ字の ○ など）の後（`[flags.letter]`）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LetterDef {
    /// あけずにかなが続くときのつなぎ符（○○ヤマ ⠐⠵⠐⠵⠤⠌⠵）。空（省略時）なら何も書かない。
    #[serde(default)]
    pub explicit_exit: String,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct CapitalFlagDef {
    #[serde(default)]
    pub entry_prefix: String,
    #[serde(default)]
    pub double_entry_prefix: String,
}

#[derive(Debug, Deserialize)]
struct RawBrailleFile {
    #[serde(default)]
    metadata: RawMetadata,
    flags: RawFlags,
    table: RawTable,
    /// クラス遷移の境界に挿入する点字スペース数。キーは `"A -> B"` 形式。
    #[serde(default)]
    transitions: HashMap<String, usize>,
}

// ============================================================
// UEB（英語）縮約型と TOML デシリアライズ
// ============================================================

/// 縮約が適用できる語中の位置。1つの縮約は複数の position を持てる（いずれか一致で適用）。
/// 語 `[start, end)`（連続英字）の中の位置 `i`・長さ `len` に対して判定する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Position {
    /// 語中どこでも（strong 系 / en / in の groupsign 役）。
    Always,
    /// 語頭でない（`i > start`）。ing 専用。
    NonInitial,
    /// 語頭＋後続が文字（`i == start && i+len < end`）。be / con / dis。
    Initial,
    /// 両側が文字＝語中（`start < i && i+len < end`）。ea / bb / cc / ff / gg。
    Medial,
    /// 単独で1語（`i == start && i+len == end`）。全 wordsign。
    Wordsign,
}

/// Appendix 1 のリストに無い語の中でも使える shortform の範囲（§10.9.3）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FreeScope {
    /// 語のどこに現れても使う（braille / great / children）。
    Anywhere,
    /// 語頭にあるときだけ使う（blind / first / friend / good / letter / little / quick）。
    Initial,
}

/// UEB 縮約の1エントリ。[`Table::contractions`] が保持し、
/// [`EnglishTranslator`](crate::EnglishTranslator) が適用する。
#[derive(Debug, Clone)]
pub(crate) struct Contraction {
    pub cell: String,
    pub positions: Vec<Position>,
    /// 下方記号（dot 1/4 を含まない）か。lower wordsign の約物接触制限に使う。
    pub lower: bool,
    /// `initial` を解禁する語幹（空なら `initial` は使わない）。be / con / dis 用。
    pub initial_stems: Vec<String>,
    /// shortform（略字）か。
    pub shortform: bool,
    /// Appendix 1 に無い語の中でも使える shortform（§10.9.3 の10語）。
    pub free: Option<FreeScope>,
    /// 母音または `y` が続くときは使わない（§10.9.3(b)(c)）。
    pub not_before_vowel: bool,
    /// この文字が直前にあるときは使わない（§10.7.4 の `ever` は `e` / `i` の後で使わない）。
    pub not_after: String,
    /// 下方約物（ハイフン・ダッシュ・引用符を含む）に接するときは使わない（§10.5.1。
    /// be / were / his / was だけ。`enough`（§10.5.2）と `in`（§10.5.3）には効かない）。
    pub avoid_lower_punct: bool,
    /// その並び（空白で区切られた symbols-sequence）に上方の点を持つ記号が要る（§10.5.3 の `in`。
    /// `in-depth` は可、`in.` は不可＝並びが下方の点だけになる）。
    pub needs_upper_dot: bool,
}

#[derive(Debug, Deserialize)]
struct RawUeb {
    #[serde(default)]
    metadata: RawMetadata,
    indicators: RawIndicators,
    letters: HashMap<String, String>,
    digits: HashMap<String, String>,
    punctuation: HashMap<String, String>,
    /// grade 1 テーブルは縮約を持たない（セクションを省略可）。
    #[serde(default)]
    contractions: HashMap<String, RawContraction>,
    /// shortform（略字）の allowlist と例外。grade 1 は持たない（省略可）。
    #[serde(default)]
    shortforms: RawShortforms,
    /// 縮約を跨がせない区切りを持つ語。省略可。
    #[serde(default)]
    divisions: RawDivisions,
    /// 引用符（開き／閉じで形が違う約物）。省略可。
    #[serde(default)]
    quotes: HashMap<String, RawQuote>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawQuote {
    open: String,
    close: String,
}

#[derive(Debug, Deserialize, Default)]
struct RawDivisions {
    /// `mis|hap` のように `|` で語の区切り（形態素・音節）を示した語。跨ぐ縮約は使わない。
    #[serde(default)]
    boundaries: Vec<String>,
}

#[derive(Debug, Deserialize, Default)]
struct RawShortforms {
    /// この語の中では shortform を使ってよい（Appendix 1）。
    #[serde(default)]
    words: Vec<String>,
    /// s / 's を付けても shortform を使わない例外語。
    #[serde(default)]
    plural_exceptions: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RawIndicators {
    capital: String,
    capital_word: String,
    number: String,
    /// grade 1 記号符。数字の直後の a–j が数字と読まれないように前置する。
    #[serde(default)]
    grade1: String,
    /// 大文字句符。3つ以上の並びが大文字のとき、終止符まで大文字モードにする。
    #[serde(default)]
    capital_passage: String,
    /// 大文字終止符。大文字語符・句符の効力をここで切る。
    #[serde(default)]
    capital_terminator: String,
    /// grade 1 語符。その並び全体を無縮約にする（§5.3）。
    #[serde(default)]
    grade1_word: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawContraction {
    cell: String,
    positions: Vec<String>,
    #[serde(default)]
    lower: bool,
    #[serde(default)]
    initial_stems: Vec<String>,
    #[serde(default)]
    shortform: bool,
    /// "anywhere" / "initial"（§10.9.3）。
    #[serde(default)]
    free: Option<String>,
    #[serde(default)]
    not_before_vowel: bool,
    #[serde(default)]
    not_after: String,
    #[serde(default)]
    avoid_lower_punct: bool,
    #[serde(default)]
    needs_upper_dot: bool,
}

// ============================================================
// Table
// ============================================================

/// 変換テーブルとフラグ定義を保持する。
///
/// [`Table::embedded`] でデフォルトの組み込みテーブルを使うか、
/// [`embedded_tables`] で全テーブルを列挙するか、
/// [`Table::from_toml`] でビルドする。
#[derive(Debug, Clone)]
pub struct Table {
    /// テーブルの識別名（TOML `[metadata].name`）。
    pub name: Option<String>,
    /// テーブルの表示名（TOML `[metadata].displayname`）。
    pub displayname: Option<String>,
    /// 複合音テーブル (2文字キー)。先に試みる。
    pub(crate) kana_compound: HashMap<String, KanaCell>,
    /// 単音テーブル (1文字キー)。
    pub(crate) kana_single: HashMap<String, KanaCell>,
    /// 日本語（全角）記号テーブル。
    /// foreign_word フラグが OFF のとき参照する。
    pub(crate) punct_jp: HashMap<String, PunctCell>,
    /// ASCII 記号テーブル。
    /// foreign_word フラグが ON のとき参照する。
    pub(crate) punct_latin: HashMap<String, PunctCell>,
    /// 数字テーブル。
    pub(crate) digit: HashMap<String, String>,
    /// ラテン文字テーブル。
    pub(crate) latin: HashMap<String, String>,
    /// フラグ定義。
    pub(crate) flag_digit: FlagDef,
    pub(crate) flag_foreign_word: FlagDef,
    pub(crate) flag_capital: CapitalFlagDef,
    /// 外国語引用符（`[flags.foreign_quote]`）。開きから閉じまでは英語点字
    /// （`foreign_quote_reading_table`）で、順変換が書き、逆変換が読む。宣言が無ければ空。
    pub(crate) flag_foreign_quote: ForeignQuoteDef,
    /// 文字として扱う記号の後（`[flags.letter]`）。宣言が無ければ空。
    pub(crate) flag_letter: LetterDef,
    /// クラス遷移 (from, to) → 挿入する点字スペース数。エントリ数は少ないため線形探索。
    pub(crate) transitions: Vec<(String, String, usize)>,
    /// 英語（UEB）の縮約テーブル。綴り（小文字 a–z）→ 縮約定義。
    /// 日本語テーブルでは空。[`EnglishTranslator`](crate::EnglishTranslator) が参照する。
    pub(crate) contractions: HashMap<String, Contraction>,
    /// shortform（略字）を語中でも使ってよい語の allowlist（UEB Appendix 1）。
    /// 縮約を持たないテーブル（grade 1）・日本語テーブルでは空。
    pub(crate) shortform_words: HashSet<String>,
    /// s / 's を付けても shortform を使わない例外語。
    pub(crate) shortform_plural_exceptions: HashSet<String>,
    /// grade 1 記号符（UEB `[indicators] grade1`）。数字直後の a–j に前置する。
    pub(crate) grade1_indicator: String,
    /// 大文字句符（UEB `[indicators] capital_passage`）。日本語テーブルでは空。
    pub(crate) capital_passage: String,
    /// 大文字終止符（UEB `[indicators] capital_terminator`）。日本語テーブルでは空。
    pub(crate) capital_terminator: String,
    /// grade 1 語符（UEB `[indicators] grade1_word`）。日本語テーブルでは空。
    pub(crate) grade1_word: String,
    /// 引用符（UEB `[quotes]`）。文字 → (開き, 閉じ) のセル。日本語テーブルでは空。
    pub(crate) quotes: HashMap<String, (String, String)>,
    /// 区切り（形態素・音節）を持つ語（小文字）→ 区切りの文字オフセット（昇順）。
    /// ここを跨ぐ縮約は使わない。日本語テーブルでは空。
    pub(crate) division_boundaries: HashMap<String, Vec<usize>>,
}

// ============================================================
// 埋め込みテーブルカタログ
// ============================================================

const TOML_GRADE1: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tables/japanese_grade1.toml"
));

const TOML_NOCONVERSION: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tables/japanese_no_conversion.toml"
));

const TOML_UEB_GRADE2: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tables/english_ueb_grade2.toml"
));

const TOML_UEB_GRADE1: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tables/english_ueb_grade1.toml"
));

static EMBEDDED: LazyLock<Vec<Table>> = LazyLock::new(|| {
    vec![
        // [0] がデフォルト（Table::embedded）。日本語テーブルと英語テーブルを同じ
        // カタログに載せ、Japanese/English どちらの from_embedded_name も名前で引く。
        Table::from_toml(TOML_GRADE1).expect("grade1 TOML は有効"),
        Table::from_toml(TOML_NOCONVERSION).expect("noconversion TOML は有効"),
        Table::from_ueb_toml(TOML_UEB_GRADE2).expect("UEB grade2 TOML は有効"),
        Table::from_ueb_toml(TOML_UEB_GRADE1).expect("UEB grade1 TOML は有効"),
    ]
});

/// 組み込みテーブルの一覧を返す。最初のエントリがデフォルト（[`Table::embedded`]）。
pub fn embedded_tables() -> &'static [Table] {
    &EMBEDDED
}

/// 名前で組み込みテーブルを引く。TOML の `[metadata].name` と照合する。
pub fn embedded_table(name: &str) -> Option<Table> {
    EMBEDDED
        .iter()
        .find(|t| t.name.as_deref() == Some(name))
        .cloned()
}

/// 外国語引用符の中の英語点字の表（組み込みの UEB grade 1）。順変換と逆変換で同じものを使う。
///
/// 日本語の点字文書の外国語引用符の中は、縮約のない英語点字で書かれている
/// （issue #3 の実ファイル 4 つ・78 か所で縮約は一度も出てこない）。
pub(crate) fn foreign_quote_reading_table() -> &'static Table {
    EMBEDDED
        .iter()
        .find(|t| t.name.as_deref() == Some("english_ueb_grade1"))
        .expect("組み込みテーブルに english_ueb_grade1 がある")
}

impl Table {
    /// TOML 文字列からテーブルを構築する。
    pub fn from_toml(toml_str: &str) -> Result<Self> {
        let raw: RawBrailleFile = toml::from_str(toml_str)?;
        Self::from_raw(raw)
    }

    /// デフォルトの組み込みテーブル（日本語１級）を返す。
    pub fn embedded() -> Result<Self> {
        Ok(EMBEDDED[0].clone())
    }

    /// ファイルから（日本語スキーマの）テーブルを読み込む。
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let toml_str = std::fs::read_to_string(path)?;
        Self::from_toml(&toml_str)
    }

    /// UEB（英語）スキーマの TOML 文字列からテーブルを構築する。
    ///
    /// 英語の要素は共通フィールドへ写す（letters→`latin`, digits→`digit`,
    /// punctuation→`punct_latin`, 大文字符→`flag_capital`, 数符→`flag_digit`, contractions）。
    /// 日本語側のフィールド（kana / punct_jp / foreign_word / transitions）は空になる。
    pub fn from_ueb_toml(toml_str: &str) -> Result<Self> {
        let raw: RawUeb = toml::from_str(toml_str)?;
        let punct_latin = raw
            .punctuation
            .into_iter()
            .map(|(k, braille)| {
                (
                    k,
                    PunctCell {
                        braille,
                        path: CLASS_PUNCT_LATIN.to_owned(),
                        back: true,
                    },
                )
            })
            .collect();
        Ok(Self {
            name: raw.metadata.name,
            displayname: raw.metadata.displayname,
            kana_compound: HashMap::new(),
            kana_single: HashMap::new(),
            punct_jp: HashMap::new(),
            punct_latin,
            digit: raw.digits,
            latin: raw.letters,
            flag_digit: FlagDef {
                entry_prefix: raw.indicators.number,
                ..FlagDef::default()
            },
            flag_foreign_word: FlagDef::default(),
            flag_foreign_quote: ForeignQuoteDef::default(),
            flag_letter: LetterDef::default(),
            flag_capital: CapitalFlagDef {
                entry_prefix: raw.indicators.capital,
                double_entry_prefix: raw.indicators.capital_word,
            },
            transitions: Vec::new(),
            contractions: parse_contractions(raw.contractions)?,
            shortform_words: raw.shortforms.words.into_iter().collect(),
            shortform_plural_exceptions: raw.shortforms.plural_exceptions.into_iter().collect(),
            grade1_indicator: raw.indicators.grade1,
            capital_passage: raw.indicators.capital_passage,
            capital_terminator: raw.indicators.capital_terminator,
            grade1_word: raw.indicators.grade1_word,
            division_boundaries: parse_divisions(raw.divisions.boundaries)?,
            quotes: raw
                .quotes
                .into_iter()
                .map(|(k, q)| (k, (q.open, q.close)))
                .collect(),
        })
    }

    /// UEB（英語）スキーマのファイルからテーブルを読み込む。
    pub fn from_ueb_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let toml_str = std::fs::read_to_string(path)?;
        Self::from_ueb_toml(&toml_str)
    }

    fn from_raw(raw: RawBrailleFile) -> Result<Self> {
        let declared = raw.table.punct.classes;
        // 予約名（none/kana/digit/latin/punct）を意味クラスとして宣言していないか検証
        if let Some(reserved) = declared
            .iter()
            .find(|c| RESERVED_CLASSES.contains(&c.as_str()))
        {
            return Err(Error::Validation(format!(
                "[table.punct] classes: \"{reserved}\" は予約名のため宣言できません"
            )));
        }

        let punct_jp = build_punct_cells(CLASS_PUNCT_JP, "jp", raw.table.punct.jp, &declared)?;
        let punct_latin =
            build_punct_cells(CLASS_PUNCT_LATIN, "latin", raw.table.punct.latin, &declared)?;
        let transitions = parse_transitions(raw.transitions, &declared)?;
        // 逆変換で日本語の文脈ではかなと punct.jp と 2 セル以上の punct.latin を、
        // 英字の文脈ではラテン文字と punct.latin を一緒に引くので、その範囲で点字が
        // 重ならないこと
        let back_kana: Vec<(&str, &str)> = raw
            .table
            .kana
            .single
            .iter()
            .chain(&raw.table.kana.compound)
            .filter(|(_, cell)| cell.back)
            .map(|(ch, cell)| (ch.as_str(), cell.braille.as_str()))
            .collect();
        let back_latin: Vec<(&str, &str)> = raw
            .table
            .latin
            .iter()
            .map(|(ch, braille)| (ch.as_str(), braille.as_str()))
            .collect();
        check_back_overlaps(
            "jp",
            punct_jp
                .iter()
                .chain(punct_latin.iter().filter(|(_, cell)| cell.is_multi_cell())),
            &back_kana,
        )?;
        check_back_overlaps("latin", &punct_latin, &back_latin)?;
        check_foreign_quote(&raw.flags.foreign_quote, &punct_jp, &back_kana)?;

        Ok(Self {
            name: raw.metadata.name,
            displayname: raw.metadata.displayname,
            kana_compound: raw.table.kana.compound,
            kana_single: raw.table.kana.single,
            punct_jp,
            punct_latin,
            digit: raw.table.digit,
            latin: raw.table.latin,
            flag_digit: raw.flags.digit,
            flag_foreign_word: raw.flags.foreign_word,
            flag_capital: raw.flags.capital,
            flag_foreign_quote: raw.flags.foreign_quote,
            flag_letter: raw.flags.letter,
            transitions,
            // 日本語テーブルは縮約・shortform・形態素境界を持たない
            contractions: HashMap::new(),
            shortform_words: HashSet::new(),
            shortform_plural_exceptions: HashSet::new(),
            grade1_indicator: String::new(),
            capital_passage: String::new(),
            capital_terminator: String::new(),
            grade1_word: String::new(),
            division_boundaries: HashMap::new(),
            quotes: HashMap::new(),
        })
    }

    /// クラスパス `from` から `to` への遷移で挿入する点字スペース数。
    ///
    /// - 各遷移ルールの両側パターンが `from` / `to` に**プレフィックス一致**するものを集める
    /// - 特異度（両側パターンのセグメント数の合計）が最大のルールが勝つ
    ///   （完全一致は深いパスなので必ずワイルドカードより優先される）
    /// - 同特異度で複数当たったら値の **max**
    ///   （例: `"punct.jp.stop -> *" = 2` と `"* -> punct.jp.inline" = 1` が同時に当たる
    ///   「。→」は max の 2）
    /// - どれも当たらなければ 0
    pub(crate) fn transition_spaces(&self, from: &str, to: &str) -> usize {
        let mut best_spec: Option<usize> = None;
        let mut best_val: usize = 0;
        for (pf, pt, n) in &self.transitions {
            if !pattern_matches(pf, from) || !pattern_matches(pt, to) {
                continue;
            }
            let spec = pattern_spec(pf) + pattern_spec(pt);
            match best_spec {
                Some(b) if spec < b => {}
                Some(b) if spec == b => best_val = best_val.max(*n),
                _ => {
                    best_spec = Some(spec);
                    best_val = *n;
                }
            }
        }
        best_val
    }

    /// クラスパス `from` を起点とする遷移で挿入されうる最大スペース数。
    /// 逆変換（backtranslator）が記号の直後のスペースを吸収する上限として使う。
    ///
    /// この記号自身が原因で挿入されるスペースだけを数えるため、from 側が
    /// match-all（`*`）のルールは除外する（それらは「後続の to が原因」であって
    /// この記号のトレイリングではない。例: `"* -> punct.jp.inline"` は … の前の
    /// スペースであり、直前がどの記号でも起きるので開き括弧のトレイリングにしない）。
    pub(crate) fn max_transition_spaces_from(&self, from: &str) -> usize {
        self.transitions
            .iter()
            .filter(|(pf, _, _)| !pf.is_empty() && pattern_matches(pf, from))
            .map(|&(_, _, n)| n)
            .max()
            .unwrap_or(0)
    }
}

/// 遷移パターン `pat`（正規化済み: `*` は空文字列、`X.*` は `X` に短縮済み）が
/// クラスパス `class` にセグメント単位でプレフィックス一致するか。
fn pattern_matches(pat: &str, class: &str) -> bool {
    if pat.is_empty() {
        return true; // match-all（元 "*"）
    }
    class == pat || class.starts_with(pat) && class[pat.len()..].starts_with('.')
}

/// 遷移パターンの特異度＝セグメント数（match-all は 0）。
fn pattern_spec(pat: &str) -> usize {
    if pat.is_empty() {
        0
    } else {
        pat.split('.').count()
    }
}

/// UEB `[contractions]` をパース・検証して綴り → [`Contraction`] のマップにする。
/// 綴りは小文字 a–z、position は既知名、initial_stems も小文字 a–z のみ。
fn parse_contractions(
    raw: HashMap<String, RawContraction>,
) -> Result<HashMap<String, Contraction>> {
    let mut out = HashMap::with_capacity(raw.len());
    for (spelling, rc) in raw {
        if !spelling.chars().all(|c| c.is_ascii_lowercase()) {
            return Err(Error::Validation(format!(
                "[contractions] \"{spelling}\": 綴りは小文字 a-z のみ"
            )));
        }
        if rc.positions.is_empty() {
            return Err(Error::Validation(format!(
                "[contractions] \"{spelling}\": positions が空です"
            )));
        }
        let mut positions = Vec::with_capacity(rc.positions.len());
        for p in &rc.positions {
            let pos = match p.as_str() {
                "always" => Position::Always,
                "noninitial" => Position::NonInitial,
                "initial" => Position::Initial,
                "medial" => Position::Medial,
                "wordsign" => Position::Wordsign,
                other => {
                    return Err(Error::Validation(format!(
                        "[contractions] \"{spelling}\": position \"{other}\" は \
                         always/noninitial/initial/medial/wordsign のいずれか"
                    )));
                }
            };
            positions.push(pos);
        }
        for stem in &rc.initial_stems {
            if !stem.chars().all(|c| c.is_ascii_lowercase()) {
                return Err(Error::Validation(format!(
                    "[contractions] \"{spelling}\": initial_stems \"{stem}\" は小文字 a-z のみ"
                )));
            }
        }
        let free = match rc.free.as_deref() {
            None => None,
            Some("anywhere") => Some(FreeScope::Anywhere),
            Some("initial") => Some(FreeScope::Initial),
            Some(other) => {
                return Err(Error::Validation(format!(
                    "[contractions] \"{spelling}\": free \"{other}\" は anywhere/initial のいずれか"
                )));
            }
        };
        out.insert(
            spelling,
            Contraction {
                cell: rc.cell,
                positions,
                lower: rc.lower,
                initial_stems: rc.initial_stems,
                shortform: rc.shortform,
                free,
                not_before_vowel: rc.not_before_vowel,
                not_after: rc.not_after,
                avoid_lower_punct: rc.avoid_lower_punct,
                needs_upper_dot: rc.needs_upper_dot,
            },
        );
    }
    Ok(out)
}

/// UEB `[divisions] boundaries` をパースする。`"mis|hap"` → `("mishap", [3])`。
/// 綴りは小文字 a–z、`|` は1つ以上、語頭・語末には置けない。
fn parse_divisions(raw: Vec<String>) -> Result<HashMap<String, Vec<usize>>> {
    let mut out = HashMap::with_capacity(raw.len());
    for entry in raw {
        let mut word = String::new();
        let mut cuts = Vec::new();
        for c in entry.chars() {
            match c {
                '|' => cuts.push(word.chars().count()),
                c if c.is_ascii_lowercase() => word.push(c),
                other => {
                    return Err(Error::Validation(format!(
                        "[divisions] \"{entry}\": \"{other}\" は使えません（小文字 a-z と | のみ）"
                    )));
                }
            }
        }
        if cuts.is_empty() {
            return Err(Error::Validation(format!(
                "[divisions] \"{entry}\": 境界 | がありません"
            )));
        }
        if cuts.iter().any(|&b| b == 0 || b == word.chars().count()) {
            return Err(Error::Validation(format!(
                "[divisions] \"{entry}\": 境界 | を語頭・語末には置けません"
            )));
        }
        out.insert(word, cuts);
    }
    Ok(out)
}

/// `[table.punct.{section}]` のエントリからフルパス付き [`PunctCell`] を構築する。
/// セルの `class` は `declared`（`[table.punct] classes`）に宣言されていなければエラー。
/// パスは `prefix`（"punct.jp" / "punct.latin"）＋ class（あれば `.class`）。
fn build_punct_cells(
    prefix: &str,
    section: &str,
    map: HashMap<String, PunctEntry>,
    declared: &[String],
) -> Result<HashMap<String, PunctCell>> {
    let mut out = HashMap::with_capacity(map.len());
    for (key, entry) in map {
        let (braille, class, back) = entry.split();
        let path = match class {
            None => prefix.to_owned(),
            Some(c) => {
                if !declared.iter().any(|d| d == &c) {
                    return Err(Error::Validation(format!(
                        "[table.punct.{section}] \"{key}\": class \"{c}\" は \
                         [table.punct] classes に宣言されていません"
                    )));
                }
                format!("{prefix}.{c}")
            }
        };
        out.insert(
            key,
            PunctCell {
                braille,
                path,
                back,
            },
        );
    }
    Ok(out)
}

/// 逆変換で点字から戻す先が一つに決まるかを検証する。
///
/// 逆変換は `back` が true の記号を、同じ文脈で読む文字（日本語の記号と 2 セル以上の
/// 英字の記号ならかな、英字の記号ならラテン文字）と一緒に引く。同じ点字に戻し先が二つ以上あると決まらないので
/// エラーにする。採らない記号・かなには `back = false` を付ける。
/// `letters` は一緒に引くかな・ラテン文字の（文字, 点字）で、逆変換で戻すものだけを渡す。
///
/// - 開き括弧と閉じ括弧が一つずつ同じ点字を持つ組（「」＝⠤）は、開いているかどうかで
///   決まるので許す。
/// - 点字スペースを含むもの（語境界スペース・全角スペース）は、逆変換ではスペースとして
///   扱うので除く。
fn check_back_overlaps<'a>(
    section: &str,
    punct: impl IntoIterator<Item = (&'a String, &'a PunctCell)>,
    letters: &[(&str, &str)],
) -> Result<()> {
    let has_space = |b: &str| b.contains(BRAILLE_SPACE);
    // 点字 → (文字, 意味クラス)。文字の並びはエラーメッセージを決まった順にするため
    let mut by_braille: BTreeMap<&str, Vec<(&str, Option<&str>)>> = BTreeMap::new();
    for &(ch, braille) in letters {
        if !has_space(braille) {
            by_braille.entry(braille).or_default().push((ch, None));
        }
    }
    for (ch, cell) in punct {
        if cell.back && !has_space(&cell.braille) {
            let class = cell.path.rsplit('.').next();
            by_braille
                .entry(&cell.braille)
                .or_default()
                .push((ch, class));
        }
    }
    for (braille, mut chars) in by_braille {
        if chars.len() < 2 {
            continue;
        }
        let is_bracket_pair = chars.len() == 2
            && chars.iter().any(|c| c.1 == Some(CLASS_OPEN))
            && chars.iter().any(|c| c.1 == Some(CLASS_CLOSE));
        if is_bracket_pair {
            continue;
        }
        chars.sort();
        let names: Vec<&str> = chars.iter().map(|c| c.0).collect();
        return Err(Error::Validation(format!(
            "[table.punct.{section}] 点字 \"{braille}\" から戻す先が重なっています（{}）。\
             戻さない文字に back = false を付けてください",
            names.join(" ")
        )));
    }
    Ok(())
}

/// 外国語引用符（`[flags.foreign_quote]`）を確かめる。
///
/// 開き・閉じはそれぞれ 1 セル。開きは日本語の文脈でかなや記号として読まれては困るので、
/// かな・`[table.punct.jp]`（どちらも逆変換で戻すもの）の点字と同じであってはいけない。
/// 宣言していなければ（開きが空なら）何もしない。
fn check_foreign_quote(
    quote: &ForeignQuoteDef,
    punct_jp: &HashMap<String, PunctCell>,
    kana: &[(&str, &str)],
) -> Result<()> {
    if quote.entry_prefix.is_empty() {
        return Ok(());
    }
    let one_cell = |s: &str| s.chars().count() == 1 && !s.contains(BRAILLE_SPACE);
    if !one_cell(&quote.entry_prefix) || !one_cell(&quote.exit_suffix) {
        return Err(Error::Validation(format!(
            "[flags.foreign_quote] 開き（entry_prefix = \"{}\"）と閉じ（exit_suffix = \"{}\"）は\
             それぞれ点字 1 セルにしてください",
            quote.entry_prefix, quote.exit_suffix
        )));
    }
    let open = quote.entry_prefix.as_str();
    let clash = kana
        .iter()
        .find(|(_, braille)| *braille == open)
        .map(|&(ch, _)| ch)
        .or_else(|| {
            punct_jp
                .iter()
                .find(|(_, cell)| cell.back && cell.braille == open)
                .map(|(ch, _)| ch.as_str())
        });
    if let Some(ch) = clash {
        return Err(Error::Validation(format!(
            "[flags.foreign_quote] 開き \"{open}\" が「{ch}」の点字と同じです。\
             日本語の文脈で見分けられません"
        )));
    }
    Ok(())
}

/// `[transitions]` のキー `"A -> B"` をパースして検証・正規化する。
/// 両側はクラスパスのプレフィックス（`kana` / `punct.jp` / `punct.jp.stop` …）か
/// ワイルドカード `*`（片側のみ）。`X.*` は `X` に短縮、`*` は空文字列に正規化する。
fn parse_transitions(
    raw: HashMap<String, usize>,
    declared: &[String],
) -> Result<Vec<(String, String, usize)>> {
    // 有効なパスプレフィックスの集合を作る（typo 検出用）。
    let mut allowed: Vec<String> = vec![
        CLASS_NONE.into(),
        CLASS_KANA.into(),
        CLASS_DIGIT.into(),
        CLASS_LATIN.into(),
        CLASS_LATIN_QUOTE.into(),
        "punct".into(),
        CLASS_PUNCT_JP.into(),
        CLASS_PUNCT_LATIN.into(),
    ];
    for c in declared {
        allowed.push(format!("{CLASS_PUNCT_JP}.{c}"));
        allowed.push(format!("{CLASS_PUNCT_LATIN}.{c}"));
    }

    let mut out = Vec::with_capacity(raw.len());
    for (key, spaces) in raw {
        let Some((from, to)) = key.split_once("->") else {
            return Err(Error::Validation(format!(
                "[transitions] \"{key}\": キーは \"クラス名 -> クラス名\" の形式で書いてください"
            )));
        };
        let from = normalize_pattern(from.trim());
        let to = normalize_pattern(to.trim());
        if from.is_empty() && to.is_empty() {
            return Err(Error::Validation(format!(
                "[transitions] \"{key}\": 両側をワイルドカード \"*\" にはできません"
            )));
        }
        for pat in [&from, &to] {
            if !pat.is_empty() && !allowed.iter().any(|a| a == pat) {
                return Err(Error::Validation(format!(
                    "[transitions] \"{key}\": クラス \"{pat}\" は予約構造クラス\
                     （kana/digit/latin/latin.quote/none/punct/punct.jp/punct.latin）でも \
                     [table.punct] classes 由来のパス（punct.jp.<class> 等）にもありません"
                )));
            }
        }
        out.push((from, to, spaces));
    }
    Ok(out)
}

/// 遷移パターンを内部表現に正規化する：`*` → 空文字列（match-all）、
/// 末尾 `.*` → 除去（`punct.*` は `punct` と同義）。
fn normalize_pattern(s: &str) -> String {
    if s == "*" {
        String::new()
    } else if let Some(prefix) = s.strip_suffix(".*") {
        prefix.to_owned()
    } else {
        s.to_owned()
    }
}

// ============================================================
// テスト
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_table_parses() {
        let table = Table::embedded().expect("埋め込み TOML がパースできること");
        assert!(!table.kana_single.is_empty(), "単音テーブルが空でない");
        assert!(!table.kana_compound.is_empty(), "複合音テーブルが空でない");
        assert!(!table.digit.is_empty(), "数字テーブルが空でない");
        assert!(!table.latin.is_empty(), "ラテン文字テーブルが空でない");
        assert!(!table.punct_jp.is_empty(), "日本語記号テーブルが空でない");
        assert!(!table.punct_latin.is_empty(), "ASCII記号テーブルが空でない");
    }

    #[test]
    fn embedded_table_metadata() {
        let table = Table::embedded().unwrap();
        assert_eq!(table.name.as_deref(), Some("japanese_grade1"));
        assert_eq!(table.displayname.as_deref(), Some("日本語１級"));
    }

    #[test]
    fn embedded_tables_list() {
        let tables = embedded_tables();
        assert!(tables.len() >= 2, "テーブルが2つ以上ある");
        assert!(
            tables
                .iter()
                .any(|t| t.name.as_deref() == Some("japanese_grade1"))
        );
        assert!(
            tables
                .iter()
                .any(|t| t.name.as_deref() == Some("japanese_no_conversion"))
        );
    }

    #[test]
    fn embedded_table_by_name() {
        let t = embedded_table("japanese_no_conversion").expect("noconversion テーブルが引ける");
        assert_eq!(t.displayname.as_deref(), Some("日本語無変換"));
    }

    #[test]
    fn spot_check_kana() {
        let table = Table::embedded().unwrap();
        assert_eq!(
            table.kana_single.get("ア").map(|s| s.braille.as_str()),
            Some("⠁")
        );
        assert_eq!(
            table.kana_single.get("ン").map(|s| s.braille.as_str()),
            Some("⠴")
        );
        assert_eq!(
            table.kana_single.get("ガ").map(|s| s.braille.as_str()),
            Some("⠐⠡")
        );
        assert_eq!(
            table.kana_compound.get("キャ").map(|s| s.braille.as_str()),
            Some("⠈⠡")
        );
        assert_eq!(
            table.kana_compound.get("ジョ").map(|s| s.braille.as_str()),
            Some("⠘⠺")
        );
    }

    #[test]
    fn spot_check_punct() {
        let table = Table::embedded().unwrap();

        // 日本語記号（フルパス = 構造接頭辞 + 意味クラス）
        let cell = table.punct_jp.get("。").unwrap();
        assert_eq!(cell.braille.as_str(), "⠲");
        assert_eq!(cell.path.as_str(), "punct.jp.stop");
        let cell2 = table.punct_jp.get("、").unwrap();
        assert_eq!(cell2.braille.as_str(), "⠰");
        assert_eq!(cell2.path.as_str(), "punct.jp.pause");

        // ASCII 記号（"." "-" は class なし = 構造パスのみ）
        let cell3 = table.punct_latin.get(".").unwrap();
        assert_eq!(cell3.braille.as_str(), "⠲");
        assert_eq!(cell3.path.as_str(), "punct.latin");
        let cell4 = table.punct_latin.get("-").unwrap();
        assert_eq!(cell4.braille.as_str(), "⠤");
        assert_eq!(cell4.path.as_str(), "punct.latin");
    }

    #[test]
    fn punct_classes() {
        let table = Table::embedded().unwrap();
        for key in ["。", "！", "？"] {
            let cell = table.punct_jp.get(key).unwrap();
            assert_eq!(cell.path.as_str(), "punct.jp.stop", "path of {key}");
        }
        for key in ["、", "・"] {
            let cell = table.punct_jp.get(key).unwrap();
            assert_eq!(cell.path.as_str(), "punct.jp.pause", "path of {key}");
        }
        for key in ["→", "←", "…"] {
            let cell = table.punct_jp.get(key).unwrap();
            assert_eq!(cell.path.as_str(), "punct.jp.inline", "path of {key}");
        }
    }

    /// 検証テスト用の最小 TOML。`punct` に `[table.punct]` 以下のセクションを渡す。
    fn minimal_toml(punct: &str) -> String {
        format!(
            r#"
[flags.digit]
[flags.foreign_word]
[flags.capital]

[table.kana.compound]
[table.kana.single]

{punct}

[table.digit]
[table.latin]
"#
        )
    }

    #[test]
    fn back_overlap_is_rejected() {
        // 同じ点字に戻す先が二つあると、逆変換でどちらに戻すか決まらない
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["inline"]
[table.punct.jp]
"●" = { braille = "⠐⠵", class = "inline" }
"○" = { braille = "⠐⠵", class = "inline" }
[table.punct.latin]
"#,
        );
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
        assert!(err.to_string().contains("○ ●"), "{err}");
    }

    #[test]
    fn back_overlap_between_jp_and_multi_cell_latin_is_rejected() {
        // 2 セル以上の英字の記号は、日本語の文脈でも引く
        let toml = |back: &str| {
            minimal_toml(&format!(
                r##"
[table.punct]
[table.punct.jp]
"＃" = {{ braille = "⠰⠩", back = {back} }}
[table.punct.latin]
"#" = "⠰⠩"
"##
            ))
        };
        let err = Table::from_toml(&toml("true")).unwrap_err();
        assert!(err.to_string().contains("# ＃"), "{err}");
        Table::from_toml(&toml("false")).expect("全角に back = false があれば通る");
    }

    #[test]
    fn back_false_settles_overlap() {
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["inline"]
[table.punct.jp]
"●" = { braille = "⠐⠵", class = "inline", back = false }
"○" = { braille = "⠐⠵", class = "inline" }
[table.punct.latin]
"#,
        );
        let table = Table::from_toml(&toml).expect("戻さない側に back = false があれば通る");
        assert!(!table.punct_jp["●"].back);
        assert!(table.punct_jp["○"].back);
    }

    #[test]
    fn bracket_pair_may_share_braille() {
        // 開き括弧と閉じ括弧が一つずつなら、開いているかどうかで決まる
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["open", "close"]
[table.punct.jp]
"「" = { braille = "⠤", class = "open" }
"」" = { braille = "⠤", class = "close" }
[table.punct.latin]
"#,
        );
        Table::from_toml(&toml).expect("開き・閉じの組は重なってよい");
    }

    #[test]
    fn back_overlap_with_kana_is_rejected() {
        // 日本語の文脈ではかなと一緒に引くので、かなと重なる記号も決まらない。
        // （[table.punct] より前の行は minimal_toml の [table.kana.single] に入る）
        let toml = minimal_toml(
            r#"
"ヤ" = "⠌"
[table.punct]
classes = ["pause"]
[table.punct.jp]
"／" = { braille = "⠌", class = "pause" }
[table.punct.latin]
"#,
        );
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(err.to_string().contains("ヤ"), "{err}");
    }

    /// 外国語引用符を宣言した最小テーブル。`kana` は [table.kana.single] に入る行。
    fn quote_toml(kana: &str, open: &str, close: &str) -> String {
        minimal_toml(&format!(
            r#"
{kana}
[flags.foreign_quote]
entry_prefix = "{open}"
exit_suffix = "{close}"
[table.punct]
[table.punct.jp]
[table.punct.latin]
"#
        ))
    }

    #[test]
    fn foreign_quote_is_optional() {
        let table = Table::from_toml(&minimal_toml(
            "[table.punct]\n[table.punct.jp]\n[table.punct.latin]",
        ))
        .unwrap();
        assert!(table.flag_foreign_quote.entry_prefix.is_empty());
        let table = Table::from_toml(&quote_toml("", "⠦", "⠴")).unwrap();
        assert_eq!(table.flag_foreign_quote.entry_prefix, "⠦");
        assert_eq!(table.flag_foreign_quote.exit_suffix, "⠴");
    }

    #[test]
    fn foreign_quote_must_be_one_cell_each() {
        let err = Table::from_toml(&quote_toml("", "⠠⠦", "⠴")).unwrap_err();
        assert!(err.to_string().contains("1 セル"), "{err}");
        let err = Table::from_toml(&quote_toml("", "⠦", "")).unwrap_err();
        assert!(err.to_string().contains("1 セル"), "{err}");
    }

    #[test]
    fn foreign_quote_open_must_not_be_kana() {
        // 開きがかなと同じ点字だと、日本語の文脈で見分けられない
        let err = Table::from_toml(&quote_toml(r#""ア" = "⠁""#, "⠁", "⠴")).unwrap_err();
        assert!(err.to_string().contains("ア"), "{err}");
    }

    #[test]
    fn class_validation_accepts_declared_names() {
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop", "pause"]
[table.punct.jp]
"。" = { braille = "⠲", class = "stop" }
"、" = { braille = "⠰", class = "pause" }
[table.punct.latin]
"#,
        );
        Table::from_toml(&toml).expect("宣言済みクラスは通る");
    }

    #[test]
    fn class_validation_catches_typo_in_class() {
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop"]
[table.punct.jp]
"。" = { braille = "⠲", class = "stpo" }
[table.punct.latin]
"#,
        );
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
        assert!(err.to_string().contains("stpo"), "{err}");
    }

    #[test]
    fn punct_entry_rejects_unknown_field() {
        // 旧形式の trailing などの不明フィールドはロードエラーになる（typo・旧テーブル検出）
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop"]
[table.punct.jp]
"。" = { braille = "⠲", trailing = 2, class = "stop" }
[table.punct.latin]
"#,
        );
        assert!(Table::from_toml(&toml).is_err());
    }

    #[test]
    fn class_validation_requires_declaration() {
        // classes 宣言なしで class を使うとエラー（暗黙の語彙は認めない）
        let toml = minimal_toml(
            r#"
[table.punct.jp]
"。" = { braille = "⠲", class = "stop" }
[table.punct.latin]
"#,
        );
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
    }

    #[test]
    fn class_validation_rejects_reserved_none() {
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop", "none"]
[table.punct.jp]
[table.punct.latin]
"#,
        );
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
        assert!(err.to_string().contains("予約名"), "{err}");
    }

    #[test]
    fn class_validation_rejects_reserved_table_class() {
        // "kana" / "digit" / "latin" はテーブル所属から暗黙に決まる予約名
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop", "kana"]
[table.punct.jp]
[table.punct.latin]
"#,
        );
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
        assert!(err.to_string().contains("予約名"), "{err}");
    }

    // --- [transitions] ---

    #[test]
    fn embedded_transitions() {
        let table = Table::embedded().unwrap();
        // 文字種境界（かな⇄英字のスペースは仮名の段階で入れるので、テーブルでは宣言しない）
        assert_eq!(table.transition_spaces("kana", "latin"), 0);
        assert_eq!(table.transition_spaces("latin", "kana"), 0);
        assert_eq!(
            table.transition_spaces("kana", "digit"),
            0,
            "未宣言ペアは 0"
        );
        assert_eq!(table.transition_spaces("latin.quote", "kana"), 0);
        assert_eq!(table.transition_spaces("kana", "latin.quote"), 0);
        // 英文句読点→かな（Hello.こんにちは の分割）
        assert_eq!(table.transition_spaces("punct.latin.stop", "kana"), 1);
        assert_eq!(
            table.transition_spaces("punct.latin.stop", "digit"),
            0,
            "3.14 は分割しない"
        );
        // 記号のあと（プレフィックスのワイルドカード）
        assert_eq!(table.transition_spaces("punct.jp.stop", "kana"), 2);
        assert_eq!(
            table.transition_spaces("punct.jp.stop", "punct.jp.stop"),
            0,
            "明示 0 で抑制"
        );
        assert_eq!(
            table.transition_spaces("punct.jp.stop", "punct.jp.close"),
            0
        );
        assert_eq!(table.transition_spaces("punct.jp.pause", "kana"), 1);
        // 前後一マスの記号（両ワイルドカードの max）
        assert_eq!(table.transition_spaces("kana", "punct.jp.inline"), 1);
        assert_eq!(table.transition_spaces("punct.jp.inline", "kana"), 1);
        assert_eq!(
            table.transition_spaces("punct.jp.stop", "punct.jp.inline"),
            2,
            "max(2, 1)"
        );
        // 逆変換用の上限
        assert_eq!(table.max_transition_spaces_from("punct.jp.stop"), 2);
        assert_eq!(table.max_transition_spaces_from("punct.jp.pause"), 1);
        assert_eq!(table.max_transition_spaces_from("punct.jp.open"), 0);
    }

    #[test]
    fn transitions_wildcard_resolution() {
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop", "inline"]
[table.punct.jp]
[table.punct.latin]
"#,
        ) + r#"
[transitions]
"punct.jp.stop -> *" = 2
"punct.jp.stop -> punct.jp.stop" = 0
"* -> punct.jp.inline" = 1
"punct.jp.stop -> punct.jp.inline" = 5
"#;
        let table = Table::from_toml(&toml).unwrap();
        assert_eq!(
            table.transition_spaces("punct.jp.stop", "kana"),
            2,
            "from 側 *"
        );
        assert_eq!(
            table.transition_spaces("kana", "punct.jp.inline"),
            1,
            "to 側 *"
        );
        assert_eq!(
            table.transition_spaces("punct.jp.stop", "punct.jp.stop"),
            0,
            "完全一致の明示 0"
        );
        assert_eq!(
            table.transition_spaces("punct.jp.stop", "punct.jp.inline"),
            5,
            "深いパス（完全一致）はワイルドカードより優先"
        );
        assert_eq!(table.transition_spaces("kana", "latin"), 0);
    }

    #[test]
    fn transitions_prefix_and_specificity_override() {
        // 一般則 punct.jp.* -> kana = 1 に、特定の punct.jp.stop -> kana = 2 を重ねる。
        // 階層クラスの主目的（デフォルト＋例外）が第一級で書けることの確認。
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop", "pause"]
[table.punct.jp]
[table.punct.latin]
"#,
        ) + r#"
[transitions]
"punct.jp.* -> kana" = 1
"punct.jp.stop -> kana" = 2
"#;
        let table = Table::from_toml(&toml).unwrap();
        // 一般則（プレフィックス punct.jp が pause に一致）
        assert_eq!(table.transition_spaces("punct.jp.pause", "kana"), 1);
        // 深い方が勝つ（特異度 3+1 > 2+1）
        assert_eq!(table.transition_spaces("punct.jp.stop", "kana"), 2);
        // punct.* も punct.jp.* と同様にプレフィックス一致する
        assert_eq!(table.transition_spaces("punct.latin", "latin"), 0, "未宣言");
    }

    #[test]
    fn transitions_accept_dotstar_sugar() {
        // "punct.*" は "punct" と同義（末尾 .* は読みやすさのための別表記）
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop"]
[table.punct.jp]
[table.punct.latin]
"#,
        ) + r#"
[transitions]
"punct.* -> kana" = 1
"#;
        let table = Table::from_toml(&toml).unwrap();
        assert_eq!(table.transition_spaces("punct.jp.stop", "kana"), 1);
        assert_eq!(table.transition_spaces("punct.latin", "kana"), 1);
        assert_eq!(table.transition_spaces("kana", "kana"), 0);
    }

    #[test]
    fn transitions_reject_double_wildcard() {
        let toml = minimal_toml(
            r#"
[table.punct]
[table.punct.jp]
[table.punct.latin]
"#,
        ) + r#"
[transitions]
"* -> *" = 1
"#;
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
    }

    #[test]
    fn transitions_parse_and_validate() {
        let toml = minimal_toml(
            r#"
[table.punct]
classes = ["stop"]
[table.punct.jp]
[table.punct.latin]
"#,
        ) + r#"
[transitions]
"kana -> latin" = 1
"latin -> punct.jp.stop" = 2
"#;
        let table = Table::from_toml(&toml).unwrap();
        assert_eq!(table.transition_spaces("kana", "latin"), 1);
        assert_eq!(table.transition_spaces("latin", "punct.jp.stop"), 2);
        assert_eq!(table.transition_spaces("punct.jp.stop", "latin"), 0);
    }

    #[test]
    fn transitions_reject_unknown_class() {
        let toml = minimal_toml(
            r#"
[table.punct]
[table.punct.jp]
[table.punct.latin]
"#,
        ) + r#"
[transitions]
"kana -> ltain" = 1
"#;
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
        assert!(err.to_string().contains("ltain"), "{err}");
    }

    #[test]
    fn transitions_reject_malformed_key() {
        let toml = minimal_toml(
            r#"
[table.punct]
[table.punct.jp]
[table.punct.latin]
"#,
        ) + r#"
[transitions]
"kana latin" = 1
"#;
        let err = Table::from_toml(&toml).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{err}");
        assert!(err.to_string().contains("形式"), "{err}");
    }

    #[test]
    fn spot_check_digit_and_latin() {
        let table = Table::embedded().unwrap();
        assert_eq!(table.digit.get("0").map(|s| s.as_str()), Some("⠚"));
        assert_eq!(table.digit.get("５").map(|s| s.as_str()), Some("⠑"));
        assert_eq!(table.latin.get("a").map(|s| s.as_str()), Some("⠁"));
        assert_eq!(table.latin.get("z").map(|s| s.as_str()), Some("⠵"));
    }

    #[test]
    fn ueb_grade2_has_grade1_indicator_and_morphemes() {
        let table = embedded_table("english_ueb_grade2").expect("UEB grade2 テーブルがある");
        assert_eq!(table.grade1_indicator, "⠰");
        // "mis|hap" → 語 "mishap" の境界オフセット [3]
        assert_eq!(table.division_boundaries.get("mishap"), Some(&vec![3]));
    }

    #[test]
    fn division_boundary_validation() {
        let cut = |entries: &str| {
            Table::from_ueb_toml(&format!(
                "[metadata]\nname = \"t\"\n\
                 [indicators]\ncapital = \"⠠\"\ncapital_word = \"⠠⠠\"\nnumber = \"⠼\"\n\
                 [letters]\na = \"⠁\"\n[digits]\n\"1\" = \"⠁\"\n[punctuation]\n\
                 [divisions]\nboundaries = [{entries}]\n"
            ))
        };
        assert!(cut("\"mis|hap\"").is_ok());
        assert!(cut("\"mishap\"").is_err()); // 境界 | が無い
        assert!(cut("\"|mishap\"").is_err()); // 語頭には置けない
        assert!(cut("\"mishap|\"").is_err()); // 語末には置けない
        assert!(cut("\"Mis|hap\"").is_err()); // 小文字 a-z のみ
    }

    #[test]
    fn flag_digit_defined() {
        let table = Table::embedded().unwrap();
        assert_eq!(table.flag_digit.entry_prefix, "⠼");
        assert_eq!(table.flag_digit.explicit_exit, "⠤");
        assert!(table.flag_digit.exempt_chars.contains(&".".to_string()));
    }
}
