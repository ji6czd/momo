use crate::table::{
    CLASS_CLOSE, CLASS_OPEN, PunctCell, foreign_quote_reading_table, is_letter_class,
};
use crate::{Result, Table};
use std::collections::{BTreeMap, HashMap, HashSet};

const SPACE: char = '⠀'; // U+2800 点字スペース
const DECIMAL_CELL: char = '⠲'; // 数字モード中の小数点
const COMMA_CELL: char = '⠄'; // 数字モード中の桁区切り

/// 逆引きする点字の最大セル数。これより長い記号は逆引きしない。
const MAX_SEQ: usize = 4;
/// 確定を待って保留できるセル数。長い点字は一つ手前（`MAX_SEQ - 1`）まで、括弧は
/// 後ろに続く空白の先を見るのでそれより長く待つ（[`toggle_side`]）。
const MAX_PENDING: usize = 8;
/// 括弧の中がこの数以上の空白だけなら、後ろに何が来ても空の括弧（試験問題の空欄など）。
/// 閉じ括弧と次の開き括弧の間は、これほどあけない。
const EMPTY_BRACKET_BLANKS: usize = 3;

// ============================================================
// 逆引きできない文字の扱い
// ============================================================

/// 逆変換で、テーブルから逆引きできない文字（点字以外の文字・未知の点字セル）の扱い。
///
/// 順変換の [`UnknownCharPolicy`](crate::UnknownCharPolicy) と対になる。両方を
/// `PassThrough` にすれば、順変換がそのまま残した文字が逆変換でもそのまま戻る
/// （FFI の整数値も 1＝PassThrough で揃えている）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BackTransUnknownCharPolicy {
    /// 出力しない（デフォルト）。逆変換の結果を使う側が、かな・数字・ラテン文字・
    /// 記号以外を想定しなくてよい。
    #[default]
    Drop,
    /// 元の文字をそのまま出力する（スクリーンリーダー用途）。順変換を PassThrough に
    /// した点字を逆変換しても、そのまま残した文字が落ちない。
    PassThrough,
}

// ============================================================
// 状態
// ============================================================

/// 文脈モード。点字のフラグは前置なので、状態は左→右に一方向にしか流れない。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// 通常（かな・日本語記号）。
    Normal,
    /// 数字モード（⠼ で開始）。
    Digit,
    /// 外来語モード（⠰ で開始）。
    Foreign,
    /// 外国語引用符の中（⠦ で開始、⠴ で終了）。英語点字で読む。
    Quote,
    /// 外国語引用符の中の数字（数符 ⠼ で開始）。
    QuoteDigit,
    /// 外国語引用符の閉じの直後。次がつなぎ符 ⠤ かどうかだけを見て、通常に戻る。
    QuoteEnd,
}

impl Mode {
    fn in_quote(self) -> bool {
        matches!(self, Mode::Quote | Mode::QuoteDigit)
    }
}

/// 外来語モード・外国語引用符の中の大文字状態。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Capital {
    /// 小文字。
    None,
    /// 次の 1 文字だけ大文字（⠠）。
    Single,
    /// 以降すべて大文字（⠠⠠）。外来語モードではモードの終わりまで、
    /// 外国語引用符の中では空白・英字でない記号・大文字終止符まで。
    Double,
    /// 大文字句符（⠠⠠⠠、外国語引用符の中）。大文字終止符まで大文字。
    Passage,
}

/// 逆点訳の途中状態。点字フラグ（数符・外字符・大文字符・外国語引用符）、
/// 確定を待っているセル、開いたままの括弧を引き継ぐ。
///
/// `Copy` なので呼び出し側（エディタ・キー入力）が各セル境界の状態を
/// そのまま保持・キャッシュできる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackTransState {
    mode: Mode,
    capital: Capital,
    /// 確定を待っているセル（先頭 `pending_len` 個）。続きが来れば複数セルのかな・記号
    /// （ガ＝⠐⠡、『＝⠰⠤、…＝⠂⠂⠂）になりうるもの。使わない要素は `'\0'`。
    pending: [char; MAX_PENDING],
    pending_len: u8,
    /// 直前の記号の trailing スペースとして読み飛ばすセル数。
    skip_spaces: u8,
    /// 開いたままの括弧。ビットは括弧の組ごと（[`Rev`] の `bit`）。
    open_pairs: u32,
    /// 直前が空白・行頭・開き括弧か。外国語引用符の開きは、ここか記号の直後
    /// （[`Self::after_symbol`]）にしか来ない。
    /// 閉じ括弧は、空の括弧（[`Self::empty_pair`]）でなければ、ここには来ない。
    word_start: bool,
    /// 直前が日本語の記号（# ～ ○ など）か。記号の後にあけずに続く英語も、
    /// 外国語引用符で始まる（#Twitter）。
    after_symbol: bool,
    /// 開いてから空白しか来ていない括弧のビット（なければ 0）。
    empty_pair: u32,
    /// 数字・外来語モードで、直前が数字・英字でなく記号（小数点など）か。
    /// 記号の後の ⠤ はつなぎ符でもハイフンでもない（2.「… のような番号の後の開き）。
    after_mark: bool,
    /// 通常モードで、直前が文字（かな・伏せ字）なら、その後のつなぎ符。文字の後に
    /// あけずにかなが続く ⠤ はつなぎ符（オ⠤レツ、モモ⠤チャン、○○⠤ヤマ）。
    after_letter: Option<char>,
}

impl Default for BackTransState {
    fn default() -> Self {
        Self {
            mode: Mode::Normal,
            capital: Capital::None,
            pending: ['\0'; MAX_PENDING],
            pending_len: 0,
            skip_spaces: 0,
            open_pairs: 0,
            word_start: true,
            after_symbol: false,
            empty_pair: 0,
            after_mark: false,
            after_letter: None,
        }
    }
}

impl BackTransState {
    /// 初期状態（行頭）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 確定を待っているセルが残っていない（行末で [`BrailleBackTranslator::flush`] が不要）か。
    pub fn is_settled(&self) -> bool {
        self.pending_len == 0
    }

    fn pending_cells(&self) -> &[char] {
        &self.pending[..self.pending_len as usize]
    }

    fn set_pending(&mut self, cells: &[char]) {
        self.pending = ['\0'; MAX_PENDING];
        self.pending[..cells.len()].copy_from_slice(cells);
        self.pending_len = cells.len() as u8;
    }
}

/// [`BrailleBackTranslator::step`] / [`BrailleBackTranslator::flush`] の結果。
#[derive(Debug, Clone)]
pub struct StepResult {
    /// このセルで確定した文字列。続きを待つセルなら空、拗音なら 2 文字になりうる。
    pub text: String,
    /// 更新後の状態。次の [`BrailleBackTranslator::step`] にそのまま渡す。
    pub state: BackTransState,
}

/// 点字セル範囲 → 復元文字列の対応（ガイド表示のアラインメント用）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackTransSegment {
    /// 対応する点字セルの範囲。半開区間 `[cell_start, cell_end)`、
    /// インデックスは `braille.chars()`（点字セル単位）に対応する。
    /// 点字以外の文字も 1 つと数える（コードポイント単位）。
    pub cell_start: usize,
    /// 範囲の終端（排他的）。
    pub cell_end: usize,
    /// このセル範囲が復元する文字列（空にはならない）。
    pub text: String,
}

/// [`BrailleBackTranslator::back_translate_aligned`] の結果。
#[derive(Debug, Clone)]
pub struct BackTransResult {
    /// 復元された全文（`segments` のテキストを連結したものと一致する）。
    pub text: String,
    /// 点字セル範囲 → 文字列のセグメント列。
    ///
    /// - 複数セルのかな・記号（ガ＝⠐⠡、『＝⠰⠤）は、そのセルすべてにまたがる 1 セグメント。
    /// - モードフラグ（数符・外字符）は後続文字のセグメントに吸収される。
    /// - 記号の trailing スペースは直前のセグメントに吸収される。
    /// - 逆引きできない文字（点字以外・未知のセル）は、
    ///   [`BackTransUnknownCharPolicy::PassThrough`] ならその文字だけのセグメントになる。
    ///   `Drop` なら後続文字のセグメントに吸収され、行末にあればどのセグメントにも属さない。
    pub segments: Vec<BackTransSegment>,
}

// ============================================================
// 逆引き表
// ============================================================

/// 点字（1 セル以上）から戻す先。
#[derive(Debug, Clone)]
enum Rev {
    /// かな・記号が一つに決まる。(文字列, 直後に読み飛ばすスペース数)
    Text(String, u8),
    /// 開き括弧と閉じ括弧が同じ点字（「」＝⠤、（）＝⠶）。開いたままなら閉じとして読む。
    Toggle {
        bit: u32,
        open: (String, u8),
        close: (String, u8),
    },
    /// 閉じ括弧が別の点字の開き括弧（『＝⠰⠤）。開いたことを覚える。
    Open { bit: u32, text: (String, u8) },
    /// 開き括弧が別の点字の閉じ括弧（』＝⠤⠆）。
    /// `gated` なら、対の開き括弧が開いたままのときだけ閉じとして読む。
    Close {
        bit: u32,
        text: (String, u8),
        gated: bool,
    },
}

impl Rev {
    /// 今の状態でこの点字に当ててよいか。
    fn is_active(&self, state: &BackTransState) -> bool {
        match self {
            Rev::Close {
                bit, gated: true, ..
            } => state.open_pairs & bit != 0,
            _ => true,
        }
    }

    /// 文字列を確定し、括弧の開閉と直後に読み飛ばすスペース数を `state` に書く。
    fn emit(&self, state: &mut BackTransState) -> String {
        let (text, trailing) = match self {
            Rev::Text(text, trailing) => (text, *trailing),
            Rev::Toggle { bit, .. } => {
                let side = if state.open_pairs & bit != 0 {
                    Side::Close
                } else {
                    Side::Open
                };
                return self.emit_side(side, state);
            }
            Rev::Open { bit, text } => {
                state.open_pairs |= bit;
                state.empty_pair = *bit;
                (&text.0, text.1)
            }
            Rev::Close { bit, text, .. } => {
                state.open_pairs &= !bit;
                (&text.0, text.1)
            }
        };
        state.skip_spaces = trailing;
        text.clone()
    }

    /// 開き・閉じが同じ点字（[`Rev::Toggle`]）を、`side` の側として確定する。
    fn emit_side(&self, side: Side, state: &mut BackTransState) -> String {
        let Rev::Toggle { bit, open, close } = self else {
            return self.emit(state);
        };
        let (text, trailing) = match side {
            Side::Open => {
                state.open_pairs |= bit;
                state.empty_pair = *bit;
                open
            }
            Side::Close => {
                state.open_pairs &= !bit;
                close
            }
        };
        state.skip_spaces = *trailing;
        text.clone()
    }
}

/// 括弧の開き・閉じ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Open,
    Close,
}

/// 開き・閉じが同じ点字の括弧 `rest[0]`（「」＝⠤、（）＝⠶）を、開き・閉じのどちらに読むか。
/// `bit` はその括弧のビット、`empty_pair` は開いてから空白しか来ていない括弧のビット。
///
/// 続きを見ないと決まらないときは 2 つ目の値が false で、1 つ目は入力がそこで
/// 終わる（または待てる長さを超えた）ときの読み方。
fn toggle_side(rest: &[char], bit: u32, empty_pair: u32, state: &BackTransState) -> (Side, bool) {
    // 開いてから空白しか来ていない → 空の括弧（⠶⠀⠶）の閉じ
    if empty_pair == bit {
        return (Side::Close, true);
    }
    let open = state.open_pairs & bit != 0;
    // 閉じ括弧の前はあけない（句読点の後でも）ので、空白・行頭の後は開き。
    // 開いたままのはずでも、その前のどこかで読み違えている。別の括弧を開いた直後
    // （`empty_pair` がある）だけは、その開きのほうが読み違いかもしれないので決めつけない
    if state.word_start && !(open && empty_pair != 0) {
        return match rest.get(1) {
            Some(_) => (Side::Open, true),
            // 入力の最後に開き括弧は来ない
            None => (Side::Close, false),
        };
    }
    if open {
        return (Side::Close, true);
    }
    // 文字の後で、開いていない。後ろが空白か入力の終わりなら、前の行・段落で開いた括弧の
    // 閉じ。ただし、空白だけをはさんで同じ括弧が閉じていれば、空の括弧の開き
    let blanks = rest[1..].iter().take_while(|&&c| c == SPACE).count();
    match rest.get(1 + blanks) {
        None => (Side::Close, false),
        Some(_) if blanks == 0 => (Side::Open, true),
        Some(&c) if c != rest[0] => (Side::Close, true),
        Some(_) if blanks >= EMPTY_BRACKET_BLANKS => (Side::Open, true),
        Some(_) => match rest.get(2 + blanks) {
            None => (Side::Open, false),
            Some(&SPACE) => (Side::Open, true),
            Some(_) => (Side::Close, true),
        },
    }
}

/// 開き・閉じが同じ括弧のセル（「」＝⠤、（）＝⠶）ごとに、そのセルを含む 2 セル以上の記号の
/// 点字と、その中でのセルの位置を集める（～＝⠤⠤、：＝⠠⠤、『＝⠰⠤、』＝⠤⠆、“＝⠐⠤、
/// {＝⠐⠶、【＝⠰⠶ など）。先を見て次の括弧を探すとき、これらの中のセルは括弧と数えない。
///
/// ただし、記号からそのセルを除いた前と後ろが、どちらも空か かな なら、括弧＋かなとも
/// 読めるので集めない（”＝⠤⠂ は 」＋ッ＝「ア」ッテ とも読める）。
fn build_toggle_parts(jp: &HashMap<Vec<char>, JpEntry>) -> HashMap<char, Vec<(Vec<char>, usize)>> {
    let is_letter = |cells: &[char]| jp.get(cells).is_some_and(|e| e.letter);
    let starts_with_letter = |cells: &[char]| (1..=cells.len()).any(|n| is_letter(&cells[..n]));
    let toggles: Vec<char> = jp
        .iter()
        .filter_map(|(key, e)| match (&key[..], &e.rev) {
            ([c], Rev::Toggle { .. }) => Some(*c),
            _ => None,
        })
        .collect();
    let mut parts: HashMap<char, Vec<(Vec<char>, usize)>> = HashMap::new();
    for (key, e) in jp {
        if !e.symbol || key.len() < 2 {
            continue;
        }
        for (i, c) in key.iter().enumerate() {
            if !toggles.contains(c) {
                continue;
            }
            let (before, after) = (&key[..i], &key[i + 1..]);
            let splits = (before.is_empty() || is_letter(before))
                && (after.is_empty() || starts_with_letter(after));
            if !splits {
                parts.entry(*c).or_default().push((key.clone(), i));
            }
        }
    }
    parts
}

/// 日本語の文脈で引く点字 1 つ分。
#[derive(Debug, Clone)]
struct JpEntry {
    rev: Rev,
    /// 記号（`[table.punct.jp]`）なら true、かななら false。
    /// 複数セルの記号は数字・外来語モードの途中でも当てる（そこでモードが終わる）。
    symbol: bool,
    /// 文字（かな、`class = "letter"` の記号＝伏せ字の ○ など）か。
    letter: bool,
}

/// 文字列の最初のセル。空なら None。
fn first_cell(s: &str) -> Option<char> {
    s.chars().next()
}

/// 点字セルを左右に裏返す（1↔4・2↔5・3↔6・7↔8 の点を入れ替える）。点字でなければ None。
fn mirror_cell(c: char) -> Option<char> {
    let v = (c as u32).checked_sub(0x2800).filter(|v| *v < 0x100)?;
    let m = ((v & 0x07) << 3) | ((v >> 3) & 0x07) | ((v & 0x40) << 1) | ((v >> 1) & 0x40);
    char::from_u32(0x2800 + m)
}

/// 点字の並びを左右に裏返す（並びを逆にし、各セルを裏返す）。
///
/// 日本語点字の括弧は、閉じが開きの鏡像になっている（『⠰⠤ ↔ 』⠤⠆、“⠐⠤ ↔ ”⠤⠂、
/// ‘⠰⠄ ↔ ’⠠⠆。「」の ⠤ や（）の ⠶ は自分自身が鏡像）。これで開きと閉じの対を決める。
fn mirror(cells: &[char]) -> Option<Vec<char>> {
    cells.iter().rev().map(|&c| mirror_cell(c)).collect()
}

/// 記号テーブル（`punct_jp` / `punct_latin`）を、点字の並び → [`Rev`] の逆引き表にする。
///
/// - `back = false` の記号、点字スペースを含む記号、[`MAX_SEQ`] セルより長い記号は引かない。
/// - 開き括弧（class = "open"）と閉じ括弧（class = "close"）は、閉じが開きの鏡像
///   （[`mirror`]）になっているものを対にする。同じ点字なら [`Rev::Toggle`]、
///   別の点字なら [`Rev::Open`] / [`Rev::Close`]。複数セルの閉じ括弧は、ほかの読み方
///   （⠤⠂＝」ッ）と区別できないので、対の開き括弧が開いたままのときだけ当てる。
/// - `bits` は対 → 開閉のビットの割り当て（開き括弧の点字で引く）。`punct_jp` と
///   `punct_latin` で共有する（同じ点字の括弧は、どちらの文脈で読んでも開閉が一つ）。
///
/// 同じ点字に戻す先が重ならないことは、テーブルの読み込みで確かめてある
/// （重なっていても、記号の順で最初のものを取るので結果は決まる）。
fn build_punct_rev(
    table: &Table,
    map: &HashMap<String, PunctCell>,
    bits: &mut HashMap<Vec<char>, u32>,
) -> HashMap<Vec<char>, Rev> {
    let class_of = |cell: &PunctCell| cell.path.rsplit('.').next().map(str::to_owned);
    let mut by_braille: BTreeMap<Vec<char>, Vec<(&str, &PunctCell)>> = BTreeMap::new();
    for (ch, cell) in map {
        let key: Vec<char> = cell.braille.chars().collect();
        if cell.back && !key.is_empty() && key.len() <= MAX_SEQ && !key.contains(&SPACE) {
            by_braille.entry(key).or_default().push((ch, cell));
        }
    }
    let has = |key: &[char], class: &str| {
        by_braille
            .get(key)
            .is_some_and(|v| v.iter().any(|(_, c)| class_of(c).as_deref() == Some(class)))
    };

    // 記号の直後に吸収するスペース数は、その記号のクラスを起点とする
    // [transitions] の最大値（順変換が挿入しうる上限）から導出する。
    let text_of = |(ch, cell): &(&str, &PunctCell)| -> (String, u8) {
        let trailing = table.max_transition_spaces_from(&cell.path);
        ((*ch).to_owned(), trailing as u8)
    };
    let mut bit_for = |open_key: &[char]| -> Option<u32> {
        if let Some(&b) = bits.get(open_key) {
            return Some(b);
        }
        let b = 1u32.checked_shl(bits.len() as u32)?;
        bits.insert(open_key.to_vec(), b);
        Some(b)
    };

    let mut rev = HashMap::new();
    for (key, mut syms) in by_braille.iter().map(|(k, v)| (k, v.clone())) {
        syms.sort_by(|a, b| a.0.cmp(b.0));
        let find = |class: &str| {
            syms.iter()
                .find(|(_, c)| class_of(c).as_deref() == Some(class))
        };
        let mirrored = mirror(key);
        let entry = match (find(CLASS_OPEN), find(CLASS_CLOSE), mirrored) {
            // 同じ点字の開き・閉じ（「」）
            (Some(o), Some(c), _) => bit_for(&key[..]).map(|bit| Rev::Toggle {
                bit,
                open: text_of(o),
                close: text_of(c),
            }),
            // 開き括弧。鏡像の閉じ括弧があれば対にする
            (Some(o), None, Some(m)) if m != *key && has(&m[..], CLASS_CLOSE) => bit_for(&key[..])
                .map(|bit| Rev::Open {
                    bit,
                    text: text_of(o),
                }),
            // 閉じ括弧。鏡像の開き括弧があれば対にする
            (None, Some(c), Some(m)) if m != *key && has(&m[..], CLASS_OPEN) => bit_for(&m[..])
                .map(|bit| Rev::Close {
                    bit,
                    text: text_of(c),
                    gated: key.len() >= 2,
                }),
            _ => None,
        };
        let entry = entry.unwrap_or_else(|| {
            let (text, trailing) = text_of(&syms[0]);
            Rev::Text(text, trailing)
        });
        rev.insert(key.clone(), entry);
    }
    rev
}

/// 外国語引用符（⠦ … ⠴）の中を読む英語点字（UEB grade 1。縮約なし）。
struct QuoteReader {
    /// 開き・閉じ（`[flags.foreign_quote]`）。
    open: char,
    close: char,
    /// 英字セル → 小文字。
    letters: HashMap<char, char>,
    /// 数字セル（数符のあと）→ 数字。
    digits: HashMap<char, char>,
    /// 記号の点字（1〜[`MAX_SEQ`] セル）→ 文字。
    punct: HashMap<Vec<char>, String>,
    /// `punct` の 2 セル以上の点字と大文字終止符の、途中（真の接頭辞）。
    prefixes: HashSet<Vec<char>>,
    /// 大文字符（⠠）。続けて 2 つで大文字語符、3 つで大文字句符になる。
    capital: char,
    /// 大文字終止符（⠠⠄）。
    terminator: Vec<char>,
    /// 数符（⠼）。
    number: char,
    /// grade 1 記号符（⠰）。数字の直後の a–j を英字として読ませる。
    grade1: Option<char>,
}

impl QuoteReader {
    fn new(open: char, close: char, ueb: &Table) -> Self {
        let first = |s: &str| s.chars().next();
        let letters = ueb
            .latin
            .iter()
            .filter_map(|(ch, brl)| Some((first(brl)?, first(ch)?)))
            .collect();
        let digits = ueb
            .digit
            .iter()
            .filter_map(|(ch, brl)| Some((first(brl)?, first(ch)?)))
            .collect();
        // 同じ点字の記号が重なれば、文字の順で最初のもの（結果を決まったものにする）
        let mut symbols: Vec<(&String, &PunctCell)> = ueb.punct_latin.iter().collect();
        symbols.sort_by(|a, b| a.0.cmp(b.0));
        let mut punct: HashMap<Vec<char>, String> = HashMap::new();
        for (ch, cell) in symbols {
            let key: Vec<char> = cell.braille.chars().collect();
            if !key.is_empty() && key.len() <= MAX_SEQ && !key.contains(&SPACE) && key != [close] {
                punct.entry(key).or_insert_with(|| ch.clone());
            }
        }
        let terminator: Vec<char> = ueb.capital_terminator.chars().collect();
        let mut prefixes = HashSet::new();
        for key in punct.keys().chain(std::iter::once(&terminator)) {
            for n in 1..key.len() {
                prefixes.insert(key[..n].to_vec());
            }
        }
        Self {
            open,
            close,
            letters,
            digits,
            punct,
            prefixes,
            capital: first(&ueb.flag_capital.entry_prefix).unwrap_or(SPACE),
            terminator,
            number: first(&ueb.flag_digit.entry_prefix).unwrap_or(SPACE),
            grade1: first(&ueb.grade1_indicator),
        }
    }

    /// `rest` の先頭で、`min_len` セル以上で当たる最も長い記号。
    fn longest(&self, rest: &[char], min_len: usize) -> Option<(usize, &String)> {
        (min_len..=rest.len().min(MAX_SEQ))
            .rev()
            .find_map(|n| self.punct.get(&rest[..n]).map(|text| (n, text)))
    }
}

/// [`BrailleBackTranslator`] の内部で、確定した文字列とその点字の範囲を伝える。
enum Event {
    /// 文字列が確定した。窓（保留中のセル＋新しいセル）の先頭から数えて
    /// `end` セル目（排他的）までがこの文字列に当たる。
    Text(String, usize),
    /// 記号の直後のスペースを読み飛ばした。直前の文字列の範囲を `end` まで延ばす。
    Absorb(usize),
}

// ============================================================
// BrailleBackTranslator
// ============================================================

/// 点字逆変換器（逆点訳）。
///
/// 点字 1 セルと状態を受け取り、復元した文字と更新後の状態を返す。
/// フラグはすべて前置なので、確定済みの文字が後続セルで書き換わることはない。
/// 続きが来れば複数セルのかな・記号になりうるセルは、確定を待って状態に保留する。
///
/// # 対象と制約
///
/// - **対象**: かな（清音・濁音・半濁音・拗音）、数字、grade 1 ラテン、記号、スペース。
/// - **記号**: テーブルの記号のうち `back = false` でないもの（`MAX_SEQ` セルまで）。
///   丸数字・元号などの、読みを点字で書いただけのもの（`back = false`）は、
///   逆変換では読みのまま（①＝⠶⠼⠁⠶ は（1））。小文字のかな（ァ＝⠁）も `back = false` で、
///   通常のかな（ア）に戻る。
/// - **長い点字が先**: かな・記号は長く当たるほうを採る（⠂⠂⠂ は ッッッ でなく …）。
///   テーブルの記号は外字符より先に当てる（⠰⠏ は外字符＋p でなく %）。
/// - **括弧**: 開き・閉じが同じ点字（「」＝⠤、（）＝⠶）は、空白・行頭・開き括弧の直後なら
///   開きとして読む（閉じ括弧の前はあけない）。文字の直後なら、開いたままのときは閉じ、
///   開いていないときは、後ろが空白か入力の終わりなら閉じ（前の行・段落で開いた括弧が
///   ここで閉じている）、文字なら開き。例外は中が空白だけの括弧（⠶⠀⠶）で、開きと閉じの
///   組として読む。入力の最後の ⠤ ⠶ は、空白の直後でも閉じ。そのため、開いていない
///   ⠤ ⠶ は次のセルまで、文字の直後なら後ろの空白の先が分かるまで、確定を待つ
///   （最大で `MAX_PENDING` セル）。
///   複数セルの閉じ括弧（』＝⠤⠆）は、ほかの読み方（」＋ヰ）と区別できないので、
///   対の開き括弧が開いたままのときだけ閉じとして読む。どちらも [`BackTransState`] に持つ。
///   [`Self::back_translate`] / [`Self::back_translate_aligned`] は呼ぶたびに初期状態から
///   始めるので、行をまたぐ括弧の対応を取るには [`Self::step`] で状態を引き継ぐ。
/// - **数字の後の ⠤**: 次が数字の形ならつなぎ符（1レツ）、数符か ⠰＋英字ならハイフン
///   （03-1234、3-A）。ほかのかなの前にはつなぎ符を書かないので、「 が開いていなくても、
///   前の行で開いた括弧の閉じと読む（…2023」カラ）。それ以外はふつうのセルとして読む。
///   閉じ括弧の直後にア行・ラ行のかなが続くと、つなぎ符と同じ並びになるので見分けられない
///   （「100」へ＝⠤⠼⠁⠚⠚⠤⠋ は「100エ と読む）。
/// - **英語の後の ⠤**: 外字符の英字・外国語引用符の直後の ⠤ は、次が ⠰＋英字か数符なら
///   ハイフン（MS-DOS）、かなで「 が開いていなければつなぎ符（⠰⠠⠭⠤⠻⠴ は Xセン。出力しない）、
///   それ以外はふつうのセルとして読む（「DVD」の 」）。「 が開いているときの ⠤＋かなは、
///   そこだけでは閉じとつなぎ符を見分けられない。行全体を読む [`Self::back_translate`] /
///   [`Self::back_translate_aligned`] は、次の ⠤（「」）を見て決める。閉じ括弧の前はあけない
///   ので、次の ⠤ の前が空白でなければ（閉じ）つなぎ符、空白なら（開き）か次が無ければ閉じ
///   （「Tシャツ キテ」・「DAISY」ト 「…）。1 セルずつの [`Self::step`] は先が見えないので
///   閉じと読む（「X線」は「X」セン… になる）。そのため両者の結果は違うことがある。
/// - **かなの後の ⠤**: 「 が開いていなければ、かなが続けばつなぎ符（オ⠤レツ は オレツ、
///   ⠾⠾⠤⠈⠕⠴ は モモチャン。出力しない）。文字として扱う記号（`class = "letter"`、
///   伏せ字の ○ など）もかなと同じに読む（⠐⠵⠐⠵⠤⠌⠵ は ○○ヤマ）。前の行で開いた「の閉じ（…カナ」ト）も
///   同じ並びなので、閉じかぎを落とすことがある。「 が開いていれば閉じ（」ト が多いので、
///   英語の後のような先読みはしない）。
/// - **外国語引用符**（テーブルの `[flags.foreign_quote]`、日本語１級では ⠦ … ⠴）:
///   空白・行頭・開き括弧・記号の直後の ⠦ から ⠴ までを、英語点字（UEB grade 1。英字・
///   大文字符・数符・記号）で読む。⠦ ⠴ 自体は出力しない（`⠦⠠⠽⠁⠓⠕⠕⠖⠴` は Yahoo!）。
///   それ以外の場所の ⠦ は逆引きできない文字として扱う。
/// - **不可逆**: 順変換は漢字→かなで情報が落ちるため、復元できるのはかな表層まで。
/// - **スコープ外**: 縮約のある英語点字（Grade 2）、情報処理用点字（⠠⠦ … ⠠⠴ で囲む
///   URL・メールアドレス）。
/// - **逆引きできない文字**: 点字以外の文字（絵文字・漢字・ASCII の空白や英字など。
///   順変換の PassThrough で点字列に残った文字を含む）と未知の点字セルは、
///   [`BackTransUnknownCharPolicy`] に従って読み捨てる（既定）かそのまま出す。
///   どちらでも数字・外来語モードはそこで終わり、確定を待っていたセルは単独で確定する。
///   順変換もそのまま残した文字で数字・外来語モードを終えるので、両方向を
///   PassThrough にすれば往復が合う。
pub struct BrailleBackTranslator {
    /// 日本語の文脈で引く点字（1〜[`MAX_SEQ`] セル）。かなと `[table.punct.jp]` の記号、
    /// `[table.punct.latin]` の 2 セル以上の記号。
    jp: HashMap<Vec<char>, JpEntry>,
    /// `jp` の 2 セル以上の点字の途中（真の接頭辞）→ その先にある点字。
    jp_prefixes: HashMap<Vec<char>, Vec<Vec<char>>>,
    /// 1 セル ASCII 記号。外来語モードで参照。
    punct_latin: HashMap<char, Rev>,
    /// かなの点字の先頭になるセル。
    kana_heads: HashSet<char>,
    /// 開き・閉じが同じ括弧のセル（「」＝⠤）→ そのセルを含む、ほかの記号の点字と、
    /// その中でのセルの位置（～＝⠤⠤、『＝⠰⠤ など）。[`build_toggle_parts`] を参照。
    toggle_parts: HashMap<char, Vec<(Vec<char>, usize)>>,
    /// 数字セル → ASCII 数字。
    digit_rev: HashMap<char, char>,
    /// ラテン文字セル → 小文字。
    latin_rev: HashMap<char, char>,
    /// 数字の後で、数字・英字をつなぐ記号（英字の記号のうち、つなぎ符 ⠤ と同じ点字のもの。「-」）。
    /// 順変換は 03-1234 の「-」を ⠤ で書き、後ろの数字にも数符を付ける。
    digit_hyphen: Option<String>,
    /// 外国語引用符の中の読み方。テーブルに `[flags.foreign_quote]` が無ければ None。
    quote: Option<QuoteReader>,
    // フラグセル
    digit_flag: char,
    foreign_flag: char,
    capital_flag: char,
    explicit_exit: char,
    /// かな・文字として扱う記号（伏せ字）の後にあけずにかなが続くときのつなぎ符。
    /// テーブルに宣言がなければ None。
    kana_exit: Option<char>,
    letter_exit: Option<char>,
    /// 英語にあけずに続くかなの前のつなぎ符（外字符の後、外国語引用符の後）。
    /// テーブルに宣言がなければ None。
    foreign_exit: Option<char>,
    quote_exit: Option<char>,
    unknown_char: BackTransUnknownCharPolicy,
}

impl BrailleBackTranslator {
    /// テーブルを指定して逆変換器を作る（順方向 [`Table`] を反転構築）。
    pub fn new(table: Table) -> Self {
        let mut jp: HashMap<Vec<char>, JpEntry> = HashMap::new();
        for map in [&table.kana_single, &table.kana_compound] {
            for (kana, cell) in map.iter().filter(|(_, cell)| cell.back) {
                let key: Vec<char> = cell.braille.chars().collect();
                // 語境界スペース（" " → ⠀）は逆引きしない（スペースとして別処理）
                if !key.is_empty() && key.len() <= MAX_SEQ && !key.contains(&SPACE) {
                    let rev = Rev::Text(kana.clone(), 0);
                    let entry = JpEntry {
                        rev,
                        symbol: false,
                        letter: true,
                    };
                    jp.insert(key, entry);
                }
            }
        }

        // この時点の jp はかなだけ
        let kana_heads: HashSet<char> = jp.keys().map(|key| key[0]).collect();

        let mut bits: HashMap<Vec<char>, u32> = HashMap::new();
        let letters: HashSet<Vec<char>> = table
            .punct_jp
            .values()
            .filter(|cell| cell.back && is_letter_class(&cell.path))
            .map(|cell| cell.braille.chars().collect())
            .collect();
        for (key, rev) in build_punct_rev(&table, &table.punct_jp, &mut bits) {
            // かなと重ならないことはテーブルの読み込みで確かめてある（重なればかなが先）
            let letter = letters.contains(&key);
            jp.entry(key).or_insert(JpEntry {
                rev,
                symbol: true,
                letter,
            });
        }
        // 複数セルの ASCII 記号（#＝⠰⠩、%＝⠰⠏）は日本語の記号と同じに引く。
        // 1 セルのもの（:＝⠒ など）はかなと重なるので、外来語モードだけで引く
        let mut punct_latin: HashMap<char, Rev> = HashMap::new();
        for (key, rev) in build_punct_rev(&table, &table.punct_latin, &mut bits) {
            if let [cell] = key[..] {
                punct_latin.insert(cell, rev);
            } else {
                // かな・日本語の記号と重ならないことは、テーブルの読み込みで確かめてある
                jp.entry(key).or_insert(JpEntry {
                    rev,
                    symbol: true,
                    letter: false,
                });
            }
        }

        let toggle_parts = build_toggle_parts(&jp);

        let mut jp_prefixes: HashMap<Vec<char>, Vec<Vec<char>>> = HashMap::new();
        for key in jp.keys() {
            for n in 1..key.len() {
                jp_prefixes
                    .entry(key[..n].to_vec())
                    .or_default()
                    .push(key.clone());
            }
        }

        let mut digit_rev: HashMap<char, char> = HashMap::new();
        for (ch, brl) in &table.digit {
            // ASCII 数字キーのみ採用（全角は同じ点字に重複するため）
            if ch.chars().all(|c| c.is_ascii_digit())
                && let (Some(d), Some(cell)) = (ch.chars().next(), brl.chars().next())
            {
                digit_rev.insert(cell, d);
            }
        }

        let mut latin_rev: HashMap<char, char> = HashMap::new();
        for (ch, brl) in &table.latin {
            if let (Some(c), Some(cell)) = (ch.chars().next(), brl.chars().next()) {
                latin_rev.insert(cell, c);
            }
        }

        let first = |s: &str| s.chars().next().unwrap_or(SPACE);
        let explicit_exit = first(&table.flag_digit.explicit_exit);
        let digit_hyphen = match punct_latin.get(&explicit_exit) {
            Some(Rev::Text(text, _)) => Some(text.clone()),
            _ => None,
        };
        // 開き・閉じが 1 セルずつであることは、テーブルの読み込みで確かめてある
        let quote = match (
            first_cell(&table.flag_foreign_quote.entry_prefix),
            first_cell(&table.flag_foreign_quote.exit_suffix),
        ) {
            (Some(open), Some(close)) => {
                Some(QuoteReader::new(open, close, foreign_quote_reading_table()))
            }
            _ => None,
        };

        Self {
            jp,
            jp_prefixes,
            punct_latin,
            kana_heads,
            toggle_parts,
            digit_rev,
            latin_rev,
            digit_hyphen,
            quote,
            digit_flag: first(&table.flag_digit.entry_prefix),
            foreign_flag: first(&table.flag_foreign_word.entry_prefix),
            capital_flag: first(&table.flag_capital.entry_prefix),
            explicit_exit,
            kana_exit: first_cell(&table.flag_digit.explicit_exit),
            letter_exit: first_cell(&table.flag_letter.explicit_exit),
            foreign_exit: first_cell(&table.flag_foreign_word.explicit_exit),
            quote_exit: first_cell(&table.flag_foreign_quote.explicit_exit),
            unknown_char: BackTransUnknownCharPolicy::default(),
        }
    }

    /// 逆引きできない文字の扱いを設定する（ビルダーメソッド）。
    pub fn with_unknown_char_policy(mut self, policy: BackTransUnknownCharPolicy) -> Self {
        self.unknown_char = policy;
        self
    }

    /// 逆引きできない文字の扱いをその場で変更する。
    pub fn set_unknown_char_policy(&mut self, policy: BackTransUnknownCharPolicy) {
        self.unknown_char = policy;
    }

    /// 組み込みテーブルで逆変換器を作る。
    pub fn from_embedded() -> Result<Self> {
        Ok(Self::new(Table::embedded()?))
    }

    /// ファイルからテーブルを読み込んで逆変換器を作る。
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Ok(Self::new(Table::from_file(path)?))
    }

    /// 点字 1 セルを逆変換する純粋関数。
    ///
    /// 状態は呼び出し側が保持する。キー入力など、1 セルずつ届く状況で使う。
    /// 読み方の規則は [`Self::back_translate`] と同じだが、先のセルが見えないので、
    /// 結果が違うことがある。行全体がそろっているときは [`Self::back_translate`] を使う。
    pub fn step(&self, cell: char, state: BackTransState) -> StepResult {
        let (events, state) = self.feed(cell, state);
        StepResult {
            text: Self::join(events),
            state,
        }
    }

    /// 入力終端で呼び、確定を待っているセルを確定させる。
    pub fn flush(&self, state: BackTransState) -> StepResult {
        let (events, mut state) = self.settle(state);
        state.skip_spaces = 0;
        StepResult {
            text: Self::join(events),
            state,
        }
    }

    /// 点字の 1 行（段落）全体を逆変換する。
    ///
    /// 入力の終わりまで見えているので、[`Self::step`] では決められないところを、
    /// 先を見て決める（開いた「の中で、英字の後の ⠤ がつなぎ符か閉じかぎか）。
    /// そのため、同じ入力を [`Self::step`] で 1 セルずつ読んだ結果と違うことがある。
    pub fn back_translate(&self, braille: &str) -> String {
        let cells: Vec<char> = braille.chars().collect();
        let (events, _) = self.run(&cells, BackTransState::default(), true);
        Self::join(events)
    }

    /// 点字の 1 行（段落）全体を逆変換し、点字セル範囲 → 文字列の対応も返す。
    /// 読み方は [`Self::back_translate`] と同じ（先を見て決める）。
    ///
    /// エディタの編集画面で、各点字セルの下（または横）に読みを並べるガイド表示に使う。
    /// セルのインデックスは `braille.chars()` に対応する。
    pub fn back_translate_aligned(&self, braille: &str) -> BackTransResult {
        let cells: Vec<char> = braille.chars().collect();
        let mut result = BackTransResult {
            text: String::new(),
            segments: Vec::new(),
        };
        // まだセグメントに割り当てていないセル run の開始位置
        let mut run_start = 0usize;
        let (events, _) = self.run(&cells, BackTransState::default(), true);
        Self::place(events, 0, &mut result, &mut run_start);
        result
    }

    // ============================================================
    // private
    // ============================================================

    /// 保留中のセルに `cell` を足して読む。
    fn feed(&self, cell: char, state: BackTransState) -> (Vec<Event>, BackTransState) {
        let mut window = state.pending_cells().to_vec();
        window.push(cell);
        self.run(&window, state, false)
    }

    /// 保留中のセルを、続きが来ないものとして読み切る。
    fn settle(&self, state: BackTransState) -> (Vec<Event>, BackTransState) {
        let window = state.pending_cells().to_vec();
        self.run(&window, state, true)
    }

    fn join(events: Vec<Event>) -> String {
        events
            .into_iter()
            .filter_map(|e| match e {
                Event::Text(text, _) => Some(text),
                Event::Absorb(_) => None,
            })
            .collect()
    }

    /// 出来事をセグメントに並べる。`window_start` は窓の先頭セルの位置。
    fn place(
        events: Vec<Event>,
        window_start: usize,
        result: &mut BackTransResult,
        run_start: &mut usize,
    ) {
        for event in events {
            match event {
                // 文字列は、割り当て前のセル（吸収されたフラグ・読み捨てた文字を含む）から
                // その文字列の最後のセルまで
                Event::Text(text, end) => {
                    let end = window_start + end;
                    result.text.push_str(&text);
                    result.segments.push(BackTransSegment {
                        cell_start: *run_start,
                        cell_end: end,
                        text,
                    });
                    *run_start = end;
                }
                // 記号の trailing スペースは直前のセグメントに吸収する
                Event::Absorb(end) => {
                    let end = window_start + end;
                    if let Some(last) = result.segments.last_mut() {
                        last.cell_end = end;
                    }
                    *run_start = end;
                }
            }
        }
    }

    /// 窓（保留中のセル＋新しいセル）を左から読む。
    ///
    /// 残りのセルが、続きが来れば長い点字になりうるなら、そこで止めて状態に保留する
    /// （`last` なら入力はここで終わりなので保留しない。窓の残りが入力の残りすべて）。
    fn run(
        &self,
        window: &[char],
        mut state: BackTransState,
        last: bool,
    ) -> (Vec<Event>, BackTransState) {
        state.set_pending(&[]);
        let mut events = Vec::new();
        let mut pos = 0;
        while pos < window.len() {
            let rest = &window[pos..];
            // 直前の記号の trailing スペースを読み飛ばす
            if rest[0] == SPACE {
                if state.skip_spaces > 0 {
                    state.skip_spaces -= 1;
                    pos += 1;
                    state.word_start = true;
                    state.after_symbol = false;
                    state.after_letter = None;
                    events.push(Event::Absorb(pos));
                    continue;
                }
            } else {
                state.skip_spaces = 0;
            }
            if !last && self.may_continue(rest, &state) {
                state.set_pending(rest);
                break;
            }
            // 使ったセル数が 0 なら、モードだけ変えて同じ位置を読み直す
            let empty_pair = state.empty_pair;
            let in_quote = state.mode.in_quote();
            let was_normal = state.mode == Mode::Normal;
            let (text, used) = self.read(rest, last, &mut state);
            pos += used;
            if used > 0 {
                // 複数セルの記号は、数字・外来語モードでも当たる（[`Self::jp_match`]）
                let entry = self
                    .jp
                    .get(&rest[..used])
                    .filter(|_| was_normal || (used >= 2 && !in_quote));
                state.after_symbol = entry.is_some_and(|e| e.symbol);
                state.after_letter = match entry {
                    Some(e) if was_normal && e.letter => {
                        if e.symbol {
                            self.letter_exit
                        } else {
                            self.kana_exit
                        }
                    }
                    _ => None,
                };
            }
            // 次のセルから見て、直前が空白か開き括弧か（外国語引用符と括弧の開きを見分ける）
            let opened = state.empty_pair != 0;
            let blank = used > 0 && rest[used - 1] == SPACE;
            if used > 0 {
                state.word_start = blank || opened;
            }
            if !opened && (used == 0 || blank) {
                state.empty_pair = empty_pair;
            }
            if let Some(text) = text.filter(|t| !t.is_empty()) {
                events.push(Event::Text(text, pos));
            } else if used > 0 && in_quote && state.mode == Mode::QuoteEnd {
                // 外国語引用符の閉じ（⠴）は直前の語に含める
                events.push(Event::Absorb(pos));
            }
        }
        (events, state)
    }

    /// `rest` は、続きが来れば今のモードで当てる長い点字になりうるか。
    fn may_continue(&self, rest: &[char], state: &BackTransState) -> bool {
        // 文字の後の開いていない括弧は、後ろに続く空白の先を見て開き・閉じが決まる
        if state.mode == Mode::Normal
            && rest.len() <= MAX_PENDING
            && let Some(Rev::Toggle { bit, .. }) = self.jp_match(&rest[..1], state)
            && !toggle_side(rest, *bit, state.empty_pair, state).1
        {
            return true;
        }
        if rest.len() >= MAX_SEQ {
            return false;
        }
        // 外国語引用符の中は英語点字の記号（⠈⠯＝& など）と大文字終止符（⠠⠄）
        if state.mode.in_quote() {
            return self
                .quote
                .as_ref()
                .is_some_and(|q| q.prefixes.contains(rest));
        }
        // ⠰ の次に英字が来れば外来語
        if state.mode == Mode::Normal && rest == [self.foreign_flag] {
            return true;
        }
        // 数字・英語の後の ⠤ は、次のセルでつなぎ符・ハイフン・括弧のどれかが決まる。
        // 次が ⠰（外字符か 、）や、2 セルのかな（ガ＝⠐⠡）の頭なら、その次まで見る
        let exit = match state.mode {
            Mode::Digit => Some(self.explicit_exit),
            Mode::Normal => state.after_letter,
            mode => self.latin_exit(mode),
        };
        if exit.is_some_and(|exit| rest[0] == exit) {
            match rest[1..] {
                [] => return true,
                [next] if next == self.foreign_flag => return true,
                [next] if self.kana_heads.contains(&next) && !self.starts_with_letter(&[next]) => {
                    return true;
                }
                _ => {}
            }
        }
        self.jp_prefixes
            .get(rest)
            .is_some_and(|keys| keys.iter().any(|key| self.jp_match(key, state).is_some()))
    }

    /// 点字 `key` が今のモード・状態で当たるなら、その戻し先。
    /// 数字・外来語モードでは、複数セルの記号だけが当たる（そこでモードが終わる）。
    /// 外国語引用符の中では当てない（閉じまで英語点字で読む）。
    fn jp_match(&self, key: &[char], state: &BackTransState) -> Option<&Rev> {
        let entry = self.jp.get(key)?;
        let visible = match state.mode {
            Mode::Normal => true,
            Mode::Digit | Mode::Foreign | Mode::QuoteEnd => entry.symbol && key.len() >= 2,
            Mode::Quote | Mode::QuoteDigit => false,
        };
        (visible && entry.rev.is_active(state)).then_some(&entry.rev)
    }

    /// `rest` の先頭で、`min_len` セル以上で当たる最も長い点字。
    fn longest(
        &self,
        rest: &[char],
        state: &BackTransState,
        min_len: usize,
    ) -> Option<(usize, &Rev)> {
        (min_len..=rest.len().min(MAX_SEQ))
            .rev()
            .find_map(|n| self.jp_match(&rest[..n], state).map(|rev| (n, rev)))
    }

    /// `rest` の先頭を読む。確定した文字列と使ったセル数を返す。
    /// 使ったセル数が 0 のときは、モードを通常に戻したので同じ位置を読み直す。
    /// `complete` なら `rest` は入力の終わりまで続いている（先を見て決めてよい）。
    fn read(
        &self,
        rest: &[char],
        complete: bool,
        state: &mut BackTransState,
    ) -> (Option<String>, usize) {
        let cell = rest[0];
        // 括弧を開けば書き直される。空白なら [`Self::run`] が戻す
        let empty_pair = std::mem::take(&mut state.empty_pair);
        let after_mark = std::mem::take(&mut state.after_mark);
        // 複数セルの記号（数字・外来語モードでも当て、そこでモードを終える）
        if let Some((n, rev)) = self.longest(rest, state, 2) {
            state.mode = Mode::Normal;
            state.capital = Capital::None;
            return (Some(rev.emit(state)), n);
        }
        // 英語の直後の ⠤
        if self.latin_exit(state.mode) == Some(cell) {
            return self.read_latin_exit(rest, after_mark, complete, state);
        }
        match state.mode {
            Mode::Normal => {
                if cell == SPACE {
                    return (Some(" ".to_owned()), 1);
                }
                if cell == self.digit_flag {
                    state.mode = Mode::Digit;
                    return (None, 1);
                }
                // ⠰ ＋ 英字（または大文字符）→ 外来語モード
                if cell == self.foreign_flag
                    && rest
                        .get(1)
                        .is_some_and(|c| *c == self.capital_flag || self.latin_rev.contains_key(c))
                {
                    state.mode = Mode::Foreign;
                    state.capital = Capital::None;
                    return (None, 1);
                }
                // 空白・行頭・開き括弧・記号の直後の ⠦ → 外国語引用符
                if (state.word_start || state.after_symbol)
                    && self.quote.as_ref().is_some_and(|q| cell == q.open)
                {
                    state.mode = Mode::Quote;
                    state.capital = Capital::None;
                    return (None, 1);
                }
                // 文字（かな・伏せ字）の直後で、あけずにかなが続く ⠤ → つなぎ符（オ⠤レツ、
                // ○○⠤ヤマ。英語の後と同じ）。ただし「 が開いていれば閉じ。かなの後は 」ト のような閉じが多いので、
                // 英語の後のように次の ⠤ を見て決めることはしない
                if state.after_letter == Some(cell)
                    && !self.in_toggle_pair(cell, state)
                    && self.starts_with_letter(&rest[1..])
                {
                    return (None, 1);
                }
                if let Some(rev) = self.jp_match(&rest[..1], state) {
                    let text = match rev {
                        Rev::Toggle { bit, .. } => {
                            let (side, _) = toggle_side(rest, *bit, empty_pair, state);
                            rev.emit_side(side, state)
                        }
                        _ => rev.emit(state),
                    };
                    return (Some(text), 1);
                }
                (self.unknown(cell), 1)
            }
            Mode::Digit => {
                if let Some(d) = self.digit_rev.get(&cell) {
                    (Some(d.to_string()), 1)
                } else if cell == DECIMAL_CELL {
                    state.skip_spaces = 2;
                    state.after_mark = true;
                    (Some(".".to_owned()), 1)
                } else if cell == COMMA_CELL {
                    state.skip_spaces = 1;
                    state.after_mark = true;
                    (Some(",".to_owned()), 1)
                } else if cell == self.explicit_exit {
                    state.mode = Mode::Normal;
                    match rest.get(1) {
                        // 次が数字の形 → つなぎ符。次のセルはかなとして読む（1レツ）
                        Some(next) if self.digit_rev.contains_key(next) => (None, 1),
                        // 次が数符か外字符 → ハイフン（03-1234、3-A）
                        Some(_)
                            if !after_mark
                                && self.starts_with_digit_or_latin(&rest[1..])
                                && self.digit_hyphen.is_some() =>
                        {
                            (self.digit_hyphen.clone(), 1)
                        }
                        // ほかのかな → 閉じ括弧。開きの前は普通あけるので、開いていなければ
                        // 前の行・段落で開いた括弧が閉じている
                        Some(_) if !after_mark && self.starts_with_letter(&rest[1..]) => {
                            match self.jp.get(&rest[..1]).map(|e| &e.rev) {
                                Some(rev @ Rev::Toggle { .. }) => {
                                    (Some(rev.emit_side(Side::Close, state)), 1)
                                }
                                _ => (None, 0),
                            }
                        }
                        // それ以外（行末を含む）→ つなぎ符ではない。
                        // 通常モードで ⠤ を読み直す（「100」の 」、1～3 の ～ など）
                        _ => (None, 0),
                    }
                } else {
                    // 数字でないセル → 数字モード終了、通常モードで読み直す
                    state.mode = Mode::Normal;
                    (None, 0)
                }
            }
            Mode::Foreign => {
                if cell == SPACE {
                    // 外来語モード終了（exit_suffix / 語境界）
                    state.mode = Mode::Normal;
                    state.capital = Capital::None;
                    (Some(" ".to_owned()), 1)
                } else if cell == self.capital_flag {
                    state.capital = match state.capital {
                        Capital::None => Capital::Single,
                        _ => Capital::Double,
                    };
                    (None, 1)
                } else if let Some(l) = self.latin_rev.get(&cell) {
                    let ch = if state.capital == Capital::None {
                        *l
                    } else {
                        l.to_ascii_uppercase()
                    };
                    if state.capital == Capital::Single {
                        state.capital = Capital::None;
                    }
                    (Some(ch.to_string()), 1)
                } else if let Some(rev) = self.punct_latin.get(&cell).filter(|r| r.is_active(state))
                {
                    state.after_mark = true;
                    (Some(rev.emit(state)), 1)
                } else {
                    // 英字でないセル → 外来語モード終了、通常モードで読み直す
                    state.mode = Mode::Normal;
                    state.capital = Capital::None;
                    (None, 0)
                }
            }
            Mode::Quote | Mode::QuoteDigit => match &self.quote {
                Some(q) => self.read_quote(q, rest, state),
                None => {
                    state.mode = Mode::Normal;
                    (None, 0)
                }
            },
            Mode::QuoteEnd => {
                state.mode = Mode::Normal;
                (None, 0)
            }
        }
    }

    /// 今のモードで、英語の直後のつなぎ符になりうるセル。
    fn latin_exit(&self, mode: Mode) -> Option<char> {
        match mode {
            Mode::Foreign => self.foreign_exit,
            Mode::QuoteEnd => self.quote_exit,
            _ => None,
        }
    }

    /// `cell` が開き・閉じの同じ括弧（「」＝⠤）で、その括弧が開いたままか。
    fn in_toggle_pair(&self, cell: char, state: &BackTransState) -> bool {
        matches!(
            self.jp.get(&[cell][..]),
            Some(JpEntry { rev: Rev::Toggle { bit, .. }, .. }) if state.open_pairs & bit != 0
        )
    }

    /// `cells` が文字（かな・伏せ字）で始まるか。
    fn starts_with_letter(&self, cells: &[char]) -> bool {
        (1..=cells.len().min(MAX_SEQ)).any(|n| self.jp.get(&cells[..n]).is_some_and(|e| e.letter))
    }

    /// `cells` が数字（数符）か、外字符の英字で始まるか。⠰ だけなら 、 かもしれない。
    fn starts_with_digit_or_latin(&self, cells: &[char]) -> bool {
        match cells {
            [first, next, ..] if *first == self.foreign_flag => {
                *next == self.capital_flag || self.latin_rev.contains_key(next)
            }
            [first, ..] => *first == self.digit_flag,
            [] => false,
        }
    }

    /// 英語の直後の ⠤（`rest[0]`）を、ハイフン・つなぎ符・閉じかぎなどに読み分ける。
    /// `complete` なら `rest` は入力の終わりまで続いている。
    fn read_latin_exit(
        &self,
        rest: &[char],
        after_mark: bool,
        complete: bool,
        state: &mut BackTransState,
    ) -> (Option<String>, usize) {
        state.mode = Mode::Normal;
        state.capital = Capital::None;
        // 英字・数字が続くならハイフン（MS-DOS）。順変換は後ろにも外字符・数符を付ける
        if !after_mark
            && self.starts_with_digit_or_latin(&rest[1..])
            && let Some(rev) = self.punct_latin.get(&rest[0])
        {
            return (Some(rev.emit(state)), 1);
        }
        // あけずにかなが続くならつなぎ符
        if !after_mark && self.connects_to_kana(rest, complete, state) {
            return (None, 1);
        }
        // それ以外は通常モードで読み直す
        (None, 0)
    }

    /// `rest[0]`（つなぎ符と同じ点字の ⠤）が、後ろのかなをつなぐつなぎ符か。
    /// 同じ点字の括弧（「」）が開いていなければ、かなが続けばつなぎ符。開いていれば、
    /// つなぎ符か閉じかぎかはここだけでは決まらない。`complete`（入力の終わりまで
    /// 見えている）なら次の同じ括弧で決め（[`Self::next_toggle_closes`]）、
    /// 見えていなければ閉じとみなす。
    fn connects_to_kana(&self, rest: &[char], complete: bool, state: &BackTransState) -> bool {
        self.starts_with_letter(&rest[1..])
            && (!self.in_toggle_pair(rest[0], state) || (complete && self.next_toggle_closes(rest)))
    }

    /// `rest[0]`（開き・閉じが同じ括弧の点字）の後で、次に来る同じ括弧が閉じか。
    /// 閉じ括弧の前はあけないので、前が空白でなければ閉じ、空白なら開きとみなす。
    /// 次がなければ false（`rest[0]` が閉じ）。
    ///
    /// ほかの記号の一部（[`build_toggle_parts`]。～＝⠤⠤、『＝⠰⠤ など）は数えない。
    /// 空白の後でなく、後ろに数符・外字符の英字が続くものはハイフンとみなして数えない
    /// （2-1、MS-DOS。空白の後なら開き＝「3」）。
    fn next_toggle_closes(&self, rest: &[char]) -> bool {
        let cell = rest[0];
        let parts = self.toggle_parts.get(&cell).map_or(&[][..], Vec::as_slice);
        // rest[j] が、rest[1..] の中に収まる、ほかの記号の点字の一部か
        let part_of_symbol = |j: usize| {
            parts
                .iter()
                .any(|(key, i)| j > *i && rest.get(j - i..j - i + key.len()) == Some(&key[..]))
        };
        let hyphen =
            |j: usize| rest[j - 1] != SPACE && self.starts_with_digit_or_latin(&rest[j + 1..]);
        (1..rest.len())
            .find(|&j| rest[j] == cell && !part_of_symbol(j) && !hyphen(j))
            .is_some_and(|j| rest[j - 1] != SPACE)
    }

    /// 外国語引用符の中を英語点字（UEB grade 1）で読む。閉じ（⠴）で日本語に戻る。
    fn read_quote(
        &self,
        q: &QuoteReader,
        rest: &[char],
        state: &mut BackTransState,
    ) -> (Option<String>, usize) {
        let cell = rest[0];
        // 英字でないものが来たら、大文字語符の効力はそこまで（大文字句符は終止符まで続く）
        let end_capital_word = |state: &mut BackTransState| {
            if state.capital != Capital::Passage {
                state.capital = Capital::None;
            }
        };
        if cell == q.close {
            state.mode = Mode::QuoteEnd;
            state.capital = Capital::None;
            return (None, 1);
        }
        if cell == SPACE {
            state.mode = Mode::Quote;
            end_capital_word(state);
            return (Some(" ".to_owned()), 1);
        }
        if state.mode == Mode::QuoteDigit {
            if let Some(d) = q.digits.get(&cell) {
                return (Some(d.to_string()), 1);
            }
            if let Some((n, text)) = q.longest(rest, 2) {
                state.mode = Mode::Quote;
                end_capital_word(state);
                return (Some(text.clone()), n);
            }
            // 小数点・桁区切りは数字の続き（3.14、1,000）
            if let Some(text) = q.punct.get(&rest[..1]).filter(|t| *t == "." || *t == ",") {
                return (Some(text.clone()), 1);
            }
            // 数字でないセル → 数字の終わり。英字として読み直す
            state.mode = Mode::Quote;
            return (None, 0);
        }
        if !q.terminator.is_empty() && rest.starts_with(&q.terminator) {
            state.capital = Capital::None;
            return (None, q.terminator.len());
        }
        if let Some((n, text)) = q.longest(rest, 2) {
            end_capital_word(state);
            return (Some(text.clone()), n);
        }
        if cell == q.number {
            state.mode = Mode::QuoteDigit;
            end_capital_word(state);
            return (None, 1);
        }
        if q.grade1 == Some(cell) {
            return (None, 1);
        }
        if cell == q.capital {
            state.capital = match state.capital {
                Capital::None => Capital::Single,
                Capital::Single => Capital::Double,
                _ => Capital::Passage,
            };
            return (None, 1);
        }
        if let Some(l) = q.letters.get(&cell) {
            let ch = if state.capital == Capital::None {
                *l
            } else {
                l.to_ascii_uppercase()
            };
            if state.capital == Capital::Single {
                state.capital = Capital::None;
            }
            return (Some(ch.to_string()), 1);
        }
        if let Some(text) = q.punct.get(&rest[..1]) {
            end_capital_word(state);
            return (Some(text.clone()), 1);
        }
        (self.unknown(cell), 1)
    }

    /// 逆引きできない文字（未知セル・点字以外）。Drop なら読み捨てる。
    fn unknown(&self, cell: char) -> Option<String> {
        (self.unknown_char == BackTransUnknownCharPolicy::PassThrough).then(|| cell.to_string())
    }
}
// ============================================================
// テスト
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn bt() -> BrailleBackTranslator {
        BrailleBackTranslator::from_embedded().expect("テーブルをロードできること")
    }

    // --- 基本変換（converter.rs の出力を逆変換） ---

    #[test]
    fn kana_aiueo() {
        assert_eq!(bt().back_translate("⠁⠃⠉⠋⠊"), "アイウエオ");
    }

    #[test]
    fn kana_voiced() {
        // ⠐（濁音前置）+ ⠡（カ）→ ガ
        assert_eq!(bt().back_translate("⠐⠡"), "ガ");
    }

    /// 小文字のかなと同じ点字は、通常のかなに戻る。
    #[test]
    fn small_kana_cells_read_as_normal() {
        assert_eq!(bt().back_translate("⠁⠃⠉⠋⠊⠌⠬⠜"), "アイウエオヤユヨ");
    }

    #[test]
    fn kana_compound_kya() {
        // ⠈（拗音前置）+ ⠡ → キャ（2 文字）
        assert_eq!(bt().back_translate("⠈⠡"), "キャ");
    }

    #[test]
    fn kana_semivoiced() {
        // ⠠（半濁音前置・通常モード）+ ⠥（ハ）→ パ
        assert_eq!(bt().back_translate("⠠⠥"), "パ");
    }

    #[test]
    fn sentence_with_punct() {
        // コンニチワ、セカイ！
        assert_eq!(bt().back_translate("⠪⠴⠇⠗⠄⠰⠀⠻⠡⠃⠖⠀⠀"), "コンニチワ、セカイ！");
    }

    // --- 数字モード ---

    #[test]
    fn digits_12345() {
        assert_eq!(bt().back_translate("⠼⠁⠃⠉⠙⠑"), "12345");
    }

    #[test]
    fn digit_to_kana_explicit_exit() {
        // ⠤ で数字モード終了 → レツ
        assert_eq!(bt().back_translate("⠼⠁⠤⠛⠝"), "1レツ");
    }

    #[test]
    fn digit_to_kana_no_explicit_exit() {
        // ⠐ は数字でない → 数字モード終了して濁音前置として処理
        assert_eq!(bt().back_translate("⠼⠁⠐⠡"), "1ガ");
    }

    #[test]
    fn kagi_closes_after_digits() {
        // 数字の後の ⠤ は、次が数字の形でなければつなぎ符でなく 」
        let t = bt();
        assert_eq!(t.back_translate("⠤⠼⠁⠚⠚⠤⠞"), "「100」ト");
        assert_eq!(t.back_translate("⠤⠼⠁⠚⠚⠤"), "「100」");
        assert_eq!(t.back_translate("⠤⠼⠁⠚⠚⠤⠀⠞"), "「100」ト");
        // 次が数字の形（⠋＝6）ならつなぎ符。閉じは最後の ⠤
        assert_eq!(t.back_translate("⠤⠼⠁⠚⠚⠤⠋⠴⠐⠺⠚⠤"), "「100エンゾロ」");
    }

    #[test]
    fn hyphen_between_numbers() {
        assert_eq!(bt().back_translate("⠼⠚⠉⠤⠼⠁⠃⠉⠙⠤⠼⠑⠋⠛⠓"), "03-1234-5678");
    }

    #[test]
    fn digit_joiner_waits_for_next_cell() {
        // 数字の後の ⠤ は、次のセルが来るまで確定しない
        let t = bt();
        let mut state = BackTransState::new();
        for cell in "⠼⠁".chars() {
            state = t.step(cell, state).state;
        }
        let r = t.step('⠤', state);
        assert_eq!(r.text, "");
        assert!(!r.state.is_settled());
        assert_eq!(t.step('⠛', r.state).text, "レ");
    }

    #[test]
    fn known_limit_close_then_a_row_kana_after_digits() {
        // 「100」へ（へ＝エ＝⠋）は「100エ と同じ並びなので、つなぎ符と読む
        assert_eq!(bt().back_translate("⠤⠼⠁⠚⠚⠤⠋"), "「100エ");
    }

    #[test]
    fn decimal_point_preserves_digit_mode() {
        // 小数点の trailing スペースを読み飛ばし、数字モードを維持
        assert_eq!(bt().back_translate("⠼⠉⠲⠀⠀⠁⠙"), "3.14");
    }

    // --- 外来語モード ---

    #[test]
    fn latin_lowercase() {
        assert_eq!(bt().back_translate("⠰⠁⠃⠉"), "abc");
    }

    #[test]
    fn latin_single_capital() {
        assert_eq!(bt().back_translate("⠰⠠⠁"), "A");
    }

    #[test]
    fn latin_all_caps() {
        assert_eq!(bt().back_translate("⠰⠠⠠⠝⠓⠅"), "NHK");
    }

    #[test]
    fn latin_followed_by_kana() {
        // 外来語終了の ⠀ はスペースとして復元される（空白付きの綴りに正規化）
        assert_eq!(bt().back_translate("⠰⠠⠠⠝⠓⠅⠀⠑⠐⠳⠊"), "NHK ラジオ");
    }

    // --- 単独記号（前置セルが結合しなかった場合のフラッシュ） ---

    #[test]
    fn middle_dot_standalone() {
        // ⠐ は濁音前置だが、結合相手がなければ「・」
        assert_eq!(bt().back_translate("⠐⠀"), "・");
    }

    // --- 開き・閉じが同じセルの括弧（開いたままなら閉じ） ---

    #[test]
    fn kagi_open_then_close() {
        assert_eq!(bt().back_translate("⠤⠁⠃⠉⠋⠊⠤"), "「アイウエオ」");
    }

    #[test]
    fn paren_attached_to_words() {
        // 前後が語に続いていても、開いたままかどうかで決まる
        assert_eq!(bt().back_translate("⠁⠶⠃⠶⠉"), "ア（イ）ウ");
    }

    #[test]
    fn kagi_twice_in_a_row() {
        // 閉じ→開きの間の一マスは、閉じ括弧の trailing スペースとして吸収する
        assert_eq!(bt().back_translate("⠤⠁⠤⠀⠤⠃⠤"), "「ア」「イ」");
    }

    #[test]
    fn paren_around_digits() {
        assert_eq!(bt().back_translate("⠶⠼⠁⠃⠶"), "（12）");
    }

    #[test]
    fn latin_paren_in_foreign_word() {
        assert_eq!(bt().back_translate("⠰⠁⠶⠰⠃⠶⠰⠉"), "a(b)c");
    }

    #[test]
    fn bracket_pair_is_stable_across_instances() {
        // 逆引き表は HashMap の反復順に左右されない（以前は「」がランダムに入れ替わった）
        for _ in 0..20 {
            assert_eq!(bt().back_translate("⠤⠁⠤"), "「ア」");
        }
    }

    #[test]
    fn open_bracket_carries_over_in_state() {
        // back_translate は呼ぶたびに初期状態。step で状態を渡せば行をまたいでも閉じになる
        let t = bt();
        let mut state = BackTransState::new();
        for cell in "⠤⠁".chars() {
            state = t.step(cell, state).state;
        }
        // ⠤ は ～（⠤⠤）の頭かもしれないので、行末で確定する
        let r = t.step('⠤', state);
        assert_eq!(r.text, "");
        assert_eq!(t.flush(r.state).text, "」");
        // 状態を引き継げば ⠤ は閉じ（ア」イ）。back_translate は初期状態から読むので、
        // 開いていない ⠤ がかなの間にあればつなぎ符（アイ）
        let mut state = BackTransState::new();
        for cell in "⠤⠁".chars() {
            state = t.step(cell, state).state;
        }
        let mut out = String::new();
        for cell in "⠁⠤⠃".chars() {
            let r = t.step(cell, state);
            out.push_str(&r.text);
            state = r.state;
        }
        out.push_str(&t.flush(state).text);
        assert_eq!(out, "ア」イ");
        assert_eq!(t.back_translate("⠁⠤⠃"), "アイ");
    }

    #[test]
    fn unopened_bracket_before_space_or_end_closes() {
        // 前の行・段落で開いた括弧の閉じ（issue #3）
        let t = bt();
        assert_eq!(t.back_translate("⠐⠕⠜⠤"), "ダヨ」");
        assert_eq!(t.back_translate("⠁⠃⠤⠀⠉⠋"), "アイ」ウエ");
        assert_eq!(t.back_translate("⠁⠶"), "ア）");
        assert_eq!(t.back_translate("⠁⠶⠀⠃"), "ア）イ");
        // 閉じたあとの ⠤ は開き。間が 2 マスでも同じ
        assert_eq!(t.back_translate("⠁⠤⠀⠤⠃⠤"), "ア」「イ」");
        assert_eq!(t.back_translate("⠁⠶⠀⠀⠶⠃⠶"), "ア） （イ）");
        // かなの間の ⠤ はつなぎ符（前の行で開いた「の閉じ ア」ノ も、ここでは見分けられない）。
        // かな以外が続けば開き。（）はつなぎ符にならないので開き
        assert_eq!(t.back_translate("⠁⠤⠎"), "アノ");
        assert_eq!(t.back_translate("⠁⠤⠢⠤"), "ア「？」");
        assert_eq!(t.back_translate("⠁⠶⠃"), "ア（イ");
        // 最後に開きは来ないので、空白の後でも閉じ
        assert_eq!(t.back_translate("⠤⠅⠜⠀⠤"), "「ナヨ 」");
        // 点字の空白でない文字（ASCII の空白）は空白と見なさない
        assert_eq!(t.back_translate("⠁⠤ ⠃"), "ア「イ");
    }

    #[test]
    fn bracket_after_space_or_line_start_opens() {
        let t = bt();
        // 開き括弧の後ろをあけて書いた会話
        assert_eq!(t.back_translate("⠀⠀⠤⠀⠂⠂⠂⠉⠴⠤"), "  「 …ウン」");
        // 開いたままのはずでも、空白の後なら開き。つなぎ符 ⠤ を開きと読み違えても、
        // 次の「空白＋括弧」で立ち直る（「ア」の中で ア⠤イ を閉じと読んだとき）
        assert_eq!(t.back_translate("⠤⠁⠤⠃⠎⠀⠤⠮⠤⠞"), "「ア」イノ 「ホ」ト");
        // かなの間の、開いていない ⠤ はつなぎ符（オ-レツ）
        assert_eq!(t.back_translate("⠊⠤⠛⠝⠎⠀⠤⠮⠤⠞"), "オレツノ 「ホ」ト");
        assert_eq!(t.back_translate("⠶⠁⠀⠶⠃⠶"), "（ア （イ）");
        // 開き括弧の直後も、まだ開いていない括弧なら開き、開いている括弧なら閉じ
        assert_eq!(t.back_translate("⠤⠶⠁⠶⠃⠤"), "「（ア）イ」");
        assert_eq!(t.back_translate("⠤⠁⠶⠤⠞"), "「ア（」ト");
    }

    #[test]
    fn empty_bracket_is_a_pair() {
        let t = bt();
        // 記号の説明（issue #3）
        assert_eq!(t.back_translate("⠿⠶⠀⠶⠀⠞"), "メ（ ）ト");
        assert_eq!(t.back_translate("⠿⠤⠀⠤⠀⠞"), "メ「 」ト");
        assert_eq!(t.back_translate("⠿⠶⠀⠶"), "メ（ ）");
        assert_eq!(t.back_translate("⠿⠶⠀⠀⠀⠶⠀⠞"), "メ（   ）ト");
        // 空白の後なら、閉じの後ろが文字でも組になる
        assert_eq!(t.back_translate("⠀⠶⠀⠶⠅⠃"), " （ ）ナイ");
        // 空欄（3 マス以上）は、文字にはさまれていても組になる
        assert_eq!(t.back_translate("⠿⠶⠀⠀⠀⠶⠞"), "メ（   ）ト");
        // 開きと閉じの点字が違う括弧
        assert_eq!(t.back_translate("⠿⠰⠤⠀⠤⠆⠇"), "メ『 』ニ");
        // 待てる長さを超えてあけば、閉じと見る
        assert_eq!(t.back_translate("⠁⠶⠀⠀⠀⠀⠀⠀⠀⠀⠀⠃"), "ア）        イ");
    }

    #[test]
    fn unopened_bracket_waits_for_what_follows() {
        let t = bt();
        // 行頭・空白の後の ⠶ は、次のセルが来れば開き、来なければ閉じ
        let r = t.step('⠶', BackTransState::new());
        assert_eq!(r.text, "");
        assert_eq!(t.step('⠃', r.state).text, "（イ");
        assert_eq!(t.step(SPACE, r.state).text, "（ ");
        assert_eq!(t.flush(r.state).text, "）");
        // 文字の後で開いていない ⠶ は待つ
        let a = t.step('⠁', BackTransState::new()).state;
        let r = t.step('⠶', a);
        assert_eq!(r.text, "");
        assert_eq!(t.step('⠃', r.state).text, "（イ");
        assert_eq!(t.flush(r.state).text, "）");
        // 空白が続く間も、その先が分かるまで待つ
        let r = t.step(SPACE, r.state);
        assert_eq!(r.text, "");
        assert_eq!(t.flush(r.state).text, "）");
        assert_eq!(t.step('⠃', r.state).text, "）イ");
        let r = t.step('⠶', r.state);
        assert_eq!(r.text, "");
        assert_eq!(t.flush(r.state).text, "（ ）");
        assert_eq!(t.step(SPACE, r.state).text, "（ ）");
        assert_eq!(t.step('⠃', r.state).text, "）（イ");
        // 開いていれば待たずに閉じ
        let open = t.step('⠃', t.step('⠶', a).state).state;
        let r = t.step('⠶', open);
        assert_eq!(r.text, "）");
        assert!(r.state.is_settled());
    }

    #[test]
    fn two_cell_brackets() {
        let t = bt();
        assert_eq!(t.back_translate("⠰⠤⠁⠤⠆"), "『ア』");
        assert_eq!(t.back_translate("⠐⠤⠁⠤⠂"), "“ア”");
        assert_eq!(t.back_translate("⠰⠶⠁⠶⠆"), "【ア】");
        assert_eq!(t.back_translate("⠐⠶⠁⠶⠂"), "{ア}");
        assert_eq!(t.back_translate("⠰⠄⠁⠠⠆"), "‘ア’");
    }

    #[test]
    fn nested_brackets() {
        let t = bt();
        assert_eq!(t.back_translate("⠤⠁⠰⠤⠃⠤⠆⠉⠤"), "「ア『イ』ウ」");
        assert_eq!(t.back_translate("⠰⠤⠤⠁⠤⠃⠤⠆"), "『「ア」イ』");
    }

    #[test]
    fn known_limit_longest_match_is_greedy() {
        // 」』（⠤⠤⠆）は、左から長く当てるので ～（⠤⠤）が先に当たり、残りの ⠆ は読めない。
        // 「」の内側に『』を入れる普通の入れ子（』」＝⠤⠆⠤）は問題ない
        assert_eq!(bt().back_translate("⠰⠤⠤⠁⠤⠤⠆"), "『「ア～");
    }

    #[test]
    fn closing_cells_without_open_bracket_read_as_kana() {
        // ⠤⠂ は 》” の形だが、開き括弧が開いていなければ 」＋ッ（「ア」ッテ）
        assert_eq!(bt().back_translate("⠤⠁⠤⠂⠟"), "「ア」ッテ");
        // { が開いていなければ ⠶⠂ は ）＋ッ
        assert_eq!(bt().back_translate("⠶⠁⠶⠂⠟"), "（ア）ッテ");
    }

    #[test]
    fn closing_bracket_after_digits_and_latin() {
        // 数字・外来語モードの途中でも閉じ括弧に当て、そこでモードを終える
        assert_eq!(bt().back_translate("⠰⠤⠼⠁⠃⠤⠆"), "『12』");
        assert_eq!(bt().back_translate("⠰⠤⠰⠁⠃⠉⠤⠆⠁"), "『abc』ア");
    }

    #[test]
    fn longer_symbols_win() {
        let t = bt();
        assert_eq!(t.back_translate("⠁⠂⠂⠂"), "ア…");
        assert_eq!(t.back_translate("⠒⠒⠕"), "→");
        assert_eq!(t.back_translate("⠪⠒⠒"), "←");
        assert_eq!(t.back_translate("⠔⠔"), "※");
        assert_eq!(t.back_translate("⠐⠵"), "○");
        assert_eq!(t.back_translate("⠠⠤"), "：");
        assert_eq!(t.back_translate("⠼⠋⠀⠰⠌⠌⠀⠼⠃"), "6 ÷2");
        assert_eq!(t.back_translate("⠁⠰⠌⠀⠃"), "ア／イ");
        assert_eq!(t.back_translate("⠼⠁⠰⠌⠀⠼⠃"), "1／2");
        assert_eq!(t.back_translate("⠁⠰⠀⠌⠃⠕"), "ア、ヤイタ"); // 、の後のヤは ／ にしない
        assert_eq!(t.back_translate("⠁⠰⠀⠌⠌"), "ア、ヤヤ"); // 、の後のヤヤは ÷ にしない
        // 途中で外れたら短いほうに戻る（ーー＋ア）
        assert_eq!(t.back_translate("⠒⠒⠁"), "ーーア");
    }

    #[test]
    fn wave_dash_after_digits() {
        // 数字モードの ⠤ は ～（⠤⠤）の頭でもある
        assert_eq!(bt().back_translate("⠼⠁⠤⠤⠼⠉"), "1～3");
    }

    #[test]
    fn table_symbol_before_foreign_word() {
        // ⠰⠏ は外字符＋p でなく %（テーブルの記号を先に当てる）
        assert_eq!(bt().back_translate("⠼⠑⠚⠰⠏"), "50%");
    }

    #[test]
    fn number_ampersand_asterisk() {
        let t = bt();
        assert_eq!(t.back_translate("⠰⠩⠼⠁"), "#1");
        assert_eq!(t.back_translate("⠰⠠⠉⠰⠩⠀⠞"), "C# ト");
        assert_eq!(t.back_translate("⠰⠠⠟⠰⠯⠰⠠⠁"), "Q&A");
        assert_eq!(t.back_translate("⠰⠡⠼⠁"), "*1");
        // 読点の後は必ずあけるので、、＋クとは並びが違う
        assert_eq!(t.back_translate("⠁⠰⠀⠩"), "ア、ク");
    }

    #[test]
    fn readings_written_in_braille_stay_as_readings() {
        // back = false の記号（丸数字・元号など）は、点字の読みのまま
        let t = bt();
        assert_eq!(t.back_translate("⠶⠼⠁⠶"), "（1）");
        assert_eq!(t.back_translate("⠛⠃⠄"), "レイワ");
    }

    #[test]
    fn two_cell_symbol_waits_in_step() {
        // ⠰ は 『（⠰⠤）や外字符の頭かもしれないので、次のセルで確定する
        let t = bt();
        let r1 = t.step('⠰', BackTransState::new());
        assert_eq!(r1.text, "");
        assert!(!r1.state.is_settled());
        let r2 = t.step('⠤', r1.state);
        assert_eq!(r2.text, "『");
        assert!(r2.state.is_settled());
    }

    // --- 逆引きできない文字（既定の Drop は読み捨て） ---

    #[test]
    fn non_braille_chars_are_dropped() {
        // 絵文字（BMP 外）・漢字・ASCII の空白や英字は出力に出さない
        assert_eq!(bt().back_translate("⠁😀⠃漢⠉ a⠋"), "アイウエ");
    }

    #[test]
    fn non_braille_char_ends_digit_mode() {
        // 未知のセルと同じく数字モードを終わらせる（続く ⠁ は「ア」）
        assert_eq!(bt().back_translate("⠼⠁😀⠁"), "1ア");
    }

    #[test]
    fn non_braille_char_settles_pending_prefix() {
        // 前置セルは結合できず、単独の記号（・）として確定する
        assert_eq!(bt().back_translate("⠐😀⠡"), "・カ");
    }

    // --- 逆引きできない文字（PassThrough はそのまま出す） ---

    fn bt_pass() -> BrailleBackTranslator {
        bt().with_unknown_char_policy(BackTransUnknownCharPolicy::PassThrough)
    }

    #[test]
    fn pass_through_keeps_non_braille_chars() {
        assert_eq!(bt_pass().back_translate("⠁😀⠃漢⠉ a⠋"), "ア😀イ漢ウ aエ");
    }

    #[test]
    fn pass_through_keeps_unknown_cells() {
        // テーブルにない点字セル（8 点の ⡁）もそのまま出す。既定では読み捨て
        assert_eq!(bt_pass().back_translate("⠁⡁⠃"), "ア⡁イ");
        assert_eq!(bt().back_translate("⠁⡁⠃"), "アイ");
    }

    #[test]
    fn pass_through_char_ends_digit_mode() {
        // Drop と同じく数字モードはそこで終わる（続く ⠁ は「ア」）
        assert_eq!(bt_pass().back_translate("⠼⠁😀⠁"), "1😀ア");
    }

    #[test]
    fn pass_through_round_trips_with_converter() {
        // 両方向を PassThrough にすれば、順変換がそのまま残した文字が往復で落ちない
        use crate::{JapaneseTranslator, UnknownCharPolicy};
        let conv = JapaneseTranslator::from_embedded()
            .unwrap()
            .with_unknown_char_policy(UnknownCharPolicy::PassThrough);
        let back = bt_pass();
        for kana in [
            "ア😀イ",
            "😀アイウ",
            "アイ😀",
            "ガ😀パ",
            "キャ😀",
            "1😀2",
            "NHK😀ラジオ",
        ] {
            let brl = conv.translate(kana).unwrap();
            assert_eq!(
                back.back_translate(brl.braille_text()),
                kana,
                "入力: {kana} 点字: {}",
                brl.braille_text()
            );
        }
    }

    // --- 逐次ステップ / フラッシュ ---

    #[test]
    fn step_defers_then_resolves() {
        let t = bt();
        let r1 = t.step('⠐', BackTransState::new());
        assert_eq!(r1.text, ""); // 前置セルは保留（出力なし）
        assert!(!r1.state.is_settled());
        let r2 = t.step('⠡', r1.state);
        assert_eq!(r2.text, "ガ");
        assert!(r2.state.is_settled());
    }

    #[test]
    fn flush_emits_pending() {
        let t = bt();
        let r1 = t.step('⠐', BackTransState::new()); // 保留
        let r2 = t.flush(r1.state);
        assert_eq!(r2.text, "・");
        assert!(r2.state.is_settled());
    }

    // --- 外国語引用符（⠦ … ⠴）---
    // 例は issue #3 の BES ファイル（つくば市点字広報・日本点字図書館）から

    #[test]
    fn foreign_quote_reads_english() {
        let t = bt();
        // ⠦ ⠴ は書かず、前後の空白は分かち書きとして残す
        assert_eq!(t.back_translate("⠦⠠⠽⠁⠓⠕⠕⠖⠴"), "Yahoo!");
        assert_eq!(t.back_translate("⠁⠀⠦⠠⠽⠁⠓⠕⠕⠖⠴⠀⠃"), "ア Yahoo! イ");
        assert_eq!(
            t.back_translate("⠦⠠⠎⠊⠝⠛⠖⠀⠠⠏⠗⠕⠙⠥⠉⠑⠙⠀⠃⠽⠀⠠⠍⠁⠗⠊⠁⠴"),
            "Sing! Produced by Maria"
        );
        // 閉じの後は日本語に戻る（⠴ はまた ン）
        assert_eq!(t.back_translate("⠦⠊⠝⠴⠀⠝⠡⠴"), "in ツカン");
    }

    #[test]
    fn foreign_quote_after_open_bracket() {
        let t = bt();
        assert_eq!(t.back_translate("⠶⠦⠠⠺⠑⠃⠀⠠⠠⠕⠏⠁⠉⠴⠶"), "（Web OPAC）");
        assert_eq!(t.back_translate("⠤⠦⠠⠠⠎⠞⠕⠗⠽⠴⠤"), "「STORY」");
        // 句点の後の二マス（読み飛ばすあき）の後も始まり
        assert_eq!(t.back_translate("⠁⠲⠀⠀⠦⠺⠑⠃⠴"), "ア。web");
    }

    #[test]
    fn foreign_quote_needs_word_start() {
        // ⠦ は空白・行頭・開き括弧・記号の直後にしか来ない。それ以外は逆引きできない文字
        assert_eq!(bt().back_translate("⠁⠦⠃"), "アイ");
        assert_eq!(bt_pass().back_translate("⠁⠦⠃"), "ア⠦イ");
        // 外字符の英字の直後も始まりではない
        assert_eq!(bt_pass().back_translate("⠰⠁⠦⠃"), "a⠦イ");
    }

    #[test]
    fn hyphen_between_digits_and_latin() {
        let t = bt();
        assert_eq!(t.back_translate("⠼⠉⠤⠰⠠⠁"), "3-A");
        assert_eq!(t.back_translate("⠼⠉⠤⠰⠭⠤⠼⠑"), "3-x-5");
        assert_eq!(t.back_translate("⠤⠼⠉⠤⠰⠠⠁⠤⠞"), "「3-A」ト");
        // 番号のピリオドの後は開き
        assert_eq!(t.back_translate("⠼⠋⠲⠤⠰⠠⠠⠥⠑⠃⠤⠎"), "6.「UEB」ノ");
        assert_eq!(t.back_translate("⠼⠃⠲⠤⠼⠉⠐⠡⠝⠤⠎"), "2.「3ガツ」ノ");
        // ⠰ が 、 なら閉じ
        assert_eq!(t.back_translate("⠤⠼⠉⠤⠰⠀⠁"), "「3」、ア");
    }

    #[test]
    fn closing_bracket_between_digits_and_kana() {
        let t = bt();
        // 前の行で開いた括弧の閉じ
        assert_eq!(t.back_translate("⠼⠃⠚⠃⠉⠤⠡⠑"), "2023」カラ");
        assert_eq!(t.back_translate("⠤⠟⠴⠐⠳⠀⠼⠃⠁⠤⠞"), "「テンジ 21」ト");
        // 後ろが空白・末尾なら、前の段落で開いた括弧の閉じ
        assert_eq!(t.back_translate("⠼⠃⠁⠤⠀⠞"), "21」ト");
        assert_eq!(t.back_translate("⠼⠃⠁⠤"), "21」");
        // 長い記号が先
        assert_eq!(t.back_translate("⠼⠁⠤⠤⠣"), "1～キ");
        // 番号のピリオドや、後ろが記号のときは開き
        assert_eq!(t.back_translate("⠼⠃⠲⠤⠡⠃⠤⠎"), "2.「カイ」ノ");
        assert_eq!(t.back_translate("⠼⠉⠚⠤⠢⠤⠱⠃"), "30「？」サイ");
        assert_eq!(t.back_translate("⠼⠉⠤⠐⠡"), "3」ガ");
    }

    #[test]
    fn latin_exit_before_kana() {
        let t = bt();
        // つなぎ符は書かない。後ろはかなとして読む（⠥ は u でなく ハ）
        assert_eq!(t.back_translate("⠰⠠⠭⠤⠻⠴⠔"), "Xセンヲ");
        assert_eq!(t.back_translate("⠰⠠⠠⠏⠙⠋⠤⠥⠴"), "PDFハン");
        assert_eq!(t.back_translate("⠰⠠⠠⠉⠞⠤⠘⠺⠒"), "CTジョー");
        assert_eq!(t.back_translate("⠦⠛⠊⠋⠞⠴⠤⠫⠴"), "giftケン");
        // 記号の後もつなぎ符ではない（A.「… の開き）
        assert_eq!(t.back_translate("⠰⠠⠁⠲⠤⠡⠃⠤⠎"), "A.「カイ」ノ");
        // 空白をはさめばつなぎ符ではない
        assert_eq!(t.back_translate("⠦⠠⠎⠓⠊⠋⠞⠴⠀⠣⠒"), "Shift キー");
        assert_eq!(t.back_translate("⠰⠠⠎⠓⠊⠋⠞⠀⠣⠒"), "Shift キー");
    }

    #[test]
    fn latin_exit_or_hyphen_or_bracket() {
        let t = bt();
        // 後ろに外字符・数符が続けばハイフン
        assert_eq!(t.back_translate("⠰⠠⠠⠍⠎⠤⠰⠠⠠⠙⠕⠎"), "MS-DOS");
        assert_eq!(t.back_translate("⠰⠠⠁⠤⠼⠙"), "A-4");
        // 「 が開いていれば閉じ（⠰ が 、 のときも）
        assert_eq!(t.back_translate("⠤⠰⠠⠠⠙⠧⠙⠤⠔"), "「DVD」ヲ");
        assert_eq!(t.back_translate("⠤⠰⠠⠠⠙⠧⠙⠤"), "「DVD」");
        assert_eq!(t.back_translate("⠤⠰⠠⠁⠤⠰⠀⠃"), "「A」、イ");
        assert_eq!(t.back_translate("⠤⠦⠛⠊⠋⠞⠴⠤⠞"), "「gift」ト");
        // 長い記号が先
        assert_eq!(t.back_translate("⠰⠠⠁⠤⠤⠰⠠⠉"), "A～C");
        assert_eq!(t.back_translate("⠰⠤⠦⠛⠊⠋⠞⠴⠤⠆⠞"), "『gift』ト");
    }

    #[test]
    fn kana_connector() {
        let t = bt();
        // 開いていない「の点字がかなの間にあればつなぎ符（英字の後と同じ）
        assert_eq!(t.back_translate("⠾⠾⠤⠈⠕⠴"), "モモチャン");
        assert_eq!(t.back_translate("⠊⠤⠛⠝⠀⠣⠟⠤⠈⠕⠴"), "オレツ キテチャン");
        // 「 が開いていれば閉じ。かなの後は 」ト のような閉じが多く、次の ⠤ を見る先読みは
        // かえって読み違えるので使わない（英字の後とは違う）
        assert_eq!(t.back_translate("⠤⠾⠾⠤⠈⠕⠴⠤"), "「モモ」チャン」");
        assert_eq!(t.back_translate("⠤⠁⠃⠤⠞⠀⠤⠉⠋⠤⠞"), "「アイ」ト 「ウエ」ト");
    }

    #[test]
    fn letter_symbol_connector() {
        let t = bt();
        // 伏せ字（class = "letter"）はかなと同じ文字。後ろの ⠤＋かなはつなぎ符
        assert_eq!(t.back_translate("⠐⠵⠐⠵⠤⠌⠵"), "○○ヤマ");
        assert_eq!(t.back_translate("⠐⠵⠐⠵⠤⠈⠕⠴"), "○○チャン");
        assert_eq!(t.back_translate("⠐⠵⠐⠵⠀⠱⠴"), "○○ サン");
        // 「 が開いていれば閉じ（かなの後と同じ）
        assert_eq!(t.back_translate("⠤⠐⠵⠐⠵⠤⠈⠕⠴"), "「○○」チャン");
        // 英字の後の ⠤ の先も文字とみなす
        assert_eq!(t.back_translate("⠰⠠⠞⠤⠐⠵⠐⠵"), "T○○");
        // 順変換との往復
        let conv = crate::JapaneseTranslator::from_embedded().unwrap();
        for kana in ["○○ヤマ", "○○ サント ▲▲ サン", "★★ホテル"] {
            let brl = conv.translate(kana).unwrap();
            assert_eq!(t.back_translate(brl.braille_text()), kana);
        }
    }

    #[test]
    fn toggle_parts_from_table() {
        let t = bt();
        let keys = |cell: char| -> Vec<String> {
            let mut v: Vec<String> = t.toggle_parts[&cell]
                .iter()
                .map(|(key, i)| format!("{}@{i}", key.iter().collect::<String>()))
                .collect();
            v.sort();
            v
        };
        // ”＝⠤⠂ は 」＋ッ とも読めるので入らない
        assert_eq!(keys('⠤'), ["⠐⠤@1", "⠠⠤@1", "⠤⠆@0", "⠤⠤@0", "⠤⠤@1", "⠰⠤@1"]);
        // }＝⠶⠂ も （）＋ッ とも読めるので入らない
        assert_eq!(keys('⠶'), ["⠐⠶@1", "⠰⠶@1", "⠶⠆@0"]);
    }

    #[test]
    fn latin_exit_in_open_bracket_looks_ahead() {
        let t = bt();
        // 次の ⠤ の前が空白でない（閉じ）→ この ⠤ はつなぎ符
        assert_eq!(t.back_translate("⠤⠃⠃⠀⠰⠠⠞⠤⠈⠱⠝⠀⠣⠟⠤"), "「イイ Tシャツ キテ」");
        assert_eq!(t.back_translate("⠤⠰⠠⠠⠞⠧⠤⠈⠪⠩⠜⠤"), "「TVキョクヨ」");
        assert_eq!(t.back_translate("⠤⠦⠛⠊⠋⠞⠴⠤⠫⠴⠤"), "「giftケン」");
        // 次の ⠤ が空白の後（開き）か、次が無ければ閉じ
        assert_eq!(t.back_translate("⠤⠰⠠⠁⠤⠞⠀⠤⠁⠤"), "「A」ト 「ア」");
        assert_eq!(t.back_translate("⠤⠰⠠⠠⠙⠧⠙⠤⠔"), "「DVD」ヲ");
        // ほかの記号の ⠤（～・』）や、数字の間のハイフンは数えない
        assert_eq!(t.back_translate("⠤⠰⠠⠁⠤⠞⠀⠼⠁⠤⠤⠼⠃"), "「A」ト 1～2");
        assert_eq!(t.back_translate("⠤⠰⠠⠁⠤⠞⠀⠼⠃⠤⠼⠁"), "「A」ト 2-1");
        assert_eq!(t.back_translate("⠤⠰⠠⠁⠤⠞⠀⠤⠼⠉⠤⠰⠀⠁"), "「A」ト 「3」、ア");
        // 1 セルずつ読むと先が見えないので閉じ
        let mut state = BackTransState::new();
        let mut out = String::new();
        for cell in "⠤⠰⠠⠠⠞⠧⠤⠈⠪⠩⠜⠤".chars() {
            let r = t.step(cell, state);
            out.push_str(&r.text);
            state = r.state;
        }
        out.push_str(&t.flush(state).text);
        assert_eq!(out, "「TV」キョクヨ」");
    }

    #[test]
    fn foreign_quote_capitals() {
        let t = bt();
        // 大文字符・大文字語符（英字でないもの・空白まで）
        assert_eq!(t.back_translate("⠦⠠⠉⠓⠁⠞⠠⠠⠛⠏⠞⠴"), "ChatGPT");
        assert_eq!(t.back_translate("⠦⠠⠠⠅⠅⠤⠍⠁⠙⠑⠴"), "KK-made");
        assert_eq!(t.back_translate("⠦⠠⠠⠍⠎⠲⠀⠠⠠⠍⠁⠇⠇⠑⠞⠎⠴"), "MS. MALLETS");
        assert_eq!(t.back_translate("⠦⠊⠠⠏⠓⠕⠝⠑⠂⠀⠊⠠⠏⠁⠙⠴"), "iPhone, iPad");
        // 大文字句符は大文字終止符まで
        assert_eq!(t.back_translate("⠦⠠⠠⠠⠁⠃⠀⠉⠙⠠⠄⠀⠑⠴"), "AB CD e");
    }

    #[test]
    fn foreign_quote_symbols_and_digits() {
        let t = bt();
        // 2 セルの記号（& ＝ ⠈⠯）
        assert_eq!(t.back_translate("⠦⠅⠝⠊⠞⠀⠈⠯⠀⠎⠑⠺⠊⠝⠛⠴"), "knit & sewing");
        assert_eq!(t.back_translate("⠦⠉⠕⠤⠑⠝⠴"), "co-en");
        // 数符のあと a–j は数字。小数点は数字の続き。a–j を英字に戻すのは ⠰
        assert_eq!(t.back_translate("⠦⠼⠃⠚⠃⠋⠴"), "2026");
        assert_eq!(t.back_translate("⠦⠼⠉⠲⠁⠙⠴"), "3.14");
        assert_eq!(t.back_translate("⠦⠼⠁⠰⠁⠴"), "1a");
        assert_eq!(t.back_translate("⠦⠼⠁⠭⠴"), "1x");
        // 中の ⠦ は疑問符
        assert_eq!(t.back_translate("⠦⠠⠺⠓⠁⠞⠦⠴"), "What?");
    }

    #[test]
    fn foreign_quote_streams_cell_by_cell() {
        // ⠠ は大文字終止符・ダッシュの頭なので、次のセルまで確定を待つ
        let t = bt();
        let mut state = BackTransState::new();
        let mut out = String::new();
        for cell in "⠦⠠⠁⠴".chars() {
            let r = t.step(cell, state);
            out.push_str(&r.text);
            state = r.state;
        }
        out.push_str(&t.flush(state).text);
        assert_eq!(out, "A");
    }

    #[test]
    fn aligned_foreign_quote() {
        // 開きは後の英字に、閉じは前の英字に含める
        let r = bt().back_translate_aligned("⠁⠀⠦⠁⠃⠴⠀⠃");
        let spans: Vec<(usize, usize, &str)> = r
            .segments
            .iter()
            .map(|s| (s.cell_start, s.cell_end, s.text.as_str()))
            .collect();
        assert_eq!(
            spans,
            vec![
                (0, 1, "ア"),
                (1, 2, " "),
                (2, 4, "a"),
                (4, 6, "b"),
                (6, 7, " "),
                (7, 8, "イ"),
            ]
        );
    }

    #[test]
    fn no_conversion_table_has_no_foreign_quote() {
        // 無変換の表では ⠦ は数字の 8。外国語引用符を宣言していない
        let table = crate::embedded_table("japanese_no_conversion").unwrap();
        assert!(BrailleBackTranslator::new(table).quote.is_none());
        assert!(bt().quote.is_some());
    }

    // --- 順変換との往復 ---

    #[test]
    fn round_trip_via_converter() {
        use crate::JapaneseTranslator;
        let conv = JapaneseTranslator::from_embedded().unwrap();
        let back = bt();
        for kana in [
            "アイウエオ",
            "ガギグゲゴ",
            "キャシュチョ",
            "パピプペポ",
            "ッー",
            "「アイウエオ」",
            "ア（イ）ウ",
            "「ア」「イ」",
            "「アイ。」ト",
            "『アイ』",
            "「ア『イ』ウ」",
            "“アイ”",
            "【アイ】",
            "‘アイ’",
            "「ア」ッテ",
            "1～3",
            "ア～イ",
            "8ジ～17ジ",
            "ア～ ソー",
            "50%",
            "#1",
            "C#ト",
            "Q&A",
            "*1",
            // 記号の後にあけずに続く外国語引用符
            "#Twitterデ",
            "トヨタ&Microsoft",
            "ア～Twitter",
            "○Twitter",
            "（ア）Twitter",
            "○ア",
            "「100」ト",
            "「100」",
            "「100エン」",
            "1レツ",
            "03-1234-5678",
        ] {
            let brl = conv.translate(kana).unwrap();
            assert_eq!(
                back.back_translate(brl.braille_text()),
                kana,
                "入力: {kana}"
            );
        }
    }

    // --- アラインメント（ガイド表示用） ---

    /// セグメントを (cell_start, cell_end, text) のタプル列に落とす。
    fn segs(r: &BackTransResult) -> Vec<(usize, usize, &str)> {
        r.segments
            .iter()
            .map(|s| (s.cell_start, s.cell_end, s.text.as_str()))
            .collect()
    }

    #[test]
    fn aligned_simple() {
        let r = bt().back_translate_aligned("⠁⠃⠉");
        assert_eq!(r.text, "アイウ");
        assert_eq!(segs(&r), vec![(0, 1, "ア"), (1, 2, "イ"), (2, 3, "ウ")]);
    }

    #[test]
    fn aligned_non_braille_absorbed_into_next_segment() {
        // 読み捨てた文字のセルは後続のセグメントに含まれる（インデックスはコードポイント単位）
        let r = bt().back_translate_aligned("⠁😀⠃");
        assert_eq!(r.text, "アイ");
        assert_eq!(segs(&r), vec![(0, 1, "ア"), (1, 3, "イ")]);
    }

    #[test]
    fn aligned_trailing_non_braille_has_no_segment() {
        let r = bt().back_translate_aligned("⠁😀");
        assert_eq!(r.text, "ア");
        assert_eq!(segs(&r), vec![(0, 1, "ア")]);
    }

    #[test]
    fn aligned_pass_through_gets_own_segment() {
        // PassThrough なら、そのまま出した文字はその文字だけのセグメントになる
        let r = bt_pass().back_translate_aligned("⠁😀⠃");
        assert_eq!(r.text, "ア😀イ");
        assert_eq!(segs(&r), vec![(0, 1, "ア"), (1, 2, "😀"), (2, 3, "イ")]);
    }

    #[test]
    fn aligned_voiced_spans_two_cells() {
        // ガ ＝ ⠐⠡ は両セルにまたがる 1 セグメント
        let r = bt().back_translate_aligned("⠐⠡");
        assert_eq!(segs(&r), vec![(0, 2, "ガ")]);
    }

    #[test]
    fn aligned_compound_spans_two_cells() {
        // キャ ＝ ⠈⠡（2 文字でも 1 セグメント）
        let r = bt().back_translate_aligned("⠈⠡");
        assert_eq!(segs(&r), vec![(0, 2, "キャ")]);
    }

    #[test]
    fn aligned_digit_flag_absorbed() {
        // 数符 ⠼ は後続の "1" に吸収される
        let r = bt().back_translate_aligned("⠼⠁⠃");
        assert_eq!(r.text, "12");
        assert_eq!(segs(&r), vec![(0, 2, "1"), (2, 3, "2")]);
    }

    #[test]
    fn aligned_trailing_space_absorbed() {
        // 。の trailing スペース 2 つは「。」のセグメントに吸収される
        let r = bt().back_translate_aligned("⠲⠀⠀");
        assert_eq!(r.text, "。");
        assert_eq!(segs(&r), vec![(0, 3, "。")]);
    }

    #[test]
    fn aligned_two_cell_bracket_spans_both_cells() {
        let r = bt().back_translate_aligned("⠰⠤⠁⠤⠆");
        assert_eq!(segs(&r), vec![(0, 2, "『"), (2, 3, "ア"), (3, 5, "』")]);
    }

    #[test]
    fn aligned_unfinished_symbol_splits_per_cell() {
        // ⠒⠒ は → の途中だが、⠁ が来て外れたので ー・ー・ア に分かれる
        let r = bt().back_translate_aligned("⠒⠒⠁");
        assert_eq!(segs(&r), vec![(0, 1, "ー"), (1, 2, "ー"), (2, 3, "ア")]);
    }

    #[test]
    fn aligned_digit_joiner_and_hyphen() {
        // つなぎ符は後続の文字に吸収、ハイフンはそれだけのセグメント
        let r = bt().back_translate_aligned("⠼⠁⠤⠛");
        assert_eq!(segs(&r), vec![(0, 2, "1"), (2, 4, "レ")]);
        let r = bt().back_translate_aligned("⠼⠉⠤⠼⠁");
        assert_eq!(segs(&r), vec![(0, 2, "3"), (2, 3, "-"), (3, 5, "1")]);
    }

    #[test]
    fn aligned_bracket_pair() {
        let r = bt().back_translate_aligned("⠤⠁⠤");
        assert_eq!(segs(&r), vec![(0, 1, "「"), (1, 2, "ア"), (2, 3, "」")]);
    }

    #[test]
    fn aligned_flush_then_current_split() {
        // ⠐ が結合できず「・」、続く ⠁ が「ア」→ セルごとに分かれる
        let r = bt().back_translate_aligned("⠐⠁");
        assert_eq!(r.text, "・ア");
        assert_eq!(segs(&r), vec![(0, 1, "・"), (1, 2, "ア")]);
    }

    #[test]
    fn aligned_text_matches_back_translate() {
        let t = bt();
        for brl in ["⠪⠴⠇⠗⠄⠰⠀⠻⠡⠃⠖⠀⠀", "⠼⠉⠲⠀⠀⠁⠙", "⠰⠠⠠⠝⠓⠅⠀⠑⠐⠳⠊"]
        {
            let r = t.back_translate_aligned(brl);
            assert_eq!(r.text, t.back_translate(brl), "入力: {brl}");
            // セグメントのテキスト連結は全文と一致
            let joined: String = r.segments.iter().map(|s| s.text.as_str()).collect();
            assert_eq!(joined, r.text, "入力: {brl}");
        }
    }
}
