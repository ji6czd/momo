//! 日本語の行の中の、**外国語引用符**（⠦ … ⠴）で囲む英語の範囲を決める。
//!
//! 語・句・文にあたる英語は外国語引用符で囲んで英語点字（UEB grade 1）で書き、略称や単位は
//! 外字符（⠰）で書く。どちらで書くかは後ろの語まで見ないと決まらないので、
//! [`JapaneseTranslator`](crate::JapaneseTranslator) は変換の前に [`find_spans`] で行全体の
//! 範囲を求めておく。
//!
//! # 規則
//!
//! 「ブロック」は空白で区切られた ASCII の並び。かな・和文の記号と、`"` のように引用符の中で
//! 書けない記号は区切りになる。次のどちらかを満たす範囲を囲む（数は表の
//! `[flags.foreign_quote]` で決める）。
//!
//! 1. 英数字の連続の中に英字が `min_letters` 文字以上あり、小文字を含む（Twitter）。
//!    大文字だけの語は略称とみなす（DAISY、UNESCO）。
//! 2. 英字で始まるブロックが続けて並び、2 文字以上の語が `min_blocks` 以上ある（iPad Air）。
//!    1 文字のブロックは語に数えない（記号の列挙「A B C」、頭文字「G. H.」）。数字で始まる
//!    ブロックは語に数えず、並びもそこで切る（「100V 60Hz」）。
//!
//! 範囲は、英語にはさまれた数字・記号も含めて一つにする（Windows 11 Pro）。後ろの数字も
//! 中に入れるが（Windows 95）、かなが直接続くものは助数詞でありうるので外に出す。前の数字は
//! 外に出す。URL・メールアドレス・ファイル名は情報処理用点字で書くものなので、範囲に入れない。
//!
//! 2026-12 に、公開の BES 78 冊などを逆変換してから順変換し直して確かめた。元の引用符
//! 1,134 か所のうち 892 か所は範囲まで同じ、82 か所は範囲の一部が違い、160 か所は外字符になる
//! （大文字だけの固有名、me・in・mind などの短い語）。

use crate::english_translator::EnglishTranslator;
use crate::table::{Table, foreign_quote_reading_table};
use std::ops::Range;
use std::sync::LazyLock;

/// 外国語引用符の中を書く英語点字の変換器。逆変換が読むのと同じ表（組み込みの UEB grade 1）。
static TRANSLATOR: LazyLock<EnglishTranslator> =
    LazyLock::new(|| EnglishTranslator::new(foreign_quote_reading_table().clone()));

/// 外国語引用符で囲んだ英語。
pub(crate) struct Quoted {
    /// 開き・閉じを含む点字。
    pub braille: String,
    /// 範囲の文字 → `braille` の位置。先頭の文字は開き（⠦）の位置を指す。
    pub positions: Vec<usize>,
}

/// 範囲 `span`（[`find_spans`] の要素）を、外国語引用符で囲んだ英語点字にする。
pub(crate) fn translate_span(span: &[char], table: &Table) -> Quoted {
    let quote = &table.flag_foreign_quote;
    // 範囲に入る ’ は英字にはさまれたものだけ（[`Finder::writable`]）なのでアポストロフィ
    let text: String = span
        .iter()
        .map(|&c| if c == '’' { '\'' } else { c })
        .collect();
    let english = TRANSLATOR.translate(&text);
    let open_len = quote.entry_prefix.chars().count();
    let mut positions: Vec<usize> = english
        .src_to_braille()
        .iter()
        .map(|p| p + open_len)
        .collect();
    if let Some(first) = positions.first_mut() {
        *first = 0;
    }
    Quoted {
        braille: format!(
            "{}{}{}",
            quote.entry_prefix,
            english.braille_text(),
            quote.exit_suffix
        ),
        positions,
    }
}

/// `chars`（幅正規化済みの行）から、外国語引用符で囲む範囲を前から順に返す。
/// 範囲どうしは重ならない。表に `[flags.foreign_quote]` の条件が無ければ空。
pub(crate) fn find_spans(chars: &[char], table: &Table) -> Vec<Range<usize>> {
    let quote = &table.flag_foreign_quote;
    if quote.entry_prefix.is_empty()
        || (quote.min_letters == 0 && quote.min_blocks == 0)
        || !chars.iter().any(char::is_ascii_alphabetic)
    {
        return Vec::new();
    }
    let finder = Finder {
        chars,
        table,
        ueb: TRANSLATOR.table(),
    };
    finder
        .groups()
        .into_iter()
        .map(|group| finder.trim(group))
        .filter(|span| finder.qualifies(span.clone()))
        .collect()
}

struct Finder<'a> {
    chars: &'a [char],
    /// 日本語の表。
    table: &'a Table,
    /// 引用符の中を書く英語の表。
    ueb: &'a Table,
}

impl Finder<'_> {
    /// 引用符の中で書ける文字か。`"` は UEB の閉じが ⠴ で、外国語引用符の閉じと
    /// 見分けられないので書けない（記号の表でなく `[quotes]` にあるので、ここで外れる）。
    fn writable(&self, i: usize) -> bool {
        let c = self.chars[i];
        let letter_at = |k: usize| self.chars.get(k).is_some_and(char::is_ascii_alphabetic);
        c == ' '
            || c.is_ascii_alphanumeric()
            || (c.is_ascii() && has_symbol(self.ueb, c))
            // Don’t のアポストロフィ
            || (c == '’' && i > 0 && letter_at(i - 1) && letter_at(i + 1))
    }

    /// 書ける文字の並びを、URL などのブロックで切ったもの。
    fn groups(&self) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.chars.len() {
            if !self.writable(i) {
                i += 1;
                continue;
            }
            let start = i;
            while i < self.chars.len() && self.writable(i) {
                i += 1;
            }
            let mut from = start;
            for block in self.blocks(start..i) {
                if self.is_address(block.clone()) {
                    out.push(from..block.start);
                    from = block.end;
                }
            }
            out.push(from..i);
        }
        out
    }

    /// 空白で区切られたブロック。
    fn blocks(&self, range: Range<usize>) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut start = None;
        for i in range.clone() {
            match (self.chars[i] == ' ', start) {
                (true, Some(s)) => {
                    out.push(s..i);
                    start = None;
                }
                (false, None) => start = Some(i),
                _ => {}
            }
        }
        if let Some(s) = start {
            out.push(s..range.end);
        }
        out
    }

    /// URL・メールアドレス・ファイル名など、情報処理用点字で書くブロックか。
    fn is_address(&self, block: Range<usize>) -> bool {
        let b = &self.chars[block];
        let word = b.iter().position(char::is_ascii_alphanumeric).unwrap_or(0);
        b.iter().any(|c| matches!(c, '@' | '\\' | '_'))
            || b.windows(3).any(|w| w == [':', '/', '/'])
            || b[word..].starts_with(&['w', 'w', 'w', '.'])
            // example.com、index.html（Ph.D. や U.S. は「.」の後が 1 文字なので当たらない）
            || b.windows(4).any(|w| {
                w[0].is_ascii_alphanumeric()
                    && w[1] == '.'
                    && w[2].is_ascii_alphabetic()
                    && w[3].is_ascii_alphabetic()
            })
    }

    /// 両端の、英語に属さない空白・記号・数字を外す。
    fn trim(&self, group: Range<usize>) -> Range<usize> {
        let Range { mut start, mut end } = group;
        while start < end {
            let head = self.chars[start];
            let tail = self.chars[end - 1];
            // 先頭。日本語の表で書ける記号は外に出す
            let partner = self.partner(start, start..end);
            if is_open(head) && partner == Some(end - 1) {
                start += 1;
                end -= 1; // 全体を囲む一組
                continue;
            }
            if head == ' '
                || (is_open(head) && partner.is_none())
                || is_close(head)
                || (!is_open(head) && !head.is_ascii_alphanumeric() && has_symbol(self.table, head))
            {
                start += 1;
                continue;
            }
            // 末尾。語を閉じる「.」「,」「!」「?」は中に残す
            if tail == ' '
                || is_open(tail)
                || matches!(tail, '-' | '/')
                || (is_close(tail) && self.partner(end - 1, start..end).is_none())
            {
                end -= 1;
                continue;
            }
            // 英字のないブロック
            let has_letter =
                |r: &Range<usize>| self.chars[r.clone()].iter().any(char::is_ascii_alphabetic);
            let blocks = self.blocks(start..end);
            let (first, last) = (&blocks[0], &blocks[blocks.len() - 1]);
            if !has_letter(first) {
                start = first.end;
                continue;
            }
            if !has_letter(last) {
                let is_number = self.chars[last.clone()].iter().any(char::is_ascii_digit);
                if !is_number || self.chars.get(end).copied().is_some_and(is_kana) {
                    end = last.start;
                    continue;
                }
            }
            break;
        }
        start..end
    }

    /// `at` の括弧と対になる括弧の位置（`range` の中で、入れ子を数えて）。
    fn partner(&self, at: usize, range: Range<usize>) -> Option<usize> {
        let c = self.chars[at];
        let (open, close) = BRACKETS.into_iter().find(|&(o, c2)| c == o || c == c2)?;
        let forward = c == open;
        let mut depth = 0usize;
        let mut visit = |i: usize| {
            let x = self.chars[i];
            if x == c {
                depth += 1;
            } else if x == open || x == close {
                depth -= 1;
            }
            depth == 0
        };
        if forward {
            (at..range.end).find(|&i| visit(i))
        } else {
            (range.start..=at).rev().find(|&i| visit(i))
        }
    }

    /// 外国語引用符で囲む範囲か（モジュールの説明の規則 1・2）。
    fn qualifies(&self, span: Range<usize>) -> bool {
        let quote = &self.table.flag_foreign_quote;
        let chars = &self.chars[span.clone()];
        let has_word = || {
            chars.split(|c| !c.is_ascii_alphanumeric()).any(|run| {
                count_letters(run) >= quote.min_letters && run.iter().any(char::is_ascii_lowercase)
            })
        };
        let has_phrase = || {
            let mut words = 0;
            self.blocks(span.clone()).into_iter().any(|block| {
                let b = &self.chars[block];
                let word = b.iter().position(char::is_ascii_alphanumeric);
                match word.map(|w| &b[w..]) {
                    Some(w) if w[0].is_ascii_alphabetic() => {
                        // ハイフン・アポストロフィでつないだ語（co-en、I'm）は一つの語
                        let len = w
                            .iter()
                            .take_while(|c| {
                                c.is_ascii_alphabetic() || matches!(c, '-' | '\'' | '’')
                            })
                            .count();
                        if count_letters(&w[..len]) >= 2 {
                            words += 1;
                        }
                    }
                    _ => words = 0,
                }
                words >= quote.min_blocks
            })
        };
        (quote.min_letters > 0 && has_word()) || (quote.min_blocks > 0 && has_phrase())
    }
}

const BRACKETS: [(char, char); 4] = [('(', ')'), ('[', ']'), ('{', '}'), ('<', '>')];

fn is_open(c: char) -> bool {
    BRACKETS.iter().any(|b| b.0 == c)
}

fn is_close(c: char) -> bool {
    BRACKETS.iter().any(|b| b.1 == c)
}

fn is_kana(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー')
}

fn count_letters(chars: &[char]) -> usize {
    chars.iter().filter(|c| c.is_ascii_alphabetic()).count()
}

/// 表の英字用の記号に `c` があるか。
fn has_symbol(table: &Table, c: char) -> bool {
    table
        .punct_latin
        .contains_key(c.encode_utf8(&mut [0; 4]) as &str)
}

// ============================================================
// テスト
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// 囲む範囲を ⟨ ⟩ で示す。
    fn mark(text: &str) -> String {
        let table = Table::embedded().unwrap();
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::new();
        let mut at = 0;
        for span in find_spans(&chars, &table) {
            out.extend(&chars[at..span.start]);
            out.push('⟨');
            out.extend(&chars[span.clone()]);
            out.push('⟩');
            at = span.end;
        }
        out.extend(&chars[at..]);
        out
    }

    /// `want` の ⟨ ⟩ を除いたものを入力にして、範囲が一致することを確かめる。
    fn check(cases: &[&str]) {
        for want in cases {
            let input = want.replace(['⟨', '⟩'], "");
            assert_eq!(&mark(&input), want);
        }
    }

    #[test]
    fn long_words() {
        check(&[
            "ナマエワ ⟨William⟩デス。",
            "キュー⟨Twitter⟩ノ アカウント", // あきの有無は見ない
            "⟨WebAssembly⟩ワ",
            "（⟨social⟩）",
            "⟨Yahoo!⟩ オークション",
            "GDP",
            "Zoomデ カイギ", // 4 文字
            "スーkm",
            "AB345",
        ]);
    }

    #[test]
    fn capitals_only_are_abbreviations() {
        check(&["DAISY トショ", "HTTPSヤ RDBMS", "COVID19", "UNESCOノ SDGs"]);
        // 二語以上なら句
        check(&["⟨TSUKUBA CITY NEWS⟩", "（⟨MS. MALLETS⟩）"]);
    }

    #[test]
    fn phrases() {
        check(&[
            "⟨iPad Air⟩ヲ",
            "⟨AT&T Park⟩ト R&Dノ",
            "（⟨Web OPAC⟩）モ",
            "「⟨Singin' in the Rain⟩」ヲ",
            "⟨We are one⟩ト",
            "ガイジュ 2 ⟨co-en We⟩",
        ]);
    }

    #[test]
    fn single_letters_are_not_words() {
        check(&[
            "ハイリョ：A B C D E G I K",
            "G. H. ミード",
            "（JIS T0923）",
            "T V クランマー",
            "R & D",
        ]);
        // 並びは切らない
        check(&["⟨A DOZEN A DAY⟩ ガ", "⟨MY A B LIST⟩"]);
    }

    #[test]
    fn units_are_not_words() {
        check(&["ハバ10cm タカサ 20cm、100V 60Hzノ", "5 kHz 50 Hz", "3D CG"]);
    }

    #[test]
    fn numbers_and_symbols_between_words() {
        check(&[
            "キノー ⟨Windows 11 Pro⟩ヲ",
            "⟨knit & sewing KK-made⟩",
            "⟨iPhone, iPad⟩ トーノ",
        ]);
    }

    #[test]
    fn numbers_at_the_ends() {
        check(&[
            "⟨Windows 95⟩ ガ",
            "（⟨Canute 360⟩）ガ",
            "（⟨Durkheim 1960: 119⟩）",
            "⟨Windows 95⟩、ソノタ",
            "⟨iPhone⟩ 15ト ⟨iPad Air⟩ヲ", // かなが直接続く数字は助数詞かもしれない
            "⟨Android⟩ 5ダイ",
            "2025 ⟨World Cup⟩",
        ]);
    }

    #[test]
    fn addresses_are_left_alone() {
        check(&[
            "クワシクワ https://www.example.com/index.htmlヲ ミテ",
            "メールワ foo@example.comマデ",
            "www.example.jp",
            "README_first.txt",
            "Node.jsト C++ト ⟨Microsoft Edge⟩ヲ",
            "⟨Visit⟩ example.com ⟨today please⟩",
            "⟨John Ph.D. Smith⟩",
        ]);
    }

    #[test]
    fn symbols_at_the_ends() {
        check(&[
            "(⟨Windows⟩)",
            "⟨Windows⟩(マック)",
            "ア(マック ⟨Windows⟩)",
            "⟨Windows (TM)⟩ ト",
            "(⟨Web (OPAC) page⟩)",
            "⟨Windows⟩/マック",
            "⟨Windows⟩-ケイ",
            "ア-⟨Windows⟩",
            "カレワ\"⟨Hello, world!⟩\"ト",
        ]);
    }

    #[test]
    fn typographic_apostrophe() {
        check(&["⟨I don’t know⟩ト", "‘⟨mediated⟩’ノ"]);
        let table = Table::embedded().unwrap();
        let chars: Vec<char> = "Don’t".chars().collect();
        assert_eq!(translate_span(&chars, &table).braille, "⠦⠠⠙⠕⠝⠄⠞⠴");
    }

    #[test]
    fn needs_conditions_in_table() {
        // 無変換の表は外国語引用符を宣言していない
        let table = crate::embedded_table("japanese_no_conversion").unwrap();
        let chars: Vec<char> = "Windows 11 Pro".chars().collect();
        assert!(find_spans(&chars, &table).is_empty());
    }
}
