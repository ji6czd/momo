//! momo の読み（点字の仮名とマスあけ）を、句ごとに分ける。
//!
//! 仮名は書き換えない。「センセイ」を「センセー」、「イウ」を「ユー」のように発音へ寄せると、
//! スクリーンリーダーで原文の違いを聞き分けられなくなる。助詞の ワ・エ は momo の読みに入っている。
//!
//! ここで足すのは、仮名でないものの読みと句の切れ目だけ。
//! - 数字は数字のまま残っているので、仮名にする（[`crate::number`]）。
//! - 英字を仮名にする（[`crate::latin`]）。
//! - `%` などの記号に読みを付ける。
//! - 英字の後の助詞は点字ではあけるが、句としては続ける（`NHK デ` → `エヌエイチケーデ`）。

use std::sync::Arc;

use crate::latin;
use crate::number::{self, Counter};

/// 句のアクセント。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Accent {
    /// 決めていない（推定に任せる）。
    #[default]
    Auto,
    /// 平板。
    Flat,
    /// `n` 拍目の直後で下がる（1 始まり）。
    Fall(u8),
}

/// 句の後の区切り。記号が続くときは、ここで後にあるものを優先する。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pause {
    /// momo のマスあけ。
    Word,
    /// 中黒（・）と斜線。
    Dot,
    /// かぎ括弧と引用符。
    Quote,
    /// 丸括弧などの括弧。
    Bracket,
    /// …・―・：・〜 など。
    Symbol,
    /// 読点。
    Comma,
    /// 文の終わり。
    Sentence,
}

impl Pause {
    /// 息をつく所か。アクセントの推定では、ここで文を区切る。
    pub fn is_breath(self) -> bool {
        self >= Self::Bracket
    }
}

/// ひと続きに読む句。momo のマスあけと記号で区切ったもの。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phrase {
    /// 読みのカタカナ。数字・英字・記号も仮名になっている。
    pub kana: String,
    /// `kana` の i 文字目を生んだ原文の文字位置。数字と英字の読みは、最後の字の位置になる。
    pub sources: Vec<usize>,
    pub accent: Accent,
    /// 句の後の区切り。
    pub pause: Pause,
    /// 閉じ括弧の後に、あけずに続いている（`「8時だ」と` の `8時だ`）。
    /// 無音を入れないなら、次の句とひと続きに読む。
    pub joined: bool,
}

/// 1 文。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Utterance {
    pub phrases: Vec<Phrase>,
    pub question: bool,
    /// 原文（この文だけでなく、渡されたもの全体）。[`Phrase::sources`] が指す。
    pub source: Arc<[char]>,
}

/// 句を空白で、休止を `、` で区切って書く。
impl std::fmt::Display for Utterance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, phrase) in self.phrases.iter().enumerate() {
            f.write_str(&phrase.kana)?;
            if i + 1 == self.phrases.len() {
                f.write_str(if self.question { "？" } else { "。" })?;
            } else if phrase.pause.is_breath() {
                f.write_str("、")?;
            } else if !phrase.joined {
                f.write_str(" ")?;
            }
        }
        Ok(())
    }
}

/// [`pronounce`] の結果。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Speech {
    pub utterances: Vec<Utterance>,
    /// 読み方が分からず、読み飛ばした文字。
    pub skipped: Vec<char>,
}

/// `kana` は momo の出力、`sources[i]` は `kana` の i 文字目を生んだ `source` の文字位置。
pub fn pronounce(source: &str, kana: &str, sources: &[usize]) -> Speech {
    let mut reader = Reader {
        source: source.chars().map(normalize).collect(),
        kana: kana.chars().map(normalize).collect(),
        sources,
        ..Reader::default()
    };
    reader.run();
    reader.speech
}

/// 半角カナ（U+FF61〜U+FF9D）と同じ並びの全角。
const KANA: &str = "。「」、・ヲァィゥェォャュョッーアイウエオカキクケコサシスセソタチツテト\
                    ナニヌネノハヒフヘホマミムメモヤユヨラリルレロワン";

/// 英数字は半角に、カナと句読点は全角にそろえる。半角の濁点と半濁点は [`voiced`] で前の字に付ける。
fn normalize(c: char) -> char {
    match c {
        '｡'..='ﾝ' => KANA.chars().nth(c as usize - '｡' as usize).unwrap_or(c),
        '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' => {
            char::from_u32(c as u32 - 0xFEE0).unwrap_or(c)
        }
        _ => c,
    }
}

fn is_kana(c: char) -> bool {
    matches!(c, 'ァ'..='ヶ' | 'ー')
}

/// `c` に半角の濁点か半濁点を付けた字。
fn voiced(c: char, mark: char) -> Option<char> {
    let step = match (c, mark) {
        ('ウ', 'ﾞ') => return Some('ヴ'),
        ('カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'サ' | 'シ' | 'ス' | 'セ' | 'ソ', 'ﾞ')
        | ('タ' | 'チ' | 'ツ' | 'テ' | 'ト' | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ', 'ﾞ') => {
            1
        }
        ('ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ', 'ﾟ') => 2,
        _ => return None,
    };
    char::from_u32(c as u32 + step)
}

fn is_hiragana(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ')
}

fn is_kanji(c: char) -> bool {
    matches!(c, '々' | '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{323AF}')
}

fn symbol(c: char) -> Option<&'static str> {
    Some(match c {
        '%' | '％' => "パーセント",
        '&' | '＆' => "アンド",
        '+' | '＋' => "プラス",
        '=' | '＝' => "イコール",
        '@' | '＠' => "アットマーク",
        '#' | '＃' => "シャープ",
        '×' => "カケル",
        '÷' => "ワル",
        '℃' => "ド",
        _ => return None,
    })
}

#[derive(Default)]
struct Reader<'a> {
    source: Arc<[char]>,
    kana: Vec<char>,
    sources: &'a [usize],
    speech: Speech,
    utterance: Utterance,
    phrase: String,
    phrase_sources: Vec<usize>,
}

impl Reader<'_> {
    fn run(&mut self) {
        let mut i = 0;
        while i < self.kana.len() {
            let c = self.kana[i];
            if c.is_ascii_digit() {
                i = self.number(i);
                continue;
            }
            if c.is_ascii_alphabetic() {
                i = self.latin(i);
                continue;
            }
            match c {
                _ if is_kana(c) => self.say(c.encode_utf8(&mut [0; 4]), i),
                'ﾞ' | 'ﾟ' => {
                    if let Some(v) = self.phrase.chars().last().and_then(|last| voiced(last, c)) {
                        self.phrase.pop();
                        self.phrase.push(v);
                    }
                }
                ' ' | '　' if self.joins_particle(i) => {}
                ' ' | '　' => self.pause(Pause::Word),
                '・' | '/' | '／' => self.pause(Pause::Dot),
                '「' | '『' | '“' | '‘' => self.pause(Pause::Quote),
                '」' | '』' | '”' | '’' | '"' | '\'' => self.end_phrase(Pause::Quote, true),
                '。' | '！' | '!' | '．' | '.' => self.end_utterance(false),
                '？' | '?' => self.end_utterance(true),
                '、' | '，' | ',' => self.pause(Pause::Comma),
                '（' | '(' | '）' | ')' | '【' | '】' | '［' | '］' | '[' | ']' | '〈' | '〉'
                | '《' | '》' | '〔' | '〕' => self.pause(Pause::Bracket),
                '…' | '‥' | '―' | '—' | ':' | '：' | ';' | '；' | '-' | '－' | '~' | '～'
                | '〜' => self.pause(Pause::Symbol),
                _ => match symbol(c) {
                    Some(reading) => self.say(reading, i),
                    None => {
                        if !self.speech.skipped.contains(&c) {
                            self.speech.skipped.push(c);
                        }
                    }
                },
            }
            i += 1;
        }
        self.end_utterance(false);
    }

    /// `kana` の `at` 文字目の読みを、今の句に足す。
    fn say(&mut self, reading: &str, at: usize) {
        let source = self.sources.get(at).copied().unwrap_or_default();
        self.phrase += reading;
        self.phrase_sources.extend(reading.chars().map(|_| source));
    }

    fn source_at(&self, i: usize) -> Option<char> {
        self.sources
            .get(i)
            .and_then(|&s| self.source.get(s))
            .copied()
    }

    /// 英字の後のあけが、点字の規則によるだけのもの（原文では助詞が続いている）か。
    fn joins_particle(&self, i: usize) -> bool {
        let Some(&next) = self.sources.get(i + 1) else {
            return false;
        };
        i.checked_sub(1)
            .is_some_and(|p| self.kana[p].is_ascii_alphabetic())
            && self.source.get(next).copied().is_some_and(is_hiragana)
            && next
                .checked_sub(1)
                .is_some_and(|p| self.source[p].is_ascii_alphabetic())
    }

    /// `i` から始まる英字の語を読み、次に見る位置を返す。`don't` の中の記号も語に含める。
    fn latin(&mut self, i: usize) -> usize {
        let letter = |k: usize| self.kana.get(k).is_some_and(char::is_ascii_alphabetic);
        let mut end = i + 1;
        while letter(end) || (matches!(self.kana.get(end), Some('\'' | '’')) && letter(end + 1)) {
            end += 1;
        }
        let word: String = self.kana[i..end].iter().collect();
        self.say(&latin::spell(&word), end - 1);
        end
    }

    /// `i` から始まる数字を読み、次に見る位置を返す。
    fn number(&mut self, i: usize) -> usize {
        let digit = |k: usize| self.kana.get(k).is_some_and(char::is_ascii_digit);
        let mut text = String::new();
        let mut end = i;
        let mut grouped = false;
        while digit(end) {
            text.push(self.kana[end]);
            end += 1;
            // 3 桁ごとの区切り
            if self.kana.get(end) == Some(&',')
                && (1..=3).all(|k| digit(end + k))
                && !digit(end + 4)
                && (grouped || text.len() <= 3)
            {
                grouped = true;
                end += 1;
            } else if self.kana.get(end) == Some(&'.') && digit(end + 1) && !text.contains('.') {
                text.push('.');
                end += 1;
            }
        }
        let rest: String = self.kana[end..]
            .iter()
            .take_while(|&&c| is_kana(c))
            .collect();
        let source = if rest.is_empty() {
            self.kana.get(end).copied()
        } else {
            self.source_at(end)
        };
        // 4月1日 の 1日 はツイタチ（期間の 1日 はイチニチ）。
        if text == "1" && rest.starts_with("ニチ") && source == Some('日') && self.after_month(i)
        {
            self.say("ツイタチ", i);
            return end + 2;
        }
        let percent = matches!(source, Some('%' | '％'));
        let counter = Counter {
            kana: if percent { "パーセント" } else { &rest },
            source,
            sino: percent
                || source.is_some_and(is_kanji)
                || (matches!(source, Some('か' | 'カ' | 'ヶ' | 'ヵ' | 'ケ'))
                    && self.kanji_after(end))
                || (source.is_some_and(is_kana)
                    && rest.starts_with(['パ', 'ピ', 'プ', 'ペ', 'ポ'])),
        };
        let reading = number::read(&text, counter);
        self.say(&reading, end - 1);
        end
    }

    /// `1か月` のように、`か` の次が漢字か。
    fn kanji_after(&self, i: usize) -> bool {
        self.sources
            .get(i)
            .and_then(|&s| self.source.get(s + 1))
            .copied()
            .is_some_and(is_kanji)
    }

    fn after_month(&self, i: usize) -> bool {
        self.sources
            .get(i)
            .and_then(|&s| s.checked_sub(1))
            .is_some_and(|p| self.source[p] == '月')
    }

    fn pause(&mut self, pause: Pause) {
        self.end_phrase(pause, false);
    }

    fn end_phrase(&mut self, pause: Pause, joined: bool) {
        let kana = std::mem::take(&mut self.phrase);
        let sources = std::mem::take(&mut self.phrase_sources);
        if !kana.is_empty() {
            self.utterance.phrases.push(Phrase {
                kana,
                sources,
                accent: Accent::Auto,
                pause,
                joined,
            });
        } else if let Some(last) = self.utterance.phrases.last_mut() {
            last.pause = last.pause.max(pause);
            last.joined &= joined;
        }
    }

    fn end_utterance(&mut self, question: bool) {
        self.pause(Pause::Sentence);
        if self.utterance.phrases.is_empty() {
            // 「本当！？」のように文末の記号が重なったとき、疑問は前の文に付ける。
            if question && let Some(last) = self.speech.utterances.last_mut() {
                last.question = true;
            }
            return;
        }
        let mut utterance = std::mem::take(&mut self.utterance);
        utterance.question = question;
        utterance.source = self.source.clone();
        self.speech.utterances.push(utterance);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `parts` は (原文の 1 文字, それが生んだ仮名)。句を ` `、休止を `、`、文を `。`／`？` でつなぐ。
    fn read(parts: &[(&str, &str)]) -> String {
        let speech = speech(parts);
        speech.utterances.iter().map(Utterance::to_string).collect()
    }

    fn speech(parts: &[(&str, &str)]) -> Speech {
        let source: String = parts.iter().map(|p| p.0).collect();
        let kana: String = parts.iter().map(|p| p.1).collect();
        let mut sources = Vec::new();
        let mut at = 0;
        for (s, k) in parts {
            sources.extend(std::iter::repeat_n(at, k.chars().count()));
            at += s.chars().count();
        }
        pronounce(&source, &kana, &sources)
    }

    #[test]
    fn kana_is_kept_as_written() {
        assert_eq!(read(&[("先", "セン"), ("生", "セイ")]), "センセイ。");
        assert_eq!(
            read(&[("セ", "セ"), ("ン", "ン"), ("セ", "セ"), ("ー", "ー")]),
            "センセー。"
        );
        assert_eq!(read(&[("ー", "ー"), ("ァ", "ァ")]), "ーァ。");
    }

    #[test]
    fn iu_is_not_yuu() {
        assert_eq!(
            read(&[("と", "ト "), ("い", "イ"), ("う", "ウ")]),
            "ト イウ。"
        );
        assert_eq!(
            read(&[("言", "イ"), ("う", "ウ"), ("と", "ト")]),
            "イウト。"
        );
        assert_eq!(read(&[("言", "イッ"), ("た", "タ")]), "イッタ。");
    }

    #[test]
    fn particle_after_latin_is_joined() {
        assert_eq!(
            read(&[("N", "N"), ("H", "H"), ("K", "K "), ("で", "デ")]),
            "エヌエイチケーデ。"
        );
        // 原文であいているときは、あける。
        assert_eq!(
            read(&[("P", "P"), ("C", "C"), (" ", " "), ("で", "デ")]),
            "ピーシー デ。"
        );
    }

    #[test]
    fn latin_letters_become_kana() {
        assert_eq!(
            read(&[("O", "O"), ("K", "K"), (" ", " "), ("g", "g"), ("o", "o")]),
            "オーケー ジーオー。"
        );
        assert_eq!(
            read(&[("Ａ", "Ａ"), ("ｂ", "ｂ"), ("型", "ガタ")]),
            "エービーガタ。"
        );
        let quoted = [("I", "I"), ("'", "'"), ("m", "m"), ("'", "'")];
        assert_eq!(read(&quoted), "アイエム。");
    }

    #[test]
    fn numbers_with_counters() {
        assert_eq!(
            read(&[
                ("4", "4"),
                ("月", "ガツ "),
                ("1", "1"),
                ("日", "ニチ"),
                ("に", "ニ")
            ]),
            "シガツ ツイタチニ。"
        );
        assert_eq!(
            read(&[("1", "1"), ("日", "ニチ"), ("に", "ニ")]),
            "イチニチニ。"
        );
        assert_eq!(
            read(&[("1", "1"), ("と", "ト "), ("2", "2")]),
            "イチト ニ。"
        );
        assert_eq!(
            read(&[("6", "6"), ("か", "カ"), ("月", "ゲツ")]),
            "ロッカゲツ。"
        );
        assert_eq!(
            read(&[("1", "1"), ("0", "0"), ("%", "%")]),
            "ジュッパーセント。"
        );
        assert_eq!(
            read(&[
                ("1", "1"),
                (",", ","),
                ("2", "2"),
                ("3", "3"),
                ("4", "4"),
                ("円", "エン")
            ]),
            "センニヒャクサンジューヨエン。"
        );
    }

    #[test]
    fn sources_follow_the_kana() {
        let speech = speech(&[
            ("第", "ダイ "),
            ("2", "2"),
            ("1", "1"),
            ("回", "カイ"),
            ("ﾀ", "ﾀ"),
            ("ﾞ", "ﾞ"),
            ("%", "%"),
            ("P", "P"),
            ("C", "C "),
            ("も", "モ"),
        ]);
        let phrases = &speech.utterances[0].phrases;
        assert_eq!(phrases[0].sources, [0, 0]);
        assert_eq!(phrases[1].kana, "ニジューイッカイダパーセントピーシーモ");
        assert_eq!(
            phrases[1].sources,
            [2, 2, 2, 2, 2, 2, 3, 3, 4, 6, 6, 6, 6, 6, 8, 8, 8, 8, 9]
        );
    }

    #[test]
    fn half_width_kana() {
        assert_eq!(
            read(&[("ﾀ", "ﾀ"), ("ﾞ", "ﾞ"), ("ﾒ", "ﾒ"), ("｡", "｡")]),
            "ダメ。"
        );
    }

    #[test]
    fn sentences_pauses_and_brackets() {
        assert_eq!(
            read(&[
                ("「", "「"),
                ("は", "ハ"),
                ("い", "イ"),
                ("」", "」"),
                ("と", "ト"),
                ("、", "、"),
                ("え", "エ"),
                ("？", "？"),
                ("ね", "ネ"),
                ("！", "！"),
                ("？", "？")
            ]),
            "ハイト、エ？ネ？"
        );
    }
}
