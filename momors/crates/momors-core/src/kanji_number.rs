//! 漢数字ラン（「千八百五十二」「二千」「三十万」…）の読みを規則で決める。
//!
//! ## 役割の分担
//!
//! 漢数字の並びが**数なのか言葉なのか**（八百屋・二十日・二十歳）はモデルが決め、
//! **数として読むときの書き方**はこの規則が決める。書き方は列の形だけで決まるので、
//! 注釈が無い並び（千から始まる長い数など）でも正しく出せる。
//!
//! ## 書き方（万・億・兆で区切った節ごと）
//!
//! - 節が「係数＋位」の**項を2つ以上**持つ（位の後ろに数字が続く）→ 位取りの桁で書く。
//!   千八百五十二 → `1/8/_/5/_/2`、二千三百 → `2/_/3/00`、二千二十四 → `2/0/2/_/4`
//! - 節が**「N千」だけ** → 係数は数字、千は仮名（[`PLACE_KANA`]）。
//!   二千 → `2/セン`、三千 → `3/ゼン`、三千億 → `3/ゼン/オク`
//! - 「N百」「N十」だけの節は桁で書く（九百 → `9/00`、二十 → `2/0`、九百万 → `9/00/マン`）。
//! - 万・億・兆は仮名（三十万 → `3/0/マン`）。後ろに数が続くときはマスをあける
//!   （三万五千 → `3/マン/ /5/セン`、二億四千万 → `2/オク/ /4/セン/マン`）。
//!
//! 仮名で書いた位の後ろはあける、が元の約束。百・十は桁で書くので後ろはあかない。
//! 千が仮名になるのは節の最後（後ろに数字が続かない）ときだけなので、千の後ろに
//! 数が続くのは万・億・兆を挟むとき（二千万 → `2/セン/マン`）で、その間はあけない。
//!
//! 桁の割り当ては dataset_raw_rule.md §5 の注釈と同じ：数字はその数字、位は係数が
//! 無ければ `1`、続けて次の項までに欠けた位の `0`、何も残らなければ `_`。
//!
//! ## 算用数字の直後の万・億・兆
//!
//! 算用数字の直後の万・億・兆も仮名を規則で決める（3万 → `マン`、1兆 → `チョー`、
//! [`big_unit_kana`]）。読みは文字だけで決まるのに、モデルに任せると、データの 兆 が
//! ほとんど「兆し」「兆候」なので 1兆 → `キザ` になる。後ろのマスあけ（3万 5000）は
//! 境界モデルに委ねる。算用数字に付く十・百・千（3百・2千）は対象外。
//!
//! ## 対象外（`None`＝モデルに任せる）
//!
//! - 位（十百千万億兆）を含まない並び（二〇二四・七五三）。
//! - 位取りとして読めない並び（三四十・万一・十万億土・〇を含む並び）。

use crate::char_type::CharType;
use crate::featurize::SourceEntry;
use crate::prediction::LABEL_SKIP;

/// 位（十・百・千）の、節が1項だけのときの仮名。`(係数の数字, 仮名)` の例外と既定。
///
/// 係数の数字が例外に無い・係数が無い（百メートル の 百）ときは既定。
struct PlaceKana {
    place: char,
    exceptions: &'static [(u8, &'static str)],
    default: &'static str,
}

/// 1項だけの節で仮名にする位。百・十は含めない（九百 → 9/00、二十 → 2/0）。
const PLACE_KANA: &[PlaceKana] = &[PlaceKana {
    place: '千',
    exceptions: &[(3, "ゼン")],
    default: "セン",
}];

/// 万・億・兆（節の区切りになる大きな位）とその仮名。後ろに数が続くときはマスをあける。
///
/// 小さい順に並べる。万進なので並び順がそのまま大小で、区切りが降順に並んでいるかは
/// 添字で見る（[`big_unit`]）。
///
/// 京から上は入れない（2026-12-02）。京は 京都・京浜 などの固有名詞の頭の字で、
/// 「第二京都会館」「第一京浜」のように数字の後ろにも来るため、数か言葉かを
/// 規則では決められない。規則で決めた部分はデータで直せなくなるので、モデルに任せる。
const BIG_UNITS: &[(char, &str)] = &[('万', "マン"), ('億', "オク"), ('兆', "チョー")];

/// `_`（読みを割り当てない）と `0` の並び（位に係数があるとき）。添字は 0 の個数。
const ZEROS: [&str; 4] = [LABEL_SKIP, "0", "00", "000"];
/// `1` に続く `0` の並び（位に係数が無いとき）。添字は 0 の個数。
const ONE_ZEROS: [&str; 4] = ["1", "10", "100", "1000"];
/// 数字の文字列。添字はその値。
const DIGITS: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

fn digit_value(c: char) -> Option<u8> {
    Some(match c {
        '〇' => 0,
        '一' => 1,
        '二' => 2,
        '三' => 3,
        '四' => 4,
        '五' => 5,
        '六' => 6,
        '七' => 7,
        '八' => 8,
        '九' => 9,
        _ => return None,
    })
}

/// 十百千の位の指数。
fn place_exp(c: char) -> Option<i32> {
    Some(match c {
        '十' => 1,
        '百' => 2,
        '千' => 3,
        _ => return None,
    })
}

/// 大きな位の順位（万=0、億=1、兆=2）と仮名。大きな位でなければ `None`。
fn big_unit(c: char) -> Option<(usize, &'static str)> {
    BIG_UNITS
        .iter()
        .position(|&(unit, _)| unit == c)
        .map(|rank| (rank, BIG_UNITS[rank].1))
}

/// 万・億・兆の仮名（万 → マン）。ほかの文字は `None`。
///
/// 算用数字の直後の万・億・兆に使う（漢数字ランの中は [`kanji_number_labels`]）。
pub(crate) fn big_unit_kana(cp: u32) -> Option<&'static str> {
    char::from_u32(cp).and_then(big_unit).map(|(_, kana)| kana)
}

/// 1項だけの節の位の仮名。対象外の位（十）は `None`。
fn place_kana(place: char, coef: Option<u8>) -> Option<&'static str> {
    let spec = PLACE_KANA.iter().find(|p| p.place == place)?;
    Some(
        coef.and_then(|d| spec.exceptions.iter().find(|(c, _)| *c == d))
            .map_or(spec.default, |(_, k)| *k),
    )
}

/// 節の中の項：係数の位置・位の位置（どちらか一方は必ずある）と指数。
struct Term {
    coef: Option<usize>,
    place: Option<usize>,
    exp: i32,
}

/// 漢数字ラン1つぶんの書き方。
pub(crate) struct KanjiNumber {
    /// ランの終わり（排他）。
    pub end: usize,
    /// 1文字1ラベル（`_` は読みを割り当てない）。
    pub labels: Vec<&'static str>,
    /// その文字の後ろにマスをあけるか（ランの中の万・億・兆の後ろ）。ランの末尾は
    /// 常に `false`（末尾の切れ目は境界モデルが決める）。
    pub split_after: Vec<bool>,
}

/// 漢数字ラン `seq[start..]` を位取りの数として読み、1文字1ラベルを返す。
///
/// `start` はランの先頭（直前が漢数字でない）であること。読めない・位を含まない
/// ランは `None`。
pub(crate) fn kanji_number_labels(seq: &[SourceEntry], start: usize) -> Option<KanjiNumber> {
    let end = start
        + seq[start..]
            .iter()
            .take_while(|e| e.ctype == CharType::JapaneseNumeric)
            .count();
    let chars: Vec<char> = seq[start..end]
        .iter()
        .map(|e| char::from_u32(e.cp))
        .collect::<Option<_>>()?;
    let (labels, split_after) = label_chars(&chars)?;
    Some(KanjiNumber {
        end,
        labels,
        split_after,
    })
}

/// 文字列としての本体（テスト用に [`SourceEntry`] から切り離す）。
/// 戻り値は `(ラベル列, 後ろにマスをあけるか)`。
fn label_chars(chars: &[char]) -> Option<(Vec<&'static str>, Vec<bool>)> {
    if !chars
        .iter()
        .any(|&c| place_exp(c).is_some() || big_unit(c).is_some())
    {
        return None;
    }
    let mut labels: Vec<&'static str> = vec![""; chars.len()];
    let mut split_after = vec![false; chars.len()];
    let mut section_start = 0;
    let mut last_rank = usize::MAX;
    for i in 0..=chars.len() {
        let big = chars.get(i).and_then(|&c| big_unit(c));
        if i < chars.len() && big.is_none() {
            continue;
        }
        let section = &chars[section_start..i];
        if let Some((rank, kana)) = big {
            // 万億兆は降順で、前に空でない節があること（万一・十万億土を弾く）。
            if section.is_empty() || rank >= last_rank {
                return None;
            }
            last_rank = rank;
            labels[i] = kana;
            split_after[i] = i + 1 < chars.len();
        }
        label_section(section, &mut labels[section_start..i])?;
        section_start = i + 1;
    }
    Some((labels, split_after))
}

/// 万億兆の間の節（十百千と数字だけ）にラベルを付ける。空の節は何もしない。
fn label_section(section: &[char], labels: &mut [&'static str]) -> Option<()> {
    let mut terms: Vec<Term> = Vec::new();
    let mut i = 0;
    while i < section.len() {
        let term = if let Some(exp) = place_exp(section[i]) {
            Term {
                coef: None,
                place: Some(i),
                exp,
            }
        } else {
            // 〇は係数にも端数にもしない（二〇二四 型はそもそも位を含まない）。
            let d = digit_value(section[i])?;
            if d == 0 {
                return None;
            }
            match section.get(i + 1).and_then(|&c| place_exp(c)) {
                Some(exp) => {
                    i += 1;
                    Term {
                        coef: Some(i - 1),
                        place: Some(i),
                        exp,
                    }
                }
                // 位の付かない数字は節の最後（一の位）だけ（三四十 を弾く）。
                None if i + 1 == section.len() => Term {
                    coef: Some(i),
                    place: None,
                    exp: 0,
                },
                None => return None,
            }
        };
        // 位は降順（十百 のような並びを弾く）。
        if terms.last().is_some_and(|t| term.exp >= t.exp) {
            return None;
        }
        terms.push(term);
        i += 1;
    }

    // 「N千」だけの節は千を仮名で書く（PLACE_KANA にある位だけ）。
    if let [
        Term {
            coef,
            place: Some(p),
            ..
        },
    ] = terms.as_slice()
    {
        let coef_digit = coef.and_then(|c| digit_value(section[c]));
        if let Some(kana) = place_kana(section[*p], coef_digit) {
            if let Some(c) = coef {
                labels[*c] = DIGITS[coef_digit? as usize];
            }
            labels[*p] = kana;
            return Some(());
        }
    }

    for (k, term) in terms.iter().enumerate() {
        if let Some(c) = term.coef {
            labels[c] = DIGITS[digit_value(section[c])? as usize];
        }
        if let Some(p) = term.place {
            // 次の項までに欠けた位の数（次が無ければ一の位まで）。
            let next_exp = terms.get(k + 1).map_or(-1, |t| t.exp);
            let zeros = (term.exp - next_exp - 1) as usize;
            labels[p] = if term.coef.is_some() {
                ZEROS[zeros]
            } else {
                ONE_ZEROS[zeros]
            };
        }
    }
    Some(())
}

/// モデルがラン先頭の文字を「数として」読んでいるか（規則を当ててよいか）。
///
/// 数字の文字は数字ラベル、位の文字は数字ラベルか位の読み（セン・ヒャク・ジュー等）。
/// 八百屋 の 八→ヤ、二十日 の 二→ハ のような言葉の読みなら `false`。
pub(crate) fn reads_as_number(cp: u32, label: &str) -> bool {
    if crate::numeric::is_digit_label(label) {
        return true;
    }
    match char::from_u32(cp) {
        Some('千') => matches!(label, "セン" | "ゼン"),
        Some('百') => matches!(label, "ヒャク" | "ビャク" | "ピャク" | "ヒャッ" | "ピャッ"),
        Some('十') => matches!(label, "ジュー" | "ジュッ" | "ジッ"),
        _ => false,
    }
}

// ============================================================
// テスト
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featurize::to_source_seq;

    /// 注釈と同じ記法（`/` 区切り・マスあけは `/ /`）で返す。
    fn labels(text: &str) -> Option<String> {
        let chars: Vec<char> = text.chars().collect();
        let (labels, split_after) = label_chars(&chars)?;
        let mut tokens = Vec::new();
        for (label, split) in labels.into_iter().zip(split_after) {
            tokens.push(label);
            if split {
                tokens.push(" ");
            }
        }
        Some(tokens.join("/"))
    }

    #[test]
    fn positional_digits_when_lower_places_follow() {
        assert_eq!(labels("千八百五十二").as_deref(), Some("1/8/_/5/_/2"));
        assert_eq!(labels("二千三百").as_deref(), Some("2/_/3/00"));
        assert_eq!(labels("二千二十四").as_deref(), Some("2/0/2/_/4"));
        assert_eq!(labels("三千二百十一").as_deref(), Some("3/_/2/_/1/1"));
        assert_eq!(labels("二千六百").as_deref(), Some("2/_/6/00"));
        assert_eq!(labels("千九百").as_deref(), Some("1/9/00"));
        assert_eq!(labels("千百十一").as_deref(), Some("1/1/1/1"));
    }

    #[test]
    fn matches_existing_annotations() {
        // 学習データの注釈と同じ割り当て（dataset_raw_rule.md §5）。
        assert_eq!(labels("二十五").as_deref(), Some("2/_/5"));
        assert_eq!(labels("二十").as_deref(), Some("2/0"));
        assert_eq!(labels("十一").as_deref(), Some("1/1"));
        assert_eq!(labels("百四").as_deref(), Some("10/4"));
        assert_eq!(labels("百二十五").as_deref(), Some("1/2/_/5"));
        assert_eq!(labels("百五十").as_deref(), Some("1/5/0"));
        assert_eq!(labels("三百四十").as_deref(), Some("3/_/4/0"));
        assert_eq!(labels("三十万").as_deref(), Some("3/0/マン"));
    }

    #[test]
    fn single_term_thousands_are_kana() {
        assert_eq!(labels("二千").as_deref(), Some("2/セン"));
        assert_eq!(labels("三千").as_deref(), Some("3/ゼン"));
        assert_eq!(labels("八千").as_deref(), Some("8/セン"));
        assert_eq!(labels("一千").as_deref(), Some("1/セン"));
    }

    #[test]
    fn single_term_hundreds_are_digits() {
        assert_eq!(labels("三百").as_deref(), Some("3/00"));
        assert_eq!(labels("六百").as_deref(), Some("6/00"));
        assert_eq!(labels("九百").as_deref(), Some("9/00"));
    }

    #[test]
    fn sections_split_at_big_units() {
        assert_eq!(labels("九百万").as_deref(), Some("9/00/マン"));
        assert_eq!(labels("三千億").as_deref(), Some("3/ゼン/オク"));
        assert_eq!(labels("一千兆").as_deref(), Some("1/セン/チョー"));
        assert_eq!(labels("二千三百万").as_deref(), Some("2/_/3/00/マン"));
        assert_eq!(labels("三万").as_deref(), Some("3/マン"));
    }

    #[test]
    fn split_after_big_units_when_more_follows() {
        assert_eq!(labels("三万五千").as_deref(), Some("3/マン/ /5/セン"));
        assert_eq!(
            labels("三十万五千二百").as_deref(),
            Some("3/0/マン/ /5/_/2/00")
        );
        assert_eq!(
            labels("二億四千万").as_deref(),
            Some("2/オク/ /4/セン/マン")
        );
        assert_eq!(
            labels("一億二千万").as_deref(),
            Some("1/オク/ /2/セン/マン")
        );
        assert_eq!(labels("一億千万").as_deref(), Some("1/オク/ /セン/マン"));
        assert_eq!(labels("三億百万").as_deref(), Some("3/オク/ /100/マン"));
        assert_eq!(
            labels("一兆二千億五万").as_deref(),
            Some("1/チョー/ /2/セン/オク/ /5/マン")
        );
        // 末尾の万・億・兆の後ろは境界モデルに任せる（ここではあけない）。
        assert_eq!(labels("二億").as_deref(), Some("2/オク"));
        assert_eq!(labels("三千億").as_deref(), Some("3/ゼン/オク"));
        // 仮名の千と、続く万・億・兆の間はあけない。
        assert_eq!(labels("二千万").as_deref(), Some("2/セン/マン"));
    }

    #[test]
    fn non_positional_runs_are_left_to_the_model() {
        assert_eq!(labels("二〇二四"), None); // 位を含まない
        assert_eq!(labels("七五三"), None);
        assert_eq!(labels("三四十"), None); // 位の付かない数字が途中にある
        assert_eq!(labels("万一"), None); // 万の前が空
        assert_eq!(labels("十万億"), None); // 億の前が空
        assert_eq!(labels("二万三億"), None); // 万億兆が昇順
        assert_eq!(labels("十百"), None); // 位が昇順
        assert_eq!(labels("千〇五"), None); // 〇を含む
    }

    #[test]
    fn run_end_stops_at_non_numeric() {
        let seq = to_source_seq("約二千六百本の桜");
        let number = kanji_number_labels(&seq, 1).unwrap();
        assert_eq!(number.end, 5);
        assert_eq!(number.labels.join("/"), "2/_/6/00");
        assert!(number.split_after.iter().all(|&s| !s));
    }

    #[test]
    fn big_unit_kana_after_arabic_digits() {
        assert_eq!(big_unit_kana('万' as u32), Some("マン"));
        assert_eq!(big_unit_kana('億' as u32), Some("オク"));
        assert_eq!(big_unit_kana('兆' as u32), Some("チョー"));
        assert_eq!(big_unit_kana('千' as u32), None); // 3千 はモデルに任せる
        assert_eq!(big_unit_kana('京' as u32), None); // 第2京都会館：数か言葉かはモデル
        assert_eq!(big_unit_kana('円' as u32), None);
    }

    #[test]
    fn gate_accepts_number_readings_only() {
        assert!(reads_as_number('二' as u32, "2"));
        assert!(reads_as_number('千' as u32, "セン"));
        assert!(reads_as_number('百' as u32, "100"));
        assert!(!reads_as_number('八' as u32, "ヤ")); // 八百屋
        assert!(!reads_as_number('二' as u32, "ハ")); // 二十日・二十歳
        assert!(!reads_as_number('千' as u32, "チ"));
    }
}
