//! 数字を仮名へ直す。
//!
//! momo は数字を数字のまま残し、助数詞の側だけ発音どおりにする（`8ポン`・`3ガイ`・`14カ`）。
//! ここでは残った数字の側を、後ろの助数詞に合わせて読む（ハッ・サン・ジューヨッ）。

const DIGITS: [&str; 10] = [
    "ゼロ",
    "イチ",
    "ニ",
    "サン",
    "ヨン",
    "ゴ",
    "ロク",
    "ナナ",
    "ハチ",
    "キュー",
];

/// 数字の直後に続くもの。
#[derive(Debug, Clone, Copy, Default)]
pub struct Counter<'a> {
    /// 助数詞の仮名（`ポン` など）。
    pub kana: &'a str,
    /// 助数詞の原文の 1 文字目（`本` など）。
    pub source: Option<char>,
    /// 漢語の助数詞とみなせるか。助詞（`1と2`）やカタカナ語（`1キロ`）では促音にしない。
    pub sino: bool,
}

/// `text`（数字と、あれば小数点）の読み。
pub fn read(text: &str, counter: Counter) -> String {
    if let Some((whole, fraction)) = text.split_once('.') {
        let whole = match whole {
            "0" => "レー".to_string(),
            "2" => "ニー".to_string(),
            "5" => "ゴー".to_string(),
            _ => read(whole, Counter::default()),
        };
        return whole + "テン" + &one_by_one(fraction);
    }
    // 先頭が 0（電話番号など）と、兆より大きい数は 1 字ずつ読む。
    if text.len() > 16 || (text.len() > 1 && text.starts_with('0')) {
        return one_by_one(text);
    }
    let value: u64 = text.parse().unwrap_or(0);
    if value == 0 {
        return DIGITS[0].to_string();
    }
    let mut out = String::new();
    for (power, unit) in [(3, "チョー"), (2, "オク"), (1, "マン"), (0, "")] {
        let group = (value / 10_000u64.pow(power) % 10_000) as usize;
        if group == 0 {
            continue;
        }
        let mut parts = group_parts(group);
        if power > 0 {
            say_thousand(group, &mut parts);
            shorten(&mut parts, unit);
            out += &parts.concat();
            out += unit;
        } else {
            if ["マン", "オク", "チョー"]
                .iter()
                .any(|u| counter.kana.starts_with(u))
            {
                say_thousand(group, &mut parts);
            }
            fit(&mut parts, counter);
            out += &parts.concat();
        }
    }
    out
}

fn one_by_one(digits: &str) -> String {
    digits
        .bytes()
        .filter(u8::is_ascii_digit)
        .map(|d| DIGITS[usize::from(d - b'0')])
        .collect()
}

/// 1〜9999 を位ごとの読みに分ける。
fn group_parts(n: usize) -> Vec<&'static str> {
    let mut parts = Vec::new();
    match n / 1000 {
        0 => {}
        1 => parts.push("セン"),
        3 => parts.push("サンゼン"),
        8 => parts.push("ハッセン"),
        d => parts.extend([DIGITS[d], "セン"]),
    }
    match n / 100 % 10 {
        0 => {}
        1 => parts.push("ヒャク"),
        3 => parts.push("サンビャク"),
        6 => parts.push("ロッピャク"),
        8 => parts.push("ハッピャク"),
        d => parts.extend([DIGITS[d], "ヒャク"]),
    }
    match n / 10 % 10 {
        0 => {}
        1 => parts.push("ジュー"),
        d => parts.extend([DIGITS[d], "ジュー"]),
    }
    match n % 10 {
        0 => {}
        d => parts.push(DIGITS[d]),
    }
    parts
}

/// 位の前の 1000 はイッセン（1000万＝イッセンマン）。
fn say_thousand(group: usize, parts: &mut [&'static str]) {
    if group / 1000 == 1 {
        parts[0] = "イッセン";
    }
}

/// 最後の位の読みを助数詞に合わせる。
fn fit(parts: &mut [&'static str], counter: Counter) {
    let Some(last) = parts.last_mut() else { return };
    let source = counter.source.unwrap_or(' ');
    let special = match (*last, source) {
        ("ヨン", '日') if counter.kana.starts_with('カ') => Some("ヨッ"),
        ("ヨン", '月') if counter.kana.starts_with("ガツ") => Some("シ"),
        ("ヨン", '年' | '円' | '人' | '時') => Some("ヨ"),
        ("ナナ", '月' | '時' | '日') => Some("シチ"),
        ("キュー", '月' | '時' | '日') => Some("ク"),
        _ => None,
    };
    if let Some(reading) = special {
        *last = reading;
    } else if counter.sino {
        shorten(parts, counter.kana);
    }
}

/// 促音にする（イチ＋カイ → イッカイ）。
fn shorten(parts: &mut [&'static str], next: &str) {
    let Some(last) = parts.last_mut() else { return };
    let k = next.starts_with(['カ', 'キ', 'ク', 'ケ', 'コ']);
    let s = next.starts_with(['サ', 'シ', 'ス', 'セ', 'ソ']);
    let t = next.starts_with(['タ', 'チ', 'ツ', 'テ', 'ト']);
    let p = next.starts_with(['パ', 'ピ', 'プ', 'ペ', 'ポ']);
    *last = match *last {
        "イチ" if k || s || t || p => "イッ",
        "ハチ" if k || s || t || p => "ハッ",
        "ジュー" if k || s || t || p => "ジュッ",
        "ロク" if k || p => "ロッ",
        "ヒャク" if k || p => "ヒャッ",
        "サンビャク" if k || p => "サンビャッ",
        "ロッピャク" if k || p => "ロッピャッ",
        "ハッピャク" if k || p => "ハッピャッ",
        other => other,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(text: &str, kana: &str, source: char) -> String {
        read(
            text,
            Counter {
                kana,
                source: Some(source),
                sino: true,
            },
        ) + kana
    }

    #[test]
    fn plain_numbers() {
        let plain = |t| read(t, Counter::default());
        assert_eq!(plain("0"), "ゼロ");
        assert_eq!(plain("10"), "ジュー");
        assert_eq!(plain("365"), "サンビャクロクジューゴ");
        assert_eq!(plain("2026"), "ニセンニジューロク");
        assert_eq!(plain("18000"), "イチマンハッセン");
        assert_eq!(plain("10000000"), "イッセンマン");
        assert_eq!(plain("1000000000000"), "イッチョー");
        assert_eq!(plain("3.14"), "サンテンイチヨン");
        assert_eq!(plain("0.5"), "レーテンゴ");
        assert_eq!(plain("090"), "ゼロキューゼロ");
    }

    #[test]
    fn counters() {
        assert_eq!(with("8", "ポン", '本'), "ハッポン");
        assert_eq!(with("10", "ポン", '本'), "ジュッポン");
        assert_eq!(with("3", "ガイ", '階'), "サンガイ");
        assert_eq!(with("6", "カイ", '回'), "ロッカイ");
        assert_eq!(with("100", "カイ", '回'), "ヒャッカイ");
        assert_eq!(with("21", "サイ", '歳'), "ニジューイッサイ");
        assert_eq!(with("1000", "マンエン", '万'), "イッセンマンエン");
    }

    #[test]
    fn dates_times_and_people() {
        assert_eq!(with("4", "ガツ", '月'), "シガツ");
        assert_eq!(with("9", "ガツ", '月'), "クガツ");
        assert_eq!(with("14", "カ", '日'), "ジューヨッカ");
        assert_eq!(with("19", "ニチ", '日'), "ジュークニチ");
        assert_eq!(with("7", "ジ", '時'), "シチジ");
        assert_eq!(with("4", "ニン", '人'), "ヨニン");
        assert_eq!(with("4", "ネン", '年'), "ヨネン");
    }

    #[test]
    fn particles_do_not_change_the_number() {
        let particle = Counter {
            kana: "ト",
            source: Some('と'),
            sino: false,
        };
        assert_eq!(read("1", particle), "イチ");
    }
}
