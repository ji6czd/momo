//! 仮名を拍に分け、拍ごとの音素を決める。
//!
//! 仮名の違いは音素に残す（センセイ と センセー は別の音素になる）。変えるのは、そのままでは
//! 読めないものだけ。単独の小書きの仮名は大きい仮名として読み、前に延ばせる音の無い `ー` は省く。
//!
//! 表と分け方は Koyori-TTS Nano（Apache-2.0）から移植し、変更した。詳しくは `NOTICE.md`。

/// 1 拍。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mora {
    /// 仮名の何文字目から始まるか。
    pub start: usize,
    /// [`TABLE`] の行番号。
    pub index: usize,
    /// 子音（無ければ空）。
    pub consonant: &'static str,
    /// 母音。`ン` は `N`、`ッ` は `q`、`ー` は前の拍の母音。
    pub vowel: &'static str,
}

impl Mora {
    pub fn kana(&self) -> &'static str {
        TABLE[self.index].0
    }

    /// 音素（1 つか 2 つ）。
    pub fn phones(&self) -> impl Iterator<Item = &'static str> {
        [self.consonant, self.vowel]
            .into_iter()
            .filter(|p| !p.is_empty())
    }
}

/// 仮名を拍に分ける。仮名でない字は飛ばす。
pub fn split(kana: &str) -> Vec<Mora> {
    let chars: Vec<char> = kana.chars().collect();
    let mut out: Vec<Mora> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let pair = chars
            .get(i + 1)
            .and_then(|&next| find(&[chars[i], next]))
            .map(|index| (index, 2));
        let Some((index, length)) = pair.or_else(|| find(&[large(chars[i])]).map(|x| (x, 1)))
        else {
            i += 1;
            continue;
        };
        let start = i;
        i += length;
        let (_, consonant, vowel) = TABLE[index];
        let vowel = if vowel == LONG {
            match out.last().map(|m| m.vowel) {
                None | Some("q") => continue,
                Some(previous) => previous,
            }
        } else {
            vowel
        };
        out.push(Mora {
            start,
            index,
            consonant,
            vowel,
        });
    }
    out
}

fn find(kana: &[char]) -> Option<usize> {
    TABLE
        .iter()
        .position(|(key, ..)| key.chars().eq(kana.iter().copied()))
}

/// 単独の小書きの仮名を大きくする（`ッ` は別の音なので変えない）。
fn large(c: char) -> char {
    match c {
        'ァ' => 'ア',
        'ィ' => 'イ',
        'ゥ' => 'ウ',
        'ェ' | 'ヱ' => 'エ',
        'ォ' => 'オ',
        'ャ' => 'ヤ',
        'ュ' => 'ユ',
        'ョ' => 'ヨ',
        'ヮ' => 'ワ',
        'ヵ' => 'カ',
        'ヶ' => 'ケ',
        'ヰ' => 'イ',
        _ => c,
    }
}

const LONG: &str = "-";

/// (仮名, 子音, 母音)。並びは Koyori-TTS Nano の拍の番号（3 から始まる）と同じにしてある。
#[rustfmt::skip]
pub const TABLE: [(&str, &str, &str); 140] = [
    ("ア", "", "a"), ("イ", "", "i"), ("ウ", "", "u"), ("エ", "", "e"), ("オ", "", "o"),
    ("カ", "k", "a"), ("キ", "k", "i"), ("ク", "k", "u"), ("ケ", "k", "e"), ("コ", "k", "o"),
    ("ガ", "g", "a"), ("ギ", "g", "i"), ("グ", "g", "u"), ("ゲ", "g", "e"), ("ゴ", "g", "o"),
    ("サ", "s", "a"), ("シ", "sh", "i"), ("ス", "s", "u"), ("セ", "s", "e"), ("ソ", "s", "o"),
    ("ザ", "z", "a"), ("ジ", "j", "i"), ("ズ", "z", "u"), ("ゼ", "z", "e"), ("ゾ", "z", "o"),
    ("タ", "t", "a"), ("チ", "ch", "i"), ("ツ", "ts", "u"), ("テ", "t", "e"), ("ト", "t", "o"),
    ("ダ", "d", "a"), ("ヂ", "j", "i"), ("ヅ", "z", "u"), ("デ", "d", "e"), ("ド", "d", "o"),
    ("ナ", "n", "a"), ("ニ", "n", "i"), ("ヌ", "n", "u"), ("ネ", "n", "e"), ("ノ", "n", "o"),
    ("ハ", "h", "a"), ("ヒ", "h", "i"), ("フ", "f", "u"), ("ヘ", "h", "e"), ("ホ", "h", "o"),
    ("バ", "b", "a"), ("ビ", "b", "i"), ("ブ", "b", "u"), ("ベ", "b", "e"), ("ボ", "b", "o"),
    ("パ", "p", "a"), ("ピ", "p", "i"), ("プ", "p", "u"), ("ペ", "p", "e"), ("ポ", "p", "o"),
    ("マ", "m", "a"), ("ミ", "m", "i"), ("ム", "m", "u"), ("メ", "m", "e"), ("モ", "m", "o"),
    ("ラ", "r", "a"), ("リ", "r", "i"), ("ル", "r", "u"), ("レ", "r", "e"), ("ロ", "r", "o"),
    ("ヤ", "y", "a"), ("ユ", "y", "u"), ("ヨ", "y", "o"), ("ワ", "w", "a"), ("ヲ", "", "o"),
    ("キャ", "ky", "a"), ("キュ", "ky", "u"), ("キョ", "ky", "o"), ("キェ", "ky", "e"), ("ギャ", "gy", "a"),
    ("ギュ", "gy", "u"), ("ギョ", "gy", "o"), ("ギェ", "gy", "e"), ("シャ", "sh", "a"), ("シュ", "sh", "u"),
    ("ショ", "sh", "o"), ("シェ", "sh", "e"), ("ジャ", "j", "a"), ("ジュ", "j", "u"), ("ジョ", "j", "o"),
    ("ジェ", "j", "e"), ("チャ", "ch", "a"), ("チュ", "ch", "u"), ("チョ", "ch", "o"), ("チェ", "ch", "e"),
    ("ニャ", "ny", "a"), ("ニュ", "ny", "u"), ("ニョ", "ny", "o"), ("ニェ", "ny", "e"), ("ヒャ", "hy", "a"),
    ("ヒュ", "hy", "u"), ("ヒョ", "hy", "o"), ("ヒェ", "hy", "e"), ("ビャ", "by", "a"), ("ビュ", "by", "u"),
    ("ビョ", "by", "o"), ("ビェ", "by", "e"), ("ピャ", "py", "a"), ("ピュ", "py", "u"), ("ピョ", "py", "o"),
    ("ピェ", "py", "e"), ("ミャ", "my", "a"), ("ミュ", "my", "u"), ("ミョ", "my", "o"), ("ミェ", "my", "e"),
    ("リャ", "ry", "a"), ("リュ", "ry", "u"), ("リョ", "ry", "o"), ("リェ", "ry", "e"), ("ファ", "f", "a"),
    ("フィ", "f", "i"), ("フェ", "f", "e"), ("フォ", "f", "o"), ("ヴァ", "b", "a"), ("ヴィ", "b", "i"),
    ("ヴェ", "b", "e"), ("ヴォ", "b", "o"), ("ツァ", "ts", "a"), ("ツィ", "ts", "i"), ("ツェ", "ts", "e"),
    ("ツォ", "ts", "o"), ("ウァ", "w", "a"), ("ウィ", "w", "i"), ("ウェ", "w", "e"), ("ウォ", "w", "o"),
    ("ティ", "t", "i"), ("ディ", "d", "i"), ("トゥ", "t", "u"), ("ドゥ", "d", "u"), ("イェ", "y", "e"),
    ("ヴ", "b", "u"), ("デュ", "j", "u"), ("ン", "", "N"), ("ッ", "", "q"), ("ー", "", "-"),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn phones(kana: &str) -> String {
        let morae = split(kana);
        let phones: Vec<&str> = morae.iter().flat_map(Mora::phones).collect();
        phones.join(" ")
    }

    /// 仮名の違いが音素に残ること。
    #[test]
    fn phones_follow_the_kana() {
        for (kana, expected) in [
            ("センセイ", "s e N s e i"),
            ("センセー", "s e N s e e"),
            ("トイウ", "t o i u"),
            ("トユー", "t o y u u"),
            ("オモウ", "o m o u"),
            ("ワタシハ", "w a t a sh i h a"),
            ("コンニチハ", "k o N n i ch i h a"),
            ("ガッコウヘ", "g a q k o u h e"),
            ("キョーワ", "ky o o w a"),
            ("ファイル", "f a i r u"),
        ] {
            assert_eq!(phones(kana), expected, "{kana}");
        }
    }

    /// 飛ばす字があっても、拍の始まりの位置がずれないこと。
    #[test]
    fn starts_point_into_the_kana() {
        let starts = |kana| split(kana).iter().map(|m| m.start).collect::<Vec<_>>();
        assert_eq!(starts("キョーワ"), [0, 2, 3]);
        assert_eq!(starts("NHKデーネ"), [3, 4, 5]);
        assert_eq!(starts("ーネ"), [1]);
    }

    #[test]
    fn unreadable_kana() {
        assert_eq!(phones("ナァ"), "n a a");
        assert_eq!(phones("ンーー"), "N N N");
        assert_eq!(phones("ーーネ"), "n e");
        assert_eq!(phones("アッー"), "a q");
        assert_eq!(phones("ー"), "");
    }
}
