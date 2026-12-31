//! 英字の読み。
//!
//! 今は 1 字ずつ読むだけで、単語としての読みは無い。単語の読みを足すときは、
//! [`crate::pronounce()`] がこれを呼ぶところに入れる。後の段階は仮名を書き換えない。

const LETTERS: [&str; 26] = [
    "エー",
    "ビー",
    "シー",
    "ディー",
    "イー",
    "エフ",
    "ジー",
    "エイチ",
    "アイ",
    "ジェー",
    "ケー",
    "エル",
    "エム",
    "エヌ",
    "オー",
    "ピー",
    "キュー",
    "アール",
    "エス",
    "ティー",
    "ユー",
    "ブイ",
    "ダブリュー",
    "エックス",
    "ワイ",
    "ゼット",
];

/// 半角の英字を 1 字ずつ読む。大文字と小文字は区別しない。英字でない字は読まない。
pub fn spell(word: &str) -> String {
    word.bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|b| LETTERS[usize::from(b.to_ascii_lowercase() - b'a')])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_are_read_one_by_one() {
        assert_eq!(spell("NHK"), "エヌエイチケー");
        assert_eq!(spell("nhk"), spell("NHK"));
        assert_eq!(spell("Az"), "エーゼット");
        assert_eq!(spell("I'm"), "アイエム");
        assert_eq!(spell(""), "");
    }
}
