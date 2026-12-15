//! 点訳器が書き出す点字の文字列。

use std::ops::Deref;

/// 点訳器が書き出す点字の文字列。追記するたびにセル数（コードポイント数）を数えておく。
///
/// 点訳器は原文の各文字が点字の何セル目から始まるかを記録する。そのたびに
/// `chars().count()` で全体を数え直すと行の長さの 2 乗の時間がかかる（6 万字の行で
/// 1 秒近く）ので、追記したぶんだけを数える。読み出しは [`Deref`] で `&str` として行う。
#[derive(Debug, Default)]
pub(crate) struct BrailleBuf {
    text: String,
    cells: usize,
}

impl BrailleBuf {
    /// 1 文字を足す。
    pub(crate) fn push(&mut self, c: char) {
        self.text.push(c);
        self.cells += 1;
    }

    /// 文字列を足す。
    pub(crate) fn push_str(&mut self, s: &str) {
        self.text.push_str(s);
        self.cells += s.chars().count();
    }

    /// ここまでに書いたセル数（＝次に書く文字の位置）。
    pub(crate) fn cells(&self) -> usize {
        self.cells
    }

    /// 書き終えた点字の文字列。
    pub(crate) fn into_string(self) -> String {
        self.text
    }
}

impl Deref for BrailleBuf {
    type Target = str;

    fn deref(&self) -> &str {
        &self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_code_points_not_bytes() {
        let mut b = BrailleBuf::default();
        assert_eq!(b.cells(), 0);
        b.push_str("⠼⠁");
        b.push('⠀');
        b.push_str("");
        b.push('x');
        assert_eq!(b.cells(), 4);
        assert_eq!(b.cells(), b.chars().count());
        assert!(b.ends_with('x'));
        assert_eq!(b.into_string(), "⠼⠁⠀x");
    }
}
