//! 印刷イメージ（ページ × 物理行）。
//!
//! 点字ファイル形式（BES / BET / BASE / BRF）が保持しているのは、折返し・ページ分割を
//! 終えた**印刷イメージ**そのものである。本クレートの読み書きはすべてこの型を経由する。
//! ページヘッダ行も、ファイルに書かれているとおり 1 行の物理行として扱う
//! （ヘッダ行かどうかの判定や段落への組み直しは、利用者側の解釈に委ねる）。

/// 印刷イメージ上の 1 物理行。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Line {
    /// 点字セルの文字列（Unicode 点字 U+2800..）。
    pub content: String,
    /// この行で論理行（段落）が終わるか。`false` は、論理行が次の物理行へ続く
    /// （折返しで分かれた）ことを表す。
    pub logical_end: bool,
}

impl Line {
    /// 指定 `logical_end` の行を作る。
    pub fn new(content: impl Into<String>, logical_end: bool) -> Self {
        Self {
            content: content.into(),
            logical_end,
        }
    }
}

/// 印刷イメージ。ページのリストで、各ページは物理行のリスト。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PrintImage {
    /// 1 行あたりのマス数。
    pub line_width: usize,
    /// 1 ページあたりの行数（ページヘッダ行を含む）。
    pub lines_per_page: usize,
    /// ページのリスト。各要素が 1 ページ（物理行のリスト）。
    pub pages: Vec<Vec<Line>>,
}

impl PrintImage {
    /// ページを持たない印刷イメージを作る。
    pub fn new(line_width: usize, lines_per_page: usize) -> Self {
        Self {
            line_width,
            lines_per_page,
            pages: Vec::new(),
        }
    }
}
