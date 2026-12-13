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
    /// 行末の見出しの印（BES の `0xF4`）。次の物理行が見出しであることを表す。
    /// 折り返した見出しでは、見出しの物理行ごとに、その前の行に付く。
    pub next_is_heading: bool,
    /// 行末の字下げの指定（BES の `0xF6` と、それに続く 1 バイトの値）。この行の次の行から、
    /// 同じページの中で次の指定までの各行の字下げを決める（論理行の終わりで `Some(0)` に
    /// 戻すことが多い）。折り返した行だけでなく、論理行の最初の行にも効く。ページの最初の行
    /// （ページヘッダ）は字下げなしで、字下げがページをまたいで続くときは、その行に改めて付く。
    /// 字下げのマスは `content` には含まれない。
    ///
    /// 値はファイルのまま（セルと同じく `0xA0` を足して書かれたものから `0xA0` を引いたもの）で、
    /// 字下げのマス数そのもの（手元のファイルでは 0・2・6・10・14。行末の空白を除けば、
    /// 字下げのマスと `content` を合わせて行幅に収まる）。BRF と BASE の書き出しでは、このマスを補う。
    pub wrap_indent: Option<u8>,
    /// 行末の改ページの印（BES の `0x0C`）。作成者が入れた改ページ（強制改ページ）で、
    /// この行でページが終わる。行数が満ちる前に終わるページには、この印が付いている。
    ///
    /// BES では、この印が `0x0D` の代わりに論理行の終わりも表す（手元のファイルでは `0x0D` と
    /// 並ばず、印の行で段落が終わっている）。そのため読むと `logical_end` も `true` になり、
    /// 書き出しでは `logical_end` によらず `0x0D` を書かずに `0x0C` だけを書く。
    pub page_break: bool,
}

impl Line {
    /// 指定 `logical_end` の行を作る。行末の印（見出し・字下げ・改ページ）はなし。
    pub fn new(content: impl Into<String>, logical_end: bool) -> Self {
        Self {
            content: content.into(),
            logical_end,
            ..Self::default()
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
