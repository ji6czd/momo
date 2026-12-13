//! BES（`%BET4`）とその前身 BET（`%BET2`）の読み書き。
//!
//! どちらも `%BET` マジックを共有し、5 バイト目の版番号で区別する。
//!
//! - BES: 読み込み [`read_bes`]・書き出し [`write_bes`]
//! - BET: 読み込み [`read_bet`]
//!
//! 両形式とも印刷イメージを保持し、ヘッダ行・強制/暗黙の改ページがすべてファイル中に
//! 焼き込まれている。本モジュールはそれをそのまま [`PrintImage`] へ解読する
//! （ヘッダ行を落とす・改ページの強制/暗黙を判定する、といった解釈はしない）。
//!
//! - 行末コード: `0x0D 0xFE` = 論理行終端、`0xFE` 単独 = 物理行のみ終端（論理行継続）、
//!   末尾の `0x0D` 単独 = ドキュメント終端（論理行終端扱い）。
//! - 改ページ `0xFD`: ページの区切り。
//! - 点字セル: `0xA0 + ドットパターン`（6 点のみ。`0xA0..=0xDF`）。
//! - 行末の印（行末コードの前）: `0xF4` = 次の物理行が見出し、`0xF6` ＋ 値 1 バイト =
//!   これより後の折り返した行の字下げ、`0x0C` = 作成者が入れた改ページ。
//!   [`Line`] の `next_is_heading` / `wrap_indent` / `page_break` に読む。
//!   書き出しは `0x0D`・`0xF6` 値・`0xF4`・`0x0C` の順（手元のファイルと同じ）。
//!   `0x0C` は `0x0D` の代わりに論理行の終わりも表すので、`0x0C` の行に `0x0D` は書かない。
//! - 読み飛ばすもの（[`PrintImage`] には持たない・書き出しでは失われる）:
//!   `0xF5` ＋ 値 1 バイト（意味は不明。becnv は `0xF6` と同じ字下げとして扱う）、
//!   `0xFC` ＋ 個数 2 バイト ＋ 個数 × 32 バイト（グラフィック）、
//!   BES のコントロールエリア（拡張ヘッダの後、最初の `0xFF` まで）。
//! - ファイルの終わり: `0xFF`。BET では `0x1A` も（BES ではページのサイズ欄に現れうるので見ない）。
//! - BES のページのサイズ欄が 0 のときは、続く 4 バイトがサイズ（64 KiB を超えるページ）。
//!
//! 読み飛ばす印・構造は、BE の変換プログラム becnv（石田透、1995）の読み方に従う。

use crate::error::{Error, Result};
use crate::image::{Line, PrintImage};

const HEADER_SIZE: usize = 512;
const EXT_HEADER_SIZE: usize = 512;
const PAGE_MARK: u8 = 0xFD;
const LINE_END: u8 = 0xFE;
const CR: u8 = 0x0D;
const EOF_MARK: u8 = 0xFF;
const HEADING_MARK: u8 = 0xF4;
const INDENT_MARK: u8 = 0xF6;
const PAGE_BREAK_MARK: u8 = 0x0C;
const INDENT_F5_MARK: u8 = 0xF5;
const GRAPHIC_MARK: u8 = 0xFC;
const GRAPHIC_UNIT: usize = 32;
const DOS_EOF: u8 = 0x1A;
const CELL_BASE: u8 = 0xA0;
const CELL_MAX: u8 = 0xDF; // 0xA0 + 63
const BRAILLE_BASE: u32 = 0x2800;
const MAGIC: &[u8; 4] = b"%BET";
const BES_VERSION: u8 = b'4';
const BET_VERSION: u8 = b'2';

// ============================================================
// 読み込み
// ============================================================

/// BES バイナリ列（`%BET4`）を印刷イメージへ解読する。
///
/// ページデータの途中で壊れている（チャンクのサイズが合わない等）場合は、
/// そこまでに読めたページを返す。
pub fn read_bes(bytes: &[u8]) -> Result<PrintImage> {
    check_magic(bytes, BES_VERSION)?;
    if bytes.len() < HEADER_SIZE + EXT_HEADER_SIZE + 2 {
        return Err(Error::InvalidHeader("file too short"));
    }
    parse_bes_body(bytes)
}

/// BET バイナリ列（`%BET2`）を印刷イメージへ解読する。
/// BET は BES の前身形式（バージョン 2）。拡張ヘッダを持たない。
pub fn read_bet(bytes: &[u8]) -> Result<PrintImage> {
    check_magic(bytes, BET_VERSION)?;
    if bytes.len() < HEADER_SIZE + 2 {
        return Err(Error::InvalidHeader("file too short"));
    }
    parse_bet_body(bytes)
}

/// `%BET` マジックと版番号を確かめる。
fn check_magic(bytes: &[u8], version: u8) -> Result<()> {
    if bytes.len() < 5 || &bytes[0..4] != MAGIC {
        return Err(Error::NotBetFamily);
    }
    if bytes[4] != version {
        return Err(Error::VersionMismatch {
            expected: version as char,
            found: bytes[4] as char,
        });
    }
    Ok(())
}

/// ヘッダから (行幅, 1 ページの行数) を読む（BES/BET 共通）。
fn parse_dimensions(bytes: &[u8]) -> Result<(usize, usize)> {
    let line_width = parse_2digit(&bytes[0x16..0x18])
        .map(|v| v.saturating_sub(1))
        .ok_or(Error::InvalidHeader("line width"))?;
    let lines_per_page =
        parse_2digit(&bytes[0x18..0x1A]).ok_or(Error::InvalidHeader("lines per page"))?;
    if lines_per_page == 0 {
        return Err(Error::InvalidHeader("lines per page is zero"));
    }
    Ok((line_width, lines_per_page))
}

/// BES バイト列の解析（版番号チェック後に呼ぶ）。
/// ページデータはサイズ前置きチャンク方式。
fn parse_bes_body(bytes: &[u8]) -> Result<PrintImage> {
    let (line_width, lines_per_page) = parse_dimensions(bytes)?;

    // ヘッダ(512) + 拡張ヘッダ(512) の後にコントロールエリア。最初の 0xFF までを読み飛ばす
    // （writer は最小構成として 0xFF 1 バイトを書く）。0xFF がなければ、すぐにページが始まるとみる。
    let start = HEADER_SIZE + EXT_HEADER_SIZE;
    let mut pos = bytes[start..]
        .iter()
        .position(|&b| b == EOF_MARK)
        .map_or(start, |n| start + n + 1);

    // サイズ前置きのページチャンクを順に読む。
    let mut pages: Vec<Vec<Line>> = Vec::new();
    loop {
        if pos >= bytes.len() {
            break;
        }
        // 末尾の EOF マーカ（最終バイトの単独 0xFF）。サイズ欄の下位バイトも 0xFF や 0x1A に
        // なりうるので、最終バイトでなければ終わりとみない。
        if bytes[pos] == EOF_MARK && pos + 1 >= bytes.len() {
            break;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        // サイズはサイズ欄を含むページ全体のバイト数。
        let mut size = bytes[pos] as usize | (bytes[pos + 1] as usize) << 8;
        let mut field = 2;
        if size == 0 {
            // 64 KiB を超えるページ: 続く 4 バイトがサイズ（サイズ欄の 6 バイトを含む）。
            // 下位 16 ビットはリトルエンディアン、上位 16 ビットは上位バイトが先（becnv と同じ）。
            let Some(ext) = bytes.get(pos + 2..pos + 6) else {
                break;
            };
            let low = ext[0] as usize | (ext[1] as usize) << 8;
            let high = (ext[2] as usize) << 8 | ext[3] as usize;
            size = high << 16 | low;
            field = 6;
        }
        if size < field + 1 {
            break;
        }
        let chunk_end = pos + size;
        if chunk_end > bytes.len() {
            break;
        }
        let chunk = &bytes[pos + field..chunk_end];
        if chunk.first() != Some(&PAGE_MARK) {
            break;
        }
        pages.push(parse_page(&chunk[1..]));
        pos = chunk_end;
    }

    Ok(PrintImage {
        line_width,
        lines_per_page,
        pages,
    })
}

/// BET バイト列の解析（版番号チェック後に呼ぶ）。
/// 拡張ヘッダなし。ページデータは FD バイトを区切りとする直接方式。
fn parse_bet_body(bytes: &[u8]) -> Result<PrintImage> {
    let (line_width, lines_per_page) = parse_dimensions(bytes)?;

    // BET: 拡張ヘッダなし。メインヘッダ(512) の直後が最初の FD。
    let mut pos = HEADER_SIZE;
    let mut pages: Vec<Vec<Line>> = Vec::new();
    while pos < bytes.len() {
        match bytes[pos] {
            PAGE_MARK => {
                pos += 1; // FD をスキップ
                let page_start = pos;
                // 次の PAGE_MARK かファイルの終わり（0xFF・0x1A）までがページ内容。
                while pos < bytes.len() && ![PAGE_MARK, EOF_MARK, DOS_EOF].contains(&bytes[pos]) {
                    pos += 1;
                }
                pages.push(parse_page(&bytes[page_start..pos]));
            }
            EOF_MARK | DOS_EOF => break,
            _ => pos += 1,
        }
    }

    Ok(PrintImage {
        line_width,
        lines_per_page,
        pages,
    })
}

/// ページチャンク（先頭 `0xFD` を除いた本体）を物理行に分解する。
fn parse_page(body: &[u8]) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut line = Line::default();

    let mut i = 0;
    while i < body.len() {
        match body[i] {
            b @ CELL_BASE..=CELL_MAX => {
                let cell = char::from_u32(BRAILLE_BASE + (b - CELL_BASE) as u32).unwrap();
                line.content.push(cell);
            }
            CR => line.logical_end = true,
            HEADING_MARK => line.next_is_heading = true,
            // 値の 1 バイトはセルとして読まない
            INDENT_MARK => {
                if let Some(&value) = body.get(i + 1) {
                    line.wrap_indent = Some(value.wrapping_sub(CELL_BASE));
                    i += 1;
                }
            }
            // 意味の分からない 0xF5 は、値の 1 バイトごと読み飛ばす
            INDENT_F5_MARK => i += 1,
            // グラフィック: 個数（リトルエンディアン 2 バイト）× 32 バイトを読み飛ばす
            GRAPHIC_MARK => {
                let count = body
                    .get(i + 1..i + 3)
                    .map_or(0, |c| c[0] as usize | (c[1] as usize) << 8);
                i += 2 + count * GRAPHIC_UNIT;
            }
            // 改ページは 0x0D の代わりに論理行の終わりも表す
            PAGE_BREAK_MARK => {
                line.page_break = true;
                line.logical_end = true;
            }
            LINE_END => lines.push(std::mem::take(&mut line)),
            _ => {} // その他の制御バイトは無視
        }
        i += 1;
    }

    // 末尾の 0x0D 単独（FE 省略）で終わる行を取りこぼさない。
    if line != Line::default() {
        lines.push(line);
    }

    lines
}

/// 2 桁 ASCII 数字を usize に変換する。数字以外は `None`。
fn parse_2digit(b: &[u8]) -> Option<usize> {
    if b.len() != 2 || !b[0].is_ascii_digit() || !b[1].is_ascii_digit() {
        return None;
    }
    Some(((b[0] - b'0') * 10 + (b[1] - b'0')) as usize)
}

// ============================================================
// 書き出し
// ============================================================

/// 印刷イメージを BES 形式（`%BET4`）のバイナリ列へ書き出す。
///
/// 最終ページの最終行は、[`Line::logical_end`] によらず `0x0D` だけで終える
/// （ドキュメント終端）。
pub fn write_bes(image: &PrintImage) -> Vec<u8> {
    let xl = image.line_width;
    let yl = image.lines_per_page;
    let total_pages = image.pages.len();

    let mut out: Vec<u8> = Vec::new();

    // ── メインヘッダ (512 bytes) ──────────────────────────────
    let mut header = vec![b' '; HEADER_SIZE];
    header[0..4].copy_from_slice(MAGIC);
    header[4] = BES_VERSION;
    header[5] = b'0';
    header[6] = b'0';
    header[7] = b'%';

    // 作成日付 YYYY/MM/DD（固定値; 実行時日付は依存なしで省略）
    header[8..18].copy_from_slice(b"2026/01/01");

    // xl エンコード: xl+1 を 2 桁 ASCII
    let xl_enc = xl + 1;
    header[0x16] = b'0' + (xl_enc / 10) as u8;
    header[0x17] = b'0' + (xl_enc % 10) as u8;

    // yl エンコード: そのまま 2 桁 ASCII
    header[0x18] = b'0' + (yl / 10) as u8;
    header[0x19] = b'0' + (yl % 10) as u8;

    // 総ページ数エンコード: (total_pages-1) を右詰め 3 桁 ASCII
    let page_enc = if total_pages > 0 { total_pages - 1 } else { 0 };
    let s = format!("{:3}", page_enc);
    header[0x1E..0x21].copy_from_slice(s.as_bytes());

    out.extend_from_slice(&header);

    // ── 拡張ヘッダ (512 bytes) ───────────────────────────────
    let mut ext = vec![b' '; EXT_HEADER_SIZE];
    ext[0] = 0xFF;
    ext[1] = 0xFF;
    ext[2] = 0xFF;
    ext[3] = 0x54; // 'T'
    out.extend_from_slice(&ext);

    // ── コントロールエリア (最小構成: 0xFF 1 byte) ───────────
    out.push(EOF_MARK);

    // ── ページデータ ──────────────────────────────────────────
    for (page_idx, page) in image.pages.iter().enumerate() {
        let is_last_page = page_idx + 1 == total_pages;
        let last_line_idx = page.len().saturating_sub(1);

        let mut page_buf: Vec<u8> = Vec::new();
        page_buf.push(PAGE_MARK); // ページ開始マーカ

        for (line_idx, line) in page.iter().enumerate() {
            let is_last_line = line_idx == last_line_idx;

            // 点字セルを書き出す（各文字 U+2800+ → 0xA0+pattern）
            for ch in line.content.chars() {
                let pattern = (ch as u32).saturating_sub(BRAILLE_BASE) as u8;
                page_buf.push(CELL_BASE + pattern);
            }

            // 行末コード。論理行終わりは 0x0D + 0xFE、物理行のみ終わり（論理行は
            // 次行へ継続）は 0xFE。ドキュメントの最終行は 0x0D のみ（FE 省略）
            // 改ページの印（0x0C）は 0x0D の代わりに論理行の終わりも表す
            let document_end = is_last_page && is_last_line;
            if (line.logical_end || document_end) && !line.page_break {
                page_buf.push(CR);
            }
            // 行末の印（0x0D の後、0xFE の前）
            if let Some(value) = line.wrap_indent {
                page_buf.push(INDENT_MARK);
                page_buf.push(CELL_BASE.wrapping_add(value));
            }
            if line.next_is_heading {
                page_buf.push(HEADING_MARK);
            }
            if line.page_break {
                page_buf.push(PAGE_BREAK_MARK);
            }
            if !document_end {
                page_buf.push(LINE_END);
            }
        }

        // サイズヘッダ (2 bytes little-endian、自身のサイズを含む)
        let chunk_total = 2 + page_buf.len();
        out.push((chunk_total & 0xFF) as u8);
        out.push(((chunk_total >> 8) & 0xFF) as u8);
        out.extend_from_slice(&page_buf);
    }

    // ── EOF マーカ ───────────────────────────────────────────
    out.push(EOF_MARK);

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// テスト用 BES バイト列を組み立てる（writer を通さず手で組む）。
    /// `pages`: 各ページの (内容, logical_end) のリスト。
    fn make_bes(line_width: usize, lines_per_page: usize, pages: &[Vec<(&str, bool)>]) -> Vec<u8> {
        let mut out = vec![b' '; HEADER_SIZE];
        out[0..4].copy_from_slice(MAGIC);
        out[4] = BES_VERSION;
        let xl_enc = line_width + 1;
        out[0x16] = b'0' + (xl_enc / 10) as u8;
        out[0x17] = b'0' + (xl_enc % 10) as u8;
        out[0x18] = b'0' + (lines_per_page / 10) as u8;
        out[0x19] = b'0' + (lines_per_page % 10) as u8;
        out.extend(std::iter::repeat(b' ').take(EXT_HEADER_SIZE));
        out.push(EOF_MARK); // コントロールエリア

        let last_page = pages.len().saturating_sub(1);
        for (pi, page) in pages.iter().enumerate() {
            let mut buf = vec![PAGE_MARK];
            let last_line = page.len().saturating_sub(1);
            for (li, (text, logical_end)) in page.iter().enumerate() {
                for ch in text.chars() {
                    let pattern = (ch as u32).saturating_sub(BRAILLE_BASE) as u8;
                    buf.push(CELL_BASE + pattern);
                }
                if pi == last_page && li == last_line {
                    buf.push(CR);
                } else if *logical_end {
                    buf.push(CR);
                    buf.push(LINE_END);
                } else {
                    buf.push(LINE_END);
                }
            }
            let size = 2 + buf.len();
            out.push((size & 0xFF) as u8);
            out.push(((size >> 8) & 0xFF) as u8);
            out.extend_from_slice(&buf);
        }
        out.push(EOF_MARK);
        out
    }

    /// テスト用 BET バイト列を組み立てる。
    /// 拡張ヘッダなし・FD 直接区切り・サイズ前置きなし。
    fn make_bet(line_width: usize, lines_per_page: usize, pages: &[Vec<(&str, bool)>]) -> Vec<u8> {
        let mut out = vec![b' '; HEADER_SIZE];
        out[0..4].copy_from_slice(MAGIC);
        out[4] = BET_VERSION;
        let xl_enc = line_width + 1;
        out[0x16] = b'0' + (xl_enc / 10) as u8;
        out[0x17] = b'0' + (xl_enc % 10) as u8;
        out[0x18] = b'0' + (lines_per_page / 10) as u8;
        out[0x19] = b'0' + (lines_per_page % 10) as u8;
        // 拡張ヘッダなし。直後からページデータ。

        let last_page = pages.len().saturating_sub(1);
        for (pi, page) in pages.iter().enumerate() {
            out.push(PAGE_MARK); // FD
            let last_line = page.len().saturating_sub(1);
            for (li, (text, logical_end)) in page.iter().enumerate() {
                for ch in text.chars() {
                    let pattern = (ch as u32).saturating_sub(BRAILLE_BASE) as u8;
                    out.push(CELL_BASE + pattern);
                }
                if pi == last_page && li == last_line {
                    // 最終ページ最終行は FE のみ（0xFF で EOF を示す）
                    out.push(LINE_END);
                } else if *logical_end {
                    out.push(CR);
                    out.push(LINE_END);
                } else {
                    out.push(LINE_END);
                }
            }
        }
        out.push(EOF_MARK);
        out
    }

    fn lines(spec: &[(&str, bool)]) -> Vec<Line> {
        spec.iter().map(|&(c, end)| Line::new(c, end)).collect()
    }

    // ---- 読み込み ----

    #[test]
    fn rejects_non_bes() {
        assert_eq!(
            read_bes(b"not a bes file at all............"),
            Err(Error::NotBetFamily)
        );
        assert_eq!(read_bes(b""), Err(Error::NotBetFamily));
    }

    #[test]
    fn bes_rejects_bet_version() {
        let bytes = make_bet(32, 22, &[vec![("⠁", true)]]);
        assert_eq!(
            read_bes(&bytes),
            Err(Error::VersionMismatch {
                expected: '4',
                found: '2'
            })
        );
    }

    #[test]
    fn bet_rejects_bes_version() {
        let bytes = make_bes(32, 22, &[vec![("⠁", true)]]);
        assert_eq!(
            read_bet(&bytes),
            Err(Error::VersionMismatch {
                expected: '2',
                found: '4'
            })
        );
    }

    #[test]
    fn rejects_truncated_header() {
        let mut bytes = make_bes(32, 22, &[vec![("⠁", true)]]);
        bytes.truncate(HEADER_SIZE);
        assert_eq!(
            read_bes(&bytes),
            Err(Error::InvalidHeader("file too short"))
        );
    }

    #[test]
    fn rejects_zero_lines_per_page() {
        let bytes = make_bes(32, 0, &[vec![("⠁", true)]]);
        assert!(matches!(read_bes(&bytes), Err(Error::InvalidHeader(_))));
    }

    #[test]
    fn reads_xl_yl_from_header() {
        let bytes = make_bes(32, 22, &[vec![("⠁⠃⠉", true)]]);
        let img = read_bes(&bytes).unwrap();
        assert_eq!(img.line_width, 32);
        assert_eq!(img.lines_per_page, 22);
    }

    #[test]
    fn decodes_line_end_codes() {
        // 物理行継続(FE) → logical_end=false、論理行終端(0D FE) → true、末尾 0D 単独 → true。
        let bytes = make_bes(32, 22, &[vec![("⠁⠃", false), ("⠉⠙", true), ("⠑⠋", true)]]);
        let img = read_bes(&bytes).unwrap();
        assert_eq!(
            img.pages,
            vec![lines(&[("⠁⠃", false), ("⠉⠙", true), ("⠑⠋", true)])]
        );
    }

    #[test]
    fn keeps_header_lines_and_short_pages_as_written() {
        // ヘッダ行の除去や改ページの判定はしない。ファイルどおりのページ・行を返す。
        let header = format!("⠞⠊{}⠼⠁", "⠀".repeat(3));
        let bytes = make_bes(
            32,
            5,
            &[
                vec![(header.as_str(), true), ("⠁", false)],
                vec![("⠃", true)],
            ],
        );
        let img = read_bes(&bytes).unwrap();
        assert_eq!(img.pages.len(), 2);
        assert_eq!(
            img.pages[0],
            lines(&[(header.as_str(), true), ("⠁", false)])
        );
        assert_eq!(img.pages[1], lines(&[("⠃", true)]));
    }

    #[test]
    fn bet_reads_xl_yl_from_header() {
        let bytes = make_bet(32, 22, &[vec![("⠁⠃⠉", true)]]);
        let img = read_bet(&bytes).unwrap();
        assert_eq!(img.line_width, 32);
        assert_eq!(img.lines_per_page, 22);
    }

    #[test]
    fn bet_decodes_line_end_codes() {
        // BET の最終行は FE だけで終わる（CR を伴わない）ので logical_end=false のまま返す。
        let bytes = make_bet(32, 22, &[vec![("⠁⠃", false), ("⠉⠙", true), ("⠑⠋", true)]]);
        let img = read_bet(&bytes).unwrap();
        assert_eq!(
            img.pages,
            vec![lines(&[("⠁⠃", false), ("⠉⠙", true), ("⠑⠋", false)])]
        );
    }

    // ---- 書き出し ----

    fn image(pages: Vec<Vec<Line>>) -> PrintImage {
        PrintImage {
            line_width: 32,
            lines_per_page: 22,
            pages,
        }
    }

    #[test]
    fn bes_has_correct_magic() {
        let bytes = write_bes(&image(vec![lines(&[("⠁⠃", true)])]));
        assert_eq!(&bytes[0..4], b"%BET");
        assert_eq!(bytes[4], b'4');
    }

    #[test]
    fn bes_xl_yl_encoding() {
        let bytes = write_bes(&image(vec![lines(&[("⠁", true)])]));
        assert_eq!(bytes[0x16], b'3'); // xl=32 → 33
        assert_eq!(bytes[0x17], b'3');
        assert_eq!(bytes[0x18], b'2'); // yl=22
        assert_eq!(bytes[0x19], b'2');
    }

    #[test]
    fn bes_logical_line_end_codes() {
        let bytes = write_bes(&image(vec![lines(&[
            ("⠁", false),
            ("⠃", true),
            ("⠉", true),
        ])]));
        let page_start = HEADER_SIZE + EXT_HEADER_SIZE + 1;
        // page_buf: FD A1 FE A3 0D FE A9 0D
        assert_eq!(
            &bytes[page_start + 2..page_start + 10],
            &[0xFD, 0xA1, 0xFE, 0xA3, 0x0D, 0xFE, 0xA9, 0x0D]
        );
        assert_eq!(*bytes.last().unwrap(), 0xFF);
    }

    #[test]
    fn bes_round_trip_is_exact() {
        // 最終行が論理行終端であれば、書いて読み戻すと元の印刷イメージに完全に一致する。
        let header = format!("⠞⠊{}⠼⠁", "⠀".repeat(3));
        let img = PrintImage {
            line_width: 28,
            lines_per_page: 4,
            pages: vec![
                lines(&[(header.as_str(), true), ("⠁⠃⠀", false), ("⠉", true)]),
                lines(&[("", true), ("⠙⠑", true)]),
            ],
        };
        assert_eq!(read_bes(&write_bes(&img)).unwrap(), img);
    }

    #[test]
    fn bes_round_trip_empty() {
        let img = PrintImage::new(32, 22);
        assert_eq!(read_bes(&write_bes(&img)).unwrap(), img);
    }

    /// ページ本文のバイト列（先頭の 0xFD を除く）を 1 ページだけ持つ BES を組む。
    fn bes_with_page_body(body: &[u8]) -> Vec<u8> {
        let mut out = make_bes(32, 22, &[]);
        out.pop(); // EOF マーカの前にページを挟む
        let size = 2 + 1 + body.len();
        out.push((size & 0xFF) as u8);
        out.push(((size >> 8) & 0xFF) as u8);
        out.push(PAGE_MARK);
        out.extend_from_slice(body);
        out.push(EOF_MARK);
        out
    }

    #[test]
    fn reads_line_end_marks() {
        // 実ファイル（日本点字委員会の BES）に現れる並び:
        //   見出しの前の行: …F4 FE、字下げの指定: F6 値 F4 FE ／ 0D F6 A0 FE、
        //   作成者の改ページ: …0C FE
        let body = [
            0xA1,
            HEADING_MARK,
            LINE_END, // ⠁ ＋ 次は見出し
            0xA3,
            INDENT_MARK,
            0xAA,
            HEADING_MARK,
            LINE_END, // ⠃ ＋ 字下げ 10 ＋ 次も見出し
            0xA9,
            CR,
            INDENT_MARK,
            0xA0,
            LINE_END, // ⠉ で論理行終わり ＋ 字下げ 0
            0xB9,
            PAGE_BREAK_MARK,
            LINE_END, // ⠙ ＋ 改ページ
        ];
        let page = &read_bes(&bes_with_page_body(&body)).unwrap().pages[0];
        let heading = Line {
            next_is_heading: true,
            ..Line::new("⠁", false)
        };
        let indent = Line {
            wrap_indent: Some(10),
            next_is_heading: true,
            ..Line::new("⠃", false)
        };
        let reset = Line {
            wrap_indent: Some(0),
            ..Line::new("⠉", true)
        };
        // 改ページの印は論理行の終わりも表す
        let page_break = Line {
            page_break: true,
            ..Line::new("⠙", true)
        };
        assert_eq!(page, &vec![heading, indent, reset, page_break]);
    }

    #[test]
    fn indent_value_is_not_read_as_a_cell() {
        // F6 の値（0xA0..=0xDF）はセルの範囲だが、セルとしては読まない
        let body = [0xA1, INDENT_MARK, 0xAE, LINE_END];
        let page = &read_bes(&bes_with_page_body(&body)).unwrap().pages[0];
        assert_eq!(page[0].content, "⠁");
        assert_eq!(page[0].wrap_indent, Some(14));
    }

    #[test]
    fn f5_and_its_value_are_skipped() {
        let body = [0xA1, INDENT_F5_MARK, 0xAE, LINE_END, 0xA3, CR];
        let page = &read_bes(&bes_with_page_body(&body)).unwrap().pages[0];
        assert_eq!(page, &lines(&[("⠁", false), ("⠃", true)]));
    }

    #[test]
    fn graphic_data_is_skipped() {
        // 中身にセルや行末と同じ値があっても読まない
        let mut body = vec![0xA1, GRAPHIC_MARK, 2, 0];
        body.extend((0..2 * GRAPHIC_UNIT).map(|n| [0xA9, LINE_END, CR, PAGE_MARK][n % 4]));
        body.extend([0xA3, CR]);
        let page = &read_bes(&bes_with_page_body(&body)).unwrap().pages[0];
        assert_eq!(page, &lines(&[("⠁⠃", true)]));
    }

    #[test]
    fn control_area_is_skipped_up_to_ff() {
        let plain = make_bes(32, 22, &[vec![("⠁", false), ("⠃", true)]]);
        let mut bytes = plain[..HEADER_SIZE + EXT_HEADER_SIZE].to_vec();
        bytes.extend([0x01, 0xA1, LINE_END, PAGE_MARK]); // コントロールエリアの中身
        bytes.extend_from_slice(&plain[HEADER_SIZE + EXT_HEADER_SIZE..]);
        assert_eq!(
            read_bes(&bytes).unwrap().pages,
            read_bes(&plain).unwrap().pages
        );
    }

    #[test]
    fn page_size_zero_reads_32bit_size() {
        let body = [PAGE_MARK, 0xA1, LINE_END, 0xA3, CR];
        let mut bytes = make_bes(32, 22, &[]);
        bytes.pop();
        let size = 6 + body.len();
        bytes.extend([0, 0, size as u8, 0, 0, 0]);
        bytes.extend(body);
        bytes.extend_from_slice(
            &bes_with_page_body(&[0xA9, CR])[HEADER_SIZE + EXT_HEADER_SIZE + 1..],
        );
        let pages = read_bes(&bytes).unwrap().pages;
        assert_eq!(
            pages,
            vec![lines(&[("⠁", false), ("⠃", true)]), lines(&[("⠉", true)])]
        );
    }

    #[test]
    fn page_size_low_byte_may_look_like_an_end_mark() {
        // サイズの下位バイトが 0x1A（26）や 0xFF（255）になるページも読む
        for size in [0x1A, 0xFF] {
            let content = "⠁".repeat(size - 7); // 2 ページ目のサイズがちょうど size
            let bytes = make_bes(
                32,
                22,
                &[
                    vec![("⠃", true)],
                    vec![(content.as_str(), true), ("⠉", true)],
                ],
            );
            let pages = read_bes(&bytes).unwrap().pages;
            assert_eq!(bytes[HEADER_SIZE + EXT_HEADER_SIZE + 1 + 6] as usize, size);
            assert_eq!(pages.len(), 2, "size {size:#x}");
        }
    }

    #[test]
    fn dos_eof_ends_a_bet_file() {
        let mut bet = make_bet(32, 22, &[vec![("⠁", true)]]);
        bet.pop();
        bet.extend([DOS_EOF, PAGE_MARK, 0xA3, LINE_END]);
        assert_eq!(read_bet(&bet).unwrap().pages, vec![lines(&[("⠁", false)])]);
    }

    #[test]
    fn bes_round_trip_keeps_line_end_marks() {
        let mark = |content: &str, logical_end: bool, f: fn(&mut Line)| {
            let mut line = Line::new(content, logical_end);
            f(&mut line);
            line
        };
        let img = PrintImage {
            line_width: 32,
            lines_per_page: 4,
            pages: vec![
                vec![
                    mark("⠼⠁", false, |l| l.next_is_heading = true),
                    mark("⠁⠃", false, |l| {
                        l.wrap_indent = Some(10);
                        l.next_is_heading = true;
                    }),
                    mark("⠉", true, |l| l.wrap_indent = Some(0)),
                    mark("⠙", true, |l| l.page_break = true),
                ],
                vec![mark("⠑", true, |l| l.next_is_heading = true)],
            ],
        };
        let bytes = write_bes(&img);
        assert_eq!(read_bes(&bytes).unwrap(), img);
        // 印は 0x0D の後、0xFE の前（実ファイルと同じ順）。改ページの行は 0x0D を書かない
        let page_start = HEADER_SIZE + EXT_HEADER_SIZE + 1 + 2;
        assert_eq!(
            &bytes[page_start..page_start + 19],
            &[
                PAGE_MARK,
                0xDC,
                0xA1,
                HEADING_MARK,
                LINE_END, // ⠼⠁ F4 FE
                0xA1,
                0xA3,
                INDENT_MARK,
                0xAA,
                HEADING_MARK,
                LINE_END, // ⠁⠃ F6 値 F4 FE
                0xA9,
                CR,
                INDENT_MARK,
                0xA0,
                LINE_END, // ⠉ 0D F6 A0 FE
                0xB9,
                PAGE_BREAK_MARK,
                LINE_END, // ⠙ 0C FE（0D は書かない）
            ]
        );
    }
}
