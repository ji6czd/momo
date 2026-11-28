//! 正本 [`BrailleDocument`] をファイル形式のバイト列へ直列化する。
//!
//! - `Mbr`: 論理ドキュメントをそのまま MBR テキストへ（[`BrailleDocument::to_mbr`]）。
//! - `UnformattedText`: 論理ドキュメントの段落を 1 行ずつ書く（ページ書式なし）。
//! - `Bes` / `Base` / `BrailleText`: [`render`] で印刷イメージへ導出してから、
//!   [`momors_braille_format`] で符号化する。

use crate::document::{BrailleDocument, ParagraphEntry};
use crate::formatter::render;
use momors_braille_format::{CellEncoding, PageSeparation};

/// 点字のスペース（U+2800）。
const BLANK: char = '⠀';

/// ドキュメントの出力形式。
pub enum OutputFormat {
    /// ページごとに区切った点字テキスト。拡張子: `.brf`
    ///
    /// 各セルの符号化は [`CellEncoding`] で、ページの区切り方は [`PageSeparation`] で選ぶ。
    /// 各行の末尾点字スペース (`⠀` U+2800) は落とす（[`momors_braille_format::write_brf`]）。
    /// 印刷専用の非可逆形式であり読み戻しもしない。
    BrailleText {
        encoding: CellEncoding,
        separation: PageSeparation,
    },
    /// ページ書式を持たない点字テキスト。拡張子: `.brl`
    ///
    /// 1 段落を 1 行にし、段落の間を LF で区切る（空の段落は空行）。折返しも段落内の
    /// 強制改行も持たず、強制改行は点字スペース（U+2800）1 マスに置き換える（つなぎ目の
    /// どちらかが既にスペースなら足さない＝BES の折返しで行末に残ったスペースを二重にしない）。
    /// ページヘッダ・改ページ・フォームフィードは書かない。行末の点字スペースは落とす。
    /// セルの符号化は [`CellEncoding`] で選ぶ（[`BrailleText`](Self::BrailleText) と同じ）。
    UnformattedText { encoding: CellEncoding },
    /// PC-9801 用の点字ファイル形式。ヘッダとページデータを含む。拡張子: `.bse`
    Base,
    /// IBM 点字編集システム形式。独自バイナリ。拡張子: `.bes`
    Bes,
    /// Momo Braille Document。フロントマター + 段落本文の UTF-8 テキスト。拡張子: `.mbr`
    Mbr,
}

impl OutputFormat {
    /// 正本ドキュメントをこの形式のバイト列へ変換する。
    pub fn write(&self, doc: &BrailleDocument) -> Vec<u8> {
        match self {
            OutputFormat::Mbr => doc.to_mbr().into_bytes(),
            OutputFormat::BrailleText {
                encoding,
                separation,
            } => momors_braille_format::write_brf(
                &render(doc).to_print_image(),
                *encoding,
                *separation,
            ),
            OutputFormat::UnformattedText { encoding } => write_unformatted_text(doc, *encoding),
            OutputFormat::Base => momors_braille_format::write_base(&render(doc).to_print_image()),
            OutputFormat::Bes => momors_braille_format::write_bes(&render(doc).to_print_image()),
        }
    }
}

/// 段落を 1 行ずつにつなぎ、[`momors_braille_format::encode_lines`] で符号化する。
fn write_unformatted_text(doc: &BrailleDocument, encoding: CellEncoding) -> Vec<u8> {
    let mut lines: Vec<String> = Vec::new();
    // 段落は logical_end のセグメントで終わる。BES の読み込みでは段落の途中に改ページが
    // 入ることがある（Break の前後に段落が分かれる）ので、エントリをまたいでつなぐ。
    let mut line = String::new();
    let mut pending = false;
    for entry in &doc.paragraphs {
        let ParagraphEntry::Text(segments) = entry else {
            continue; // 改ページは書かない
        };
        for seg in segments {
            let joins_with_blank = !line.is_empty()
                && !seg.content.is_empty()
                && !line.ends_with(BLANK)
                && !seg.content.starts_with(BLANK);
            if joins_with_blank {
                line.push(BLANK);
            }
            line.push_str(&seg.content);
            pending = true;
            if seg.logical_end {
                lines.push(std::mem::take(&mut line));
                pending = false;
            }
        }
    }
    if pending {
        lines.push(line);
    }
    momors_braille_format::encode_lines(lines.iter().map(String::as_str), encoding)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{DocumentConfig, PageBreak, PageNumberStyle, Segment};
    use momors_braille_format::NabccCase;

    fn config(page_header: bool) -> DocumentConfig {
        DocumentConfig {
            line_width: 32,
            lines_per_page: 22,
            page_header,
            title: None,
            number_start: 1,
            number_style: PageNumberStyle::Standard,
        }
    }

    fn doc(paragraphs: &[&str], page_header: bool) -> BrailleDocument {
        let paras: Vec<String> = paragraphs.iter().map(|s| s.to_string()).collect();
        BrailleDocument::from_paragraphs(&paras, config(page_header))
    }

    fn brf(d: &BrailleDocument, case: NabccCase) -> Vec<u8> {
        OutputFormat::BrailleText {
            encoding: CellEncoding::Nabcc(case),
            separation: PageSeparation::FormFeed,
        }
        .write(d)
    }

    fn brf_unicode(d: &BrailleDocument) -> String {
        let bytes = OutputFormat::BrailleText {
            encoding: CellEncoding::Unicode,
            separation: PageSeparation::FormFeed,
        }
        .write(d);
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn mbr_uses_document_to_mbr() {
        let d = doc(&["⠁⠃⠉", "⠙⠑⠋"], true);
        let out = String::from_utf8(OutputFormat::Mbr.write(&d)).unwrap();
        assert_eq!(out, d.to_mbr());
        let body = out.split("---\n").nth(1).unwrap();
        assert_eq!(body, "⠁⠃⠉\n\n⠙⠑⠋\n");
    }

    #[test]
    fn bes_has_correct_magic() {
        let d = doc(&["⠁⠃"], false);
        let bytes = OutputFormat::Bes.write(&d);
        assert_eq!(&bytes[0..4], b"%BET");
        assert_eq!(bytes[4], b'4');
    }

    #[test]
    fn bes_xl_yl_encoding() {
        let d = doc(&["⠁"], false);
        let bytes = OutputFormat::Bes.write(&d);
        assert_eq!(bytes[0x16], b'3'); // xl=32 → 33
        assert_eq!(bytes[0x17], b'3');
        assert_eq!(bytes[0x18], b'2'); // yl=22
        assert_eq!(bytes[0x19], b'2');
    }

    #[test]
    fn bes_braille_cell_encoding() {
        let d = doc(&["⠁"], false);
        let bytes = OutputFormat::Bes.write(&d);
        let page_start = 0x401;
        assert_eq!(bytes[page_start + 2], 0xFD); // ページ開始マーカ
        assert_eq!(bytes[page_start + 3], 0xA1); // ⠁ = 0xA0 + 1
    }

    #[test]
    fn bes_logical_line_end_codes() {
        let d = doc(&["⠁", "⠃"], false);
        let bytes = OutputFormat::Bes.write(&d);
        let page_start = 0x401;
        // page_buf: FD A1 0D FE A3 0D
        assert_eq!(bytes[page_start + 2], 0xFD);
        assert_eq!(bytes[page_start + 3], 0xA1);
        assert_eq!(bytes[page_start + 4], 0x0D);
        assert_eq!(bytes[page_start + 5], 0xFE);
        assert_eq!(bytes[page_start + 6], 0xA3);
        assert_eq!(bytes[page_start + 7], 0x0D);
    }

    #[test]
    fn bes_eof_marker() {
        let d = doc(&["⠁"], false);
        let bytes = OutputFormat::Bes.write(&d);
        assert_eq!(*bytes.last().unwrap(), 0xFF);
    }

    #[test]
    fn braille_text_trims_trailing_space_within_line_width() {
        // line_width=5、ヘッダなし。"⠁⠁⠁⠁⠀⠃⠃" は 4 セル + スペース + 2 セル。
        // render は 1 行目を 5 セル埋め後の行末スペースを含めて折返す（"⠁⠁⠁⠁⠀"=5+1?）。
        // .brf 出力では行末スペースが落ちて各行が line_width 以内になる。
        let cfg = DocumentConfig {
            line_width: 5,
            lines_per_page: 25,
            page_header: false,
            title: None,
            number_start: 1,
            number_style: PageNumberStyle::Standard,
        };
        let d = BrailleDocument::from_paragraphs(&["⠁⠁⠁⠁⠀⠃⠃".to_string()], cfg);
        let out = String::from_utf8(brf(&d, NabccCase::Upper)).unwrap();
        for line in out.split('\n') {
            assert!(!line.ends_with(' '), "行末スペースが残っている: {:?}", line);
            assert!(
                line.len() <= 5,
                "line_width を超過: {:?} ({} セル)",
                line,
                line.len()
            );
        }
    }

    #[test]
    fn braille_text_encodes_cells_as_nabcc() {
        // ⠁=a/A, ⠃=b/B, ⠉=c/C
        let d = doc(&["⠁⠃⠉"], false);
        let upper = String::from_utf8(brf(&d, NabccCase::Upper)).unwrap();
        assert_eq!(upper.lines().next().unwrap(), "ABC");
        let lower = String::from_utf8(brf(&d, NabccCase::Lower)).unwrap();
        assert_eq!(lower.lines().next().unwrap(), "abc");
    }

    #[test]
    fn braille_text_padding_fills_pages_without_form_feed() {
        // lines_per_page=3、ヘッダなし、4段落 → 1ページ目 3行・2ページ目 1行。
        // FF は出さず、2ページ目（最後のページ）も空行で 3行に埋める。
        let cfg = DocumentConfig {
            lines_per_page: 3,
            page_header: false,
            ..config(false)
        };
        let paras: Vec<String> = ["⠁", "⠃", "⠉", "⠙"].iter().map(|s| s.to_string()).collect();
        let d = BrailleDocument::from_paragraphs(&paras, cfg);
        let out = OutputFormat::BrailleText {
            encoding: CellEncoding::Nabcc(NabccCase::Upper),
            separation: PageSeparation::Padding,
        }
        .write(&d);
        assert_eq!(out, b"A\nB\nC\nD\n\n\n");
    }

    fn brl(d: &BrailleDocument, encoding: CellEncoding) -> Vec<u8> {
        OutputFormat::UnformattedText { encoding }.write(d)
    }

    fn text(segments: &[(&str, bool)]) -> ParagraphEntry {
        ParagraphEntry::Text(
            segments
                .iter()
                .map(|&(c, end)| Segment::new(c, end))
                .collect(),
        )
    }

    #[test]
    fn unformatted_text_one_paragraph_per_line() {
        // ページヘッダあり・行幅 3 でも、.brl は折返しもヘッダも書かない。
        let cfg = DocumentConfig {
            line_width: 3,
            ..config(true)
        };
        let paras: Vec<String> = ["⠁⠃⠀⠉⠙⠀⠑⠋", "", "⠛"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let d = BrailleDocument::from_paragraphs(&paras, cfg);
        assert_eq!(
            String::from_utf8(brl(&d, CellEncoding::Unicode)).unwrap(),
            "⠁⠃⠀⠉⠙⠀⠑⠋\n\n⠛\n"
        );
        assert_eq!(
            brl(&d, CellEncoding::Nabcc(NabccCase::Lower)),
            b"ab cd ef\n\ng\n"
        );
    }

    #[test]
    fn unformatted_text_joins_line_breaks_with_one_blank() {
        let d = BrailleDocument {
            paragraphs: vec![
                // 段落内の強制改行 → 点字スペース 1 マス。
                text(&[("⠁⠃", false), ("⠉", true)]),
                // つなぎ目に既にスペースがあれば足さない（BES の折返しの行末スペース）。
                text(&[("⠙⠀", false), ("⠑", false), ("⠀⠋", true)]),
                // 段落の途中の改ページはまたいでつなぐ。改ページそのものは書かない。
                text(&[("⠛", false)]),
                ParagraphEntry::Break(PageBreak::default()),
                text(&[("⠓", true)]),
                // 段落末尾のスペースは落とす。
                text(&[("⠊⠀⠀", true)]),
            ],
            config: config(true),
        };
        assert_eq!(
            String::from_utf8(brl(&d, CellEncoding::Unicode)).unwrap(),
            "⠁⠃⠀⠉\n⠙⠀⠑⠀⠋\n⠛⠀⠓\n⠊\n"
        );
    }

    #[test]
    fn braille_text_unicode_keeps_cells() {
        let d = doc(&["⠁⠃⠉"], false);
        assert_eq!(brf_unicode(&d).lines().next().unwrap(), "⠁⠃⠉");
    }

    #[test]
    fn braille_text_unicode_trims_trailing_space_and_separates_pages() {
        // NABCC と同じく行末の点字スペースを落とし、ページ間はフォームフィードで区切る。
        let cfg = DocumentConfig {
            line_width: 5,
            lines_per_page: 1,
            page_header: false,
            ..config(false)
        };
        let d = BrailleDocument::from_paragraphs(&["⠁⠁⠁⠁⠀⠃⠃".to_string()], cfg);
        let out = brf_unicode(&d);
        assert!(out.contains('\x0C'));
        for line in out.split('\n') {
            assert!(!line.ends_with('⠀'), "行末スペースが残っている: {:?}", line);
            assert!(line.chars().count() <= 5, "line_width を超過: {:?}", line);
        }
    }

    #[test]
    fn braille_text_form_feed_between_pages() {
        // lines_per_page=1, ヘッダなし、2段落 → 2ページ → フォームフィードで区切る
        let cfg = DocumentConfig {
            lines_per_page: 1,
            page_header: false,
            ..config(false)
        };
        let d = BrailleDocument::from_paragraphs(&["⠁".to_string(), "⠃".to_string()], cfg);
        let out = String::from_utf8(brf(&d, NabccCase::Upper)).unwrap();
        assert!(out.contains('\x0C'));
    }
}
