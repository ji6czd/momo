//! 点字ファイルの読み込み。バイト列を正本 [`BrailleDocument`] へ復元する。
//!
//! BES（`%BET4`、[`read_bes`]）と、その前身 BET（`%BET2`、[`read_bet`]）に対応する。
//! バイト列から印刷イメージへの解読は [`momors_braille_format`] が行い、本モジュールは
//! 印刷イメージから正本への**復元**だけを受け持つ。印刷イメージにはヘッダ行・
//! 強制/暗黙の改ページがすべて焼き込まれているので、次の方針で取り除く:
//!
//! - 改ページ: 行に改ページの印（BES の `0x0C`、[`Line::page_break`]）があれば、そこで
//!   **強制改ページ**とする。印は段落の終わりも表す。印が空行に置かれていれば（BES では
//!   よくある）、その空行は段落にせず、前の行で段落を終える。
//!   印のないページ（BET や、印を書かない作り方の BES）は、生行数が `lines_per_page` に
//!   達していれば**暗黙改ページ**（リフォーマットで消えてよい）とみなして捨て、未満で
//!   終わっていれば強制改ページとして最後の物理行に印を付ける（最終ページは除く）。
//!
//! [`Line::page_break`]: momors_braille_format::Line::page_break
//! - ヘッダ行: 各ページ先頭行を位置で落とす。ただし数符 `⠼` を含む行に限定して誤爆を防ぐ。
//!   （タイトル・ページ番号の中身の復元は点字→数字の逆変換が入ってから。）
//! - 物理行は `logical_end` で区切って段落（[`Segment`] の列）へまとめる。

use crate::document::{
    BrailleDocument, DocumentConfig, PageBreak, PageNumberStyle, ParagraphEntry, Segment,
};
use momors_braille_format::PrintImage;

const NUM_SIGN: char = '⠼'; // U+283C

/// 復元途中の1物理行（段落へグループ化する前）。
struct RawLine {
    content: String,
    logical_end: bool,
    /// この行で強制改ページになる。
    page_break: bool,
    /// 強制改ページがファイルの印（`0x0C`）によるか（行数からの推測でないか）。
    marked: bool,
}

/// BES バイナリ列（`%BET4`）を読み込んで正本ドキュメントへ復元する。
/// マジック・版番号不一致や明らかな破損では `None` を返す。
pub fn read_bes(bytes: &[u8]) -> Option<BrailleDocument> {
    momors_braille_format::read_bes(bytes)
        .ok()
        .map(assemble_document)
}

/// BET バイナリ列（`%BET2`）を読み込んで正本ドキュメントへ復元する。
/// BET は BES の前身形式（バージョン 2）。
/// マジック・版番号不一致や明らかな破損では `None` を返す。
pub fn read_bet(bytes: &[u8]) -> Option<BrailleDocument> {
    momors_braille_format::read_bet(bytes)
        .ok()
        .map(assemble_document)
}

/// 印刷イメージを正本ドキュメントへ組み立てる（BES/BET 共通）。
fn assemble_document(image: PrintImage) -> BrailleDocument {
    let PrintImage {
        line_width,
        lines_per_page,
        pages,
    } = image;

    // 改ページの強制/暗黙判定 + ヘッダ行除去 → 通しの物理行へ。
    let page_count = pages.len();
    let mut raw: Vec<RawLine> = Vec::new();
    for (i, page) in pages.into_iter().enumerate() {
        let raw_count = page.len();
        let has_mark = page.iter().any(|l| l.page_break);
        let mut page: Vec<RawLine> = page
            .into_iter()
            .map(|l| RawLine {
                content: l.content,
                logical_end: l.logical_end,
                page_break: l.page_break,
                marked: l.page_break,
            })
            .collect();

        // 各ページ先頭のヘッダ行を落とす（数符を含む行に限定）。ヘッダ行に改ページの印が
        // あれば、印だけの空行として残す。
        if page
            .first()
            .map(|l| l.content.contains(NUM_SIGN))
            .unwrap_or(false)
        {
            let header = page.remove(0);
            if header.page_break {
                page.insert(
                    0,
                    RawLine {
                        content: String::new(),
                        ..header
                    },
                );
            }
        }

        // 印のないページは、生行数が lines_per_page 未満なら強制改ページ（最終ページは対象外）。
        let forced_break = !has_mark && i + 1 < page_count && raw_count < lines_per_page;
        if forced_break {
            if let Some(last) = page.last_mut() {
                last.page_break = true;
            }
        }

        raw.extend(page);
    }

    // 物理行を logical_end で区切って段落（セグメント列）へまとめる。強制改ページが
    // 起きた場合は Break エントリを独立して挿入する（段落途中で強制改ページが起きた
    // 場合も、その時点までのセグメントの logical_end はそのまま保つ＝段落は Break の
    // 後に継続する）。
    let mut paragraphs: Vec<ParagraphEntry> = Vec::new();
    let mut current: Vec<Segment> = Vec::new();
    for line in raw {
        // 改ページの印だけの空行。空行は段落にせず、段落は前の行で終える
        if line.marked && line.content.is_empty() {
            if let Some(last) = current.last_mut() {
                last.logical_end = true;
                paragraphs.push(ParagraphEntry::Text(std::mem::take(&mut current)));
            }
            paragraphs.push(ParagraphEntry::Break(PageBreak::default()));
            continue;
        }
        let logical_end = line.logical_end;
        let forced = line.page_break;
        current.push(Segment {
            content: line.content,
            logical_end,
        });
        if logical_end || forced {
            paragraphs.push(ParagraphEntry::Text(std::mem::take(&mut current)));
        }
        if forced {
            paragraphs.push(ParagraphEntry::Break(PageBreak::default()));
        }
    }
    if !current.is_empty() {
        paragraphs.push(ParagraphEntry::Text(current));
    }

    let config = DocumentConfig {
        line_width,
        lines_per_page,
        page_header: true,
        // タイトルは読み込み時に落としている（点字→数字の逆変換が入るまで復元しない）。
        title: None,
        number_start: 1,
        number_style: PageNumberStyle::Standard,
    };

    BrailleDocument { paragraphs, config }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::OutputFormat;
    use momors_braille_format::Line;

    fn braille_str(n: usize) -> String {
        std::iter::repeat('⠁').take(n).collect()
    }

    /// テスト用の印刷イメージ。`pages`: 各ページの (内容, logical_end) のリスト。
    fn image(lines_per_page: usize, pages: &[Vec<(&str, bool)>]) -> PrintImage {
        PrintImage {
            line_width: 32,
            lines_per_page,
            pages: pages
                .iter()
                .map(|p| p.iter().map(|&(c, end)| Line::new(c, end)).collect())
                .collect(),
        }
    }

    #[test]
    fn rejects_non_bes() {
        assert!(read_bes(b"not a bes file at all............").is_none());
        assert!(read_bet(b"not a bet file at all............").is_none());
    }

    #[test]
    fn keeps_dimensions() {
        let doc = assemble_document(image(22, &[vec![("⠁⠃⠉", true)]]));
        assert_eq!(doc.config.line_width, 32);
        assert_eq!(doc.config.lines_per_page, 22);
    }

    #[test]
    fn groups_physical_lines_into_paragraphs() {
        // 物理行継続 → 同一段落、論理行終端 → 段落確定
        let doc = assemble_document(image(
            22,
            &[vec![("⠁⠃", false), ("⠉⠙", true), ("⠑⠋", true)]],
        ));
        assert_eq!(doc.paragraphs.len(), 2);
        let text0 = doc.paragraphs[0].as_text().unwrap();
        assert_eq!(text0.len(), 2); // 継続 + 終端
        assert_eq!(text0[0].content, "⠁⠃");
        assert!(!text0[0].logical_end);
        assert!(text0[1].logical_end);
        assert_eq!(doc.paragraphs[1].as_text().unwrap().len(), 1);
    }

    #[test]
    fn drops_header_line_with_number_sign() {
        let header = format!("⠞⠊{}⠼⠁", "⠀".repeat(3));
        let doc = assemble_document(image(22, &[vec![(header.as_str(), true), ("⠁⠃⠉", true)]]));
        assert_eq!(doc.paragraphs.len(), 1);
        assert_eq!(doc.logical_text(0), "⠁⠃⠉");
    }

    #[test]
    fn full_page_break_is_implicit() {
        let doc = assemble_document(image(
            3,
            &[
                vec![("⠁", false), ("⠃", false), ("⠉", true)],
                vec![("⠙", true)],
            ],
        ));
        // 暗黙の改ページは Break エントリを一切生成しない。
        assert!(doc.paragraphs.iter().all(|e| !e.is_break()));
    }

    #[test]
    fn short_page_break_is_forced() {
        let doc = assemble_document(image(
            5,
            &[vec![("⠁", false), ("⠃", true)], vec![("⠉", true)]],
        ));
        // ページ0(段落) → Break → ページ1(段落) という3エントリになる。
        assert_eq!(doc.paragraphs.len(), 3);
        assert!(doc.paragraphs[0].as_text().is_some());
        assert!(doc.paragraphs[1].is_break());
        assert!(doc.paragraphs[2].as_text().is_some());
    }

    #[test]
    fn forced_page_break_mid_paragraph_preserves_continuation() {
        // 強制改ページが段落途中（logical_end=false の行）で起きても、その行の
        // logical_end はそのまま保たれる（段落は Break の後の Text へ継続する）。
        // ページ0は1行だけ（lines_per_page=5未満・最終ページでもない）なので強制改ページになる。
        let doc = assemble_document(image(
            5,
            &[vec![("⠁", false)], vec![("⠃", false), ("⠉", true)]],
        ));
        assert_eq!(doc.paragraphs.len(), 3);
        let text0 = doc.paragraphs[0].as_text().unwrap();
        assert_eq!(text0.len(), 1);
        assert!(!text0[0].logical_end); // 強制改ページを挟んでも段落は継続する
        assert!(doc.paragraphs[1].is_break());
        let text2 = doc.paragraphs[2].as_text().unwrap();
        assert_eq!(text2.len(), 2);
        assert!(!text2[0].logical_end);
        assert!(text2[1].logical_end);
    }

    /// 改ページの印（0x0C）付きの行。BES と同じく論理行の終わりも表す。
    fn marked(content: &str) -> Line {
        Line {
            page_break: true,
            ..Line::new(content, true)
        }
    }

    #[test]
    fn page_break_mark_is_forced_even_on_full_page() {
        // 行数が満ちたページでも、印があれば強制改ページ
        let mut img = image(2, &[vec![("⠁", true)], vec![("⠉", true)]]);
        img.pages[0].push(marked("⠃"));
        let doc = assemble_document(img);
        assert_eq!(doc.paragraphs.len(), 4);
        assert!(doc.paragraphs[2].is_break());
        assert_eq!(doc.logical_text(1), "⠃");
    }

    #[test]
    fn page_break_mark_on_empty_line_is_not_a_paragraph() {
        // BES は印を空行に置くことがある。空行は段落にせず、前の行で段落を終える
        let mut img = image(5, &[vec![("⠁", false)], vec![("⠉", true)]]);
        img.pages[0].push(marked(""));
        let doc = assemble_document(img);
        assert_eq!(doc.paragraphs.len(), 3);
        let text0 = doc.paragraphs[0].as_text().unwrap();
        assert_eq!(text0.len(), 1);
        assert!(text0[0].logical_end);
        assert!(doc.paragraphs[1].is_break());
    }

    #[test]
    fn page_break_mark_on_header_line_is_kept() {
        // ヘッダ行だけのページに印があれば、ヘッダ行を落としても改ページは残る
        let header = format!("{}⠼⠁", "⠀".repeat(5));
        let mut img = image(5, &[vec![], vec![("⠉", true)]]);
        img.pages[0].push(marked(&header));
        let doc = assemble_document(img);
        assert_eq!(doc.paragraphs.len(), 2);
        assert!(doc.paragraphs[0].is_break());
    }

    #[test]
    fn short_page_without_mark_is_forced_only_when_file_has_no_mark() {
        // 印のあるページでは行数から推測しない（印の行で改ページ）
        let mut img = image(5, &[vec![("⠁", true)], vec![("⠉", true)]]);
        img.pages[0].push(marked("⠃"));
        let doc = assemble_document(img);
        let breaks = doc.paragraphs.iter().filter(|e| e.is_break()).count();
        assert_eq!(breaks, 1);
    }

    #[test]
    fn forced_break_on_full_page_survives_bes_round_trip() {
        // 行数がちょうど満ちたところの強制改ページも、BES に書いて読み戻すと残る
        let config = DocumentConfig {
            line_width: 32,
            lines_per_page: 2,
            page_header: false,
            title: None,
            number_start: 1,
            number_style: PageNumberStyle::Standard,
        };
        let mut doc = BrailleDocument::from_paragraphs(&[braille_str(3)], config);
        doc.paragraphs = vec![
            ParagraphEntry::Text(vec![Segment::new(braille_str(3), true)]),
            ParagraphEntry::Text(vec![Segment::new(braille_str(4), true)]),
            ParagraphEntry::Break(PageBreak::default()),
            ParagraphEntry::Text(vec![Segment::new(braille_str(5), true)]),
        ];
        let read = read_bes(&OutputFormat::Bes.write(&doc)).unwrap();
        assert_eq!(read.paragraphs, doc.paragraphs);
    }

    #[test]
    fn empty_paragraph_before_forced_break_survives_bes_round_trip() {
        // 改ページの前の空の段落も、改ページだけのページも、BES に書いて読み戻すと残る
        let config = DocumentConfig {
            line_width: 32,
            lines_per_page: 5,
            page_header: false,
            title: None,
            number_start: 1,
            number_style: PageNumberStyle::Standard,
        };
        let mut doc = BrailleDocument::from_paragraphs(&[braille_str(3)], config);
        doc.paragraphs = vec![
            ParagraphEntry::Text(vec![Segment::new(braille_str(3), true)]),
            ParagraphEntry::Break(PageBreak::default()),
            ParagraphEntry::Text(vec![Segment::new("", true)]),
            ParagraphEntry::Break(PageBreak::default()),
            ParagraphEntry::Break(PageBreak::default()),
            ParagraphEntry::Text(vec![Segment::new(braille_str(5), true)]),
        ];
        let read = read_bes(&OutputFormat::Bes.write(&doc)).unwrap();
        assert_eq!(read.paragraphs, doc.paragraphs);
    }

    #[test]
    fn reads_real_sample_bes() {
        let bytes = include_bytes!("../../../testdata/sample.bes");
        let doc = read_bes(bytes).unwrap();
        assert_eq!(doc.config.line_width, 32);
        assert_eq!(doc.config.lines_per_page, 22);
        assert!(!doc.paragraphs.is_empty());
    }

    #[test]
    fn reads_real_sample_bet() {
        let bytes = include_bytes!("../../../testdata/sample.BET");
        let doc = read_bet(bytes).unwrap();
        assert_eq!(doc.config.line_width, 32);
        assert_eq!(doc.config.lines_per_page, 22);
        assert!(!doc.paragraphs.is_empty());
    }

    #[test]
    fn roundtrip_from_writer_preserves_content() {
        // writer の Bes 出力（ヘッダ無し）を読み戻し、段落ごとの論理テキストが一致する。
        // doc 側は未折返しセグメント、read 側は BES の折返し行だが、連結すれば一致する。
        let config = DocumentConfig {
            line_width: 32,
            lines_per_page: 25,
            page_header: false,
            title: None,
            number_start: 1,
            number_style: PageNumberStyle::Standard,
        };
        let paras = vec![braille_str(10), braille_str(40), braille_str(5)];
        let doc = BrailleDocument::from_paragraphs(&paras, config);
        let bytes = OutputFormat::Bes.write(&doc);

        let read = read_bes(&bytes).unwrap();
        assert_eq!(read.paragraphs.len(), doc.paragraphs.len());
        let restored: Vec<String> = (0..read.paragraphs.len())
            .map(|i| read.logical_text(i))
            .collect();
        let original: Vec<String> = (0..doc.paragraphs.len())
            .map(|i| doc.logical_text(i))
            .collect();
        assert_eq!(restored, original);
    }
}
