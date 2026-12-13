//! 点字テキスト（BRF、拡張子 `.brf`）の書き出しと、行単位のセル符号化。

use crate::image::PrintImage;
use crate::nabcc::{NabccCase, braille_to_nabcc};

/// 点字のスペース（U+2800）。
const BLANK: char = '⠀';

/// 点字テキストのセルの符号化。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellEncoding {
    /// NABCC で ASCII 1 バイトに符号化する。英字のケースは [`NabccCase`] で選ぶ
    /// （既定は規格どおりの大文字。点字ディスプレイで直接読む用途では小文字）。
    Nabcc(NabccCase),
    /// Unicode 点字（U+2800..=U+28FF）のまま UTF-8 で書く。
    Unicode,
}

/// [`write_brf`] のページの区切り方。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageSeparation {
    /// ページの間にフォームフィード (`\x0C`) だけの行を入れる。
    FormFeed,
    /// フォームフィードを使わず、各ページを 1 ページの行数（`lines_per_page`）まで
    /// 空行で埋める（BASE と同じく最後のページも埋める）。FF を扱えない環境向け。
    Padding,
}

/// 印刷イメージをページごとに区切った点字テキストへ書き出す。
///
/// 各セルの符号化は [`CellEncoding`] で、ページの区切り方は [`PageSeparation`] で選ぶ。
/// 各行の末尾の点字スペース (`⠀` U+2800) は落とす。これにより 1 行が必ず
/// `line_width` マス以内になり、プリンタ印刷時に行幅超過で意図しない折返しが
/// 入るのを防ぐ。代償として、この出力からは折返し位置（行末スペース）を
/// 厳密には再現できない（印刷専用の非可逆形式）。
///
/// 字下げの指定（[`Line::wrap_indent`](crate::image::Line::wrap_indent)）は、その分の
/// 点字スペースを行頭に補って書く（BRF には字下げの指定がないため）。
pub fn write_brf(
    image: &PrintImage,
    encoding: CellEncoding,
    separation: PageSeparation,
) -> Vec<u8> {
    let lines_per_page = image.lines_per_page;
    let mut out: Vec<u8> = Vec::new();
    for (i, page) in image.pages.iter().enumerate() {
        if i > 0 && separation == PageSeparation::FormFeed {
            out.extend_from_slice(b"\x0C\n");
        }
        // 字下げはページごとに 0 から。指定は、それが付いた行の次の行から効く
        let mut indent = 0;
        for line in page {
            push_indented_line(&mut out, &line.content, indent, encoding);
            if let Some(value) = line.wrap_indent {
                indent = value as usize;
            }
        }
        if separation == PageSeparation::Padding {
            out.extend(std::iter::repeat_n(
                b'\n',
                lines_per_page.saturating_sub(page.len()),
            ));
        }
    }
    out
}

/// セル列を 1 行ずつ符号化し、それぞれ LF で終える（ページ書式なし）。
/// 各行の末尾の点字スペースは落とす。
pub fn encode_lines<'a, I>(lines: I, encoding: CellEncoding) -> Vec<u8>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut out: Vec<u8> = Vec::new();
    for line in lines {
        push_line(&mut out, line, encoding);
    }
    out
}

/// 1 行分のセルを符号化して LF で終える。行末の点字スペースは落とす。
fn push_line(out: &mut Vec<u8>, cells: &str, encoding: CellEncoding) {
    push_indented_line(out, cells, 0, encoding);
}

/// 1 行分のセルを、行頭に `indent` マスの点字スペースを補って符号化し、LF で終える。
/// 行末の点字スペースは落とす（セルのない行には字下げも補わない）。
fn push_indented_line(out: &mut Vec<u8>, cells: &str, indent: usize, encoding: CellEncoding) {
    let content = cells.trim_end_matches(BLANK);
    let indent = if content.is_empty() { 0 } else { indent };
    let cells = std::iter::repeat_n(BLANK, indent).chain(content.chars());
    match encoding {
        CellEncoding::Nabcc(case) => out.extend(cells.map(|c| braille_to_nabcc(c, case))),
        CellEncoding::Unicode => {
            for c in cells {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'\n');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Line;

    fn image(lines_per_page: usize, pages: &[&[&str]]) -> PrintImage {
        PrintImage {
            line_width: 5,
            lines_per_page,
            pages: pages
                .iter()
                .map(|p| p.iter().map(|c| Line::new(*c, true)).collect())
                .collect(),
        }
    }

    const UPPER: CellEncoding = CellEncoding::Nabcc(NabccCase::Upper);

    #[test]
    fn encodes_cells_as_nabcc() {
        // ⠁=a/A, ⠃=b/B, ⠉=c/C
        let img = image(22, &[&["⠁⠃⠉"]]);
        assert_eq!(write_brf(&img, UPPER, PageSeparation::FormFeed), b"ABC\n");
        let lower = CellEncoding::Nabcc(NabccCase::Lower);
        assert_eq!(write_brf(&img, lower, PageSeparation::FormFeed), b"abc\n");
    }

    #[test]
    fn unicode_keeps_cells() {
        let img = image(22, &[&["⠁⠃⠉"]]);
        let out = write_brf(&img, CellEncoding::Unicode, PageSeparation::FormFeed);
        assert_eq!(String::from_utf8(out).unwrap(), "⠁⠃⠉\n");
    }

    #[test]
    fn trims_trailing_blank() {
        let img = image(22, &[&["⠁⠁⠁⠁⠀", "⠃⠃⠀⠀"]]);
        assert_eq!(
            write_brf(&img, UPPER, PageSeparation::FormFeed),
            b"AAAA\nBB\n"
        );
        let out = write_brf(&img, CellEncoding::Unicode, PageSeparation::FormFeed);
        assert_eq!(String::from_utf8(out).unwrap(), "⠁⠁⠁⠁\n⠃⠃\n");
    }

    #[test]
    fn form_feed_between_pages() {
        let img = image(1, &[&["⠁"], &["⠃"]]);
        assert_eq!(
            write_brf(&img, UPPER, PageSeparation::FormFeed),
            b"A\n\x0C\nB\n"
        );
    }

    #[test]
    fn padding_fills_pages_without_form_feed() {
        // 1ページ目 3行・2ページ目 1行。FF は出さず、最後のページも空行で 3行に埋める。
        let img = image(3, &[&["⠁", "⠃", "⠉"], &["⠙"]]);
        assert_eq!(
            write_brf(&img, UPPER, PageSeparation::Padding),
            b"A\nB\nC\nD\n\n\n"
        );
    }

    #[test]
    fn wrap_indent_is_written_as_blanks() {
        // t038 の見出し: 8 マスあけた見出しの行に字下げ 10、最後の行で 0 に戻す。
        // 指定は次の行から効き、ページが変わると 0 から
        let mut lines: Vec<Line> = ["⠀⠁", "⠃", "⠉", "⠙"]
            .iter()
            .map(|c| Line::new(*c, false))
            .collect();
        lines[0].wrap_indent = Some(3);
        lines[2].wrap_indent = Some(0);
        let mut next = Line::new("⠑", true);
        next.wrap_indent = Some(2);
        let img = PrintImage {
            line_width: 5,
            lines_per_page: 22,
            pages: vec![
                lines,
                vec![
                    Line::new("⠋", false),
                    next,
                    Line::new("", true),
                    Line::new("⠛", true),
                ],
            ],
        };
        let out = write_brf(&img, CellEncoding::Unicode, PageSeparation::FormFeed);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "⠀⠁\n⠀⠀⠀⠃\n⠀⠀⠀⠉\n⠙\n\x0C\n⠋\n⠑\n\n⠀⠀⠛\n"
        );
        assert_eq!(
            write_brf(&img, UPPER, PageSeparation::FormFeed)[..10],
            *b" A\n   B\n  "
        );
    }

    #[test]
    fn encode_lines_one_per_line() {
        let out = encode_lines(["⠁⠃⠀⠉", "", "⠛⠀"], CellEncoding::Nabcc(NabccCase::Lower));
        assert_eq!(out, b"ab c\n\ng\n");
    }
}
