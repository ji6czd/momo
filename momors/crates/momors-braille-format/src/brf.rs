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
        for line in page {
            push_line(&mut out, &line.content, encoding);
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
    let content = cells.trim_end_matches(BLANK);
    match encoding {
        CellEncoding::Nabcc(case) => {
            out.extend(content.chars().map(|c| braille_to_nabcc(c, case)));
        }
        CellEncoding::Unicode => out.extend_from_slice(content.as_bytes()),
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
    fn encode_lines_one_per_line() {
        let out = encode_lines(["⠁⠃⠀⠉", "", "⠛⠀"], CellEncoding::Nabcc(NabccCase::Lower));
        assert_eq!(out, b"ab c\n\ng\n");
    }
}
