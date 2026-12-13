//! BASE 形式（PC-9801 用の点字ファイル、拡張子 `.bse`）の書き出し。

use crate::image::PrintImage;
use crate::nabcc::{NabccCase, braille_to_nabcc};

/// 点字のスペース（U+2800）。
const BLANK: char = '⠀';

/// 印刷イメージを BASE 形式のバイト列へ書き出す。
///
/// - ヘッダ: 512 バイト（末尾 8 バイトが `ppppccll` = ページ数・行幅・行数）+ 改行。
/// - ページデータ: 各ページ必ず `lines_per_page` 行（不足は空行で埋める）。
/// - セルは NABCC の大文字固定（JBCC 由来のため小文字の揺れはない）。
/// - 字下げの指定（[`Line::wrap_indent`](crate::image::Line::wrap_indent)）は、その分の
///   スペースを行頭に補って書く（BASE には字下げの指定がないため）。
pub fn write_base(image: &PrintImage) -> Vec<u8> {
    let page_count = image.pages.len();
    let line_width = image.line_width;
    let lines_per_page = image.lines_per_page;

    let mut out = String::new();

    let format_info = format!("{:04}{:02}{:02}", page_count, line_width, lines_per_page);
    out.extend(std::iter::repeat(' ').take(504));
    out.push_str(&format_info);
    out.push('\n');

    for page in &image.pages {
        // 字下げはページごとに 0 から。指定は、それが付いた行の次の行から効く
        let mut indent = 0;
        for i in 0..lines_per_page {
            if let Some(line) = page.get(i) {
                // セルのない行には字下げも補わない
                if !line.content.trim_end_matches(BLANK).is_empty() {
                    out.extend(std::iter::repeat_n(' ', indent));
                }
                for c in line.content.chars() {
                    out.push(braille_to_nabcc(c, NabccCase::Upper) as char);
                }
                if let Some(value) = line.wrap_indent {
                    indent = value as usize;
                }
            }
            out.push('\n');
        }
    }

    out.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Line;

    #[test]
    fn header_and_padded_pages() {
        let img = PrintImage {
            line_width: 32,
            lines_per_page: 3,
            pages: vec![vec![Line::new("⠁⠃", true)], vec![Line::new("⠉", true)]],
        };
        let out = String::from_utf8(write_base(&img)).unwrap();
        let (header, body) = out.split_at(513);
        assert_eq!(header.len(), 513);
        assert!(header.ends_with("00023203\n"));
        assert_eq!(body, "AB\n\n\nC\n\n\n");
    }

    #[test]
    fn wrap_indent_is_written_as_spaces() {
        // 指定は次の行から効き、ページが変わると 0 から。セルのない行には補わない
        let mut lines: Vec<Line> = ["⠀⠁", "⠃", "", "⠉"]
            .iter()
            .map(|c| Line::new(*c, false))
            .collect();
        lines[0].wrap_indent = Some(3);
        lines[2].wrap_indent = Some(0);
        let img = PrintImage {
            line_width: 32,
            lines_per_page: 4,
            pages: vec![lines, vec![Line::new("⠙", true)]],
        };
        let out = String::from_utf8(write_base(&img)).unwrap();
        assert_eq!(&out[513..], " A\n   B\n\nC\nD\n\n\n\n");
    }
}
