# momors-braille-format

Braille file formats from [MOMO](https://github.com/ji6czd/momo), a Japanese text-to-braille engine.

Every read and write goes through a `PrintImage`: the pages of physical braille lines exactly as
the file lays them out, plus the line width and lines per page.

| Format | Extension | Read | Write |
| --- | --- | --- | --- |
| BES (`%BET4`, IBM braille editing system) | `.bes` | yes | yes |
| BET (`%BET2`, the older version of BES) | `.bet` | yes | |
| BASE (PC-9801) | `.bse` | | yes |
| Braille text, NABCC or Unicode braille | `.brf` | | yes |

The only dependency is `thiserror`.

## Example

```rust
use momors_braille_format::{Line, PrintImage, read_bes, write_bes};

fn main() -> momors_braille_format::Result<()> {
    let mut image = PrintImage::new(32, 22);
    image.pages.push(vec![
        Line::new("⠁⠃⠀", false), // wrapped: the paragraph goes on to the next line
        Line::new("⠉", true),    // end of the paragraph
    ]);

    let bytes = write_bes(&image);
    assert_eq!(read_bes(&bytes)?, image);
    Ok(())
}
```

Each `Line` carries `logical_end`: `false` means the paragraph continues on the next physical line
(a wrap), `true` means it ends there.

BES files can also put marks at the end of a line. They are read into `Line` and written back:

- `next_is_heading` (`0xF4`): the next physical line is a heading.
- `wrap_indent` (`0xF6` and a value byte): the number of blank cells to indent each line after
  this one on the same page, until the next such mark. It applies to the first line of a
  paragraph as well as to wrapped lines. The lines are stored without these cells; `write_brf`
  and `write_base` add them. A page starts with no indent, and an indent that goes on from the
  previous page is given again on the page's first line.
- `page_break` (`0x0C`): the author ended the page here (a forced page break). In BES this
  mark also ends the paragraph and takes the place of `0x0D`, so a line with it is read with
  `logical_end` set, and is written with `0x0C` only.

Some parts of a BES file are skipped when reading, so they are not kept and are lost when the
image is written back: the control area after the extended header (up to the first `0xFF`),
`0xF5` and its value byte (its meaning is unknown), and graphics (`0xFC`, a 2-byte count, and
32 bytes for each). Pages larger than 64 KiB, with a 32-bit size, are read.

Japanese braille in these files can be turned back into kana with `BrailleBackTranslator` from the
sibling crate [`momors-braille`](https://crates.io/crates/momors-braille).

## What this crate does not do

The print image is returned as written, without interpretation:

- **Page header lines** (title and page number) are ordinary lines. The crate does not detect or
  remove them.
- **Page breaks** are kept as page boundaries. The crate does not guess whether a page ended
  because it was full or because the author forced a break; it only reports the BES mark
  (`page_break`) when the file has one.
- BES stores 6-dot cells only.

## 日本語

MOMO の点字ファイル形式の読み書きです。すべて印刷イメージ `PrintImage`（ページ × 物理行）を経由し、
ファイルに書かれているとおりのページ・行を扱います。ヘッダ行の判定や除去、改ページが強制か暗黙かの
推測、段落への組み直しといった解釈はしません。BES の行末の印（`0xF4` 次の行が見出し、`0xF6`
次の行からの字下げ（マス数。BRF と BASE の書き出しではそのマスを補う）、`0x0C` 作成者が入れた改ページ）は、`Line` の `next_is_heading`・
`wrap_indent`・`page_break` に読み、書き出しでも書きます。BES のコントロールエリア、`0xF5` と
その値（意味は不明）、グラフィック（`0xFC`）は読み飛ばすので、書き出すと失われます。

- BES は読み書き、BET は読み込み、BASE と BRF（NABCC または Unicode 点字）は書き出しに対応します。
- 点字をかなに戻すには `momors-braille` の `BrailleBackTranslator` を使ってください。

## License

BSD-3-Clause
