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
(a wrap), `true` means it ends there. Japanese braille in these files can be turned back into kana
with `BrailleBackTranslator` from the sibling crate
[`momors-braille`](https://crates.io/crates/momors-braille).

## What this crate does not do

The print image is returned as written, without interpretation:

- **Page header lines** (title and page number) are ordinary lines. The crate does not detect or
  remove them.
- **Page breaks** are kept as page boundaries. The crate does not decide whether a page ended
  because it was full or because the author forced a break.
- BES stores 6-dot cells only.

## 日本語

MOMO の点字ファイル形式の読み書きです。すべて印刷イメージ `PrintImage`（ページ × 物理行）を経由し、
ファイルに書かれているとおりのページ・行を扱います。ヘッダ行の判定や除去、改ページが強制か暗黙かの
判定、段落への組み直しといった解釈はしません。

- BES は読み書き、BET は読み込み、BASE と BRF（NABCC または Unicode 点字）は書き出しに対応します。
- 点字をかなに戻すには `momors-braille` の `BrailleBackTranslator` を使ってください。

## License

BSD-3-Clause
