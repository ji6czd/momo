# momors-braille

Braille translators from [MOMO](https://github.com/ji6czd/momo), a Japanese text-to-braille engine.

- **Japanese kana → Japanese braille** (`JapaneseTranslator`)
- **Japanese braille → kana** (`BrailleBackTranslator`): whole strings, or one cell at a time with
  a small `Copy` state for input methods and editors
- **English → Unified English Braille**, grade 1 and grade 2 (`EnglishTranslator`)
- `BrailleTranslator` picks Japanese or English per line

Input and output are plain strings; braille is Unicode braille (U+2800..). The translation tables
are TOML data embedded in the crate, so it needs no files at run time. Its only dependencies are
`serde`, `toml` and `thiserror`.

## Example

```rust
use momors_braille::{BrailleBackTranslator, JapaneseTranslator};

fn main() -> momors_braille::Result<()> {
    let forward = JapaneseTranslator::from_embedded()?;
    assert_eq!(forward.translate("アイウエオ")?.braille_text(), "⠁⠃⠉⠋⠊");

    let back = BrailleBackTranslator::from_embedded()?;
    assert_eq!(back.back_translate("⠼⠁⠃⠉⠙⠑"), "12345");
    Ok(())
}
```

## Scope and limitations

- Japanese input must already be the **kana reading**. Kanji are not handled here; in MOMO they are
  read by a separate model (`momors-core`), which is not published.
- English inside Japanese text is written in uncontracted English braille (UEB grade 1). Words and
  phrases go in foreign-language quotation marks (⠦ … ⠴); abbreviations and units take the
  foreign-letter sign (⠰). A run of English counts as words when it has a word of five or more
  letters that is not all capitals (`Twitter`), or two or more words in a row (`iPad Air`). The
  thresholds are in the table (`[flags.foreign_quote]`). Where kana follows English without a space,
  the connecting sign ⠤ is written between them (Xセン ⠰⠠⠭⠤⠻⠴). URLs, e-mail addresses and file names are
  not put in quotation marks; the computer-braille enclosure ⠠⠦ … ⠠⠴ is not written yet.
- Back-translation recovers **kana, not kanji**: the forward direction loses that information.
  It covers kana (including voiced and contracted sounds), digits, grade 1 Latin letters, basic
  punctuation and spaces. Text in foreign-language quotation marks (⠦ … ⠴) is read as
  uncontracted English braille (UEB grade 1), and the marks themselves are not output.
  There is no back-translation of whole English (UEB) texts, of contracted English braille, or of
  the computer-braille enclosure ⠠⠦ … ⠠⠴ used for URLs and e-mail addresses yet.
- Characters that cannot be back-translated are dropped by default;
  `BackTransUnknownCharPolicy::PassThrough` keeps them.
- Symbols marked `back = false` in a table are not back-translated: where two symbols share a
  braille pattern, the table says which one to return, and entries that only spell out a reading
  (circled numbers, era names) come back as that reading. Small kana that do not form a
  contracted sound (ァ) are written like the normal kana and come back as those (ア). Loading a table fails if a pattern
  would back-translate to more than one character (except an opening and closing bracket pair).
- To read braille files (BES/BET) or write BES, BASE and BRF, use the sibling crate
  [`momors-braille-format`](https://crates.io/crates/momors-braille-format).

API documentation is written in Japanese.

## 日本語

MOMO の点字変換器です。かな列と日本語点字の相互変換（逆変換はセル単位の逐次変換も可）、英文から
UEB（1級・2級）への変換を、文字列どうしで行います。変換テーブルは TOML として埋め込んであり、
実行時にファイルは要りません。

- 日本語の入力は、読みに変換済みのかなです。漢字は扱いません（MOMO では別のモデルが読みを決めます）。
- 日本語の中の英語は、縮約のない英語点字（UEB 1級）で書きます。語や句は外国語引用符（⠦ … ⠴）で
  囲み、略称や単位には外字符（⠰）を付けます。囲むのは、大文字だけでない 5 文字以上の語（Twitter）が
  あるときと、二語以上続くとき（iPad Air）です。この数は表の `[flags.foreign_quote]` で変えられます。
  英語の後にあけずにかなが続くときは、つなぎ符 ⠤ を入れます（Xセン ⠰⠠⠭⠤⠻⠴）。
  URL・メールアドレス・ファイル名は囲みません（情報処理用点字 ⠠⠦ … ⠠⠴ は、まだ書けません）。
- 逆変換で戻るのはかなまでです。外国語引用符（⠦ … ⠴）の中は縮約のない英語点字（UEB 1級）として
  読み、引用符そのものは出力しません。英文全体の逆変換、縮約のある英語点字、URL・メールアドレスを
  囲む情報処理用点字（⠠⠦ … ⠠⠴）の逆変換はまだありません。
- テーブルで `back = false` を付けた記号は逆変換で戻しません（同じ点字の記号のどちらに戻すか、
  丸数字・元号のように読みを点字で書いただけのものは読みのまま）。複合音にならない小文字のかな
  （ァ など）は通常のかなと同じ点字で書き、逆変換では通常のかな（ア）に戻ります。戻す先が重なるテーブルは
  読み込みでエラーになります（同じ点字の開き括弧と閉じ括弧の組は除く）。
- 点字ファイルの読み書きは `momors-braille-format` を使ってください。

## License

BSD-3-Clause
