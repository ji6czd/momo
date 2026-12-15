# momors-py

日本語テキスト→点字変換エンジン [MOMO](https://github.com/ji6czd/momo) の Python バインディング（Rust製）です。

## インストール

```bash
pip install momors-py
```

## 使い方

```python
from momors_py import Predictor, BrailleTranslator

predictor = Predictor.from_bundled()
result = predictor.predict("吾輩は猫である")
print(result.kana)  # ワガハイワ ネコデ アル

translator = BrailleTranslator()
braille = translator.translate(result.kana)
print(braille.braille)
```

`Predictor` は同梱の学習済みモデルからカナ変換を行い、`BrailleTranslator` はカナ（または英文）を点字に変換します。

原文から点字まで一度に変換し、原文と点字の位置の対応（カーソル位置の写し替えなど）も欲しいときは `translate_line` を使います。
日本語を含まない行は英語として点訳します。英語のテーブルは名前で選べます（`english=None` なら英語行も日本語の点字で書きます）。

```python
translator = BrailleTranslator(english="english_ueb_grade1")  # 英語行は UEB 1級（無縮約）
line = translator.translate_line("吾輩は猫である", predictor)
print(line.braille)
print(line.source_to_braille)  # 原文の各文字 → 点字セルの位置
```
