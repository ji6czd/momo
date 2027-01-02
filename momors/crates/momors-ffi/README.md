# momors-ffi

momo を C / C++ から使うためのライブラリです。関数の一覧と説明は `include/momo.h` にあります
（ビルドのときに作られます）。文字列はすべて、null で終わる UTF-16 です。

```cpp
#include <cstdint>
#include <vector>
#include "momo_raii.hpp"  // ハンドルを自動で解放する unique_ptr

auto w = [](const char16_t* s) { return reinterpret_cast<const uint16_t*>(s); };

// モデルのあるフォルダと、名前（"large" か "medium"）で選ぶ。読み込みは重いので使い回す。
momo::PredictorPtr predictor(momo_predictor_from_dir_w(w(u"data"), w(u"large"), nullptr));
momo::BrailleTranslatorPtr translator(momo_braille_translator_from_embedded());
if (!predictor || !translator) return 1;

momo::BrailleResultPtr result(momo_braille_translator_translate_w(
    translator.get(), w(u"東京都民のために"), predictor.get()));
if (!result) return 1;

// 文字列は、大きさを尋ねてから受け取る（大きさには終端の null を含む）。
std::vector<uint16_t> braille(momo_braille_result_braille_text_w(result.get(), nullptr, 0));
momo_braille_result_braille_text_w(result.get(), braille.data(), static_cast<int>(braille.size()));
```

- `.mbm` のパスを直接渡すときは `momo_predictor_new_w` を使います。
- BERT を使うときは、予測器を作ったあとに `momo_predictor_set_bert_w` を呼びます。
- 原文と点字の位置の対応も取れます。例は `examples/cxx/main.cpp` にあります。
