# momors-speech の権利表示

momors-speech は BSD-3-Clause（リポジトリの `LICENSE`）で配布します。ただし、次の部分は
Koyori-TTS Nano から移植したもので、元の部分には Apache License 2.0（`licenses/Apache-2.0.txt`）が適用されます。

> Koyori-TTS Nano
> Copyright 2026 yossy and Koyori-TTS Nano contributors
>
> The Apache License 2.0 applies to original project code as described in
> LICENSING.md. Model data, bundled demo assets and audio are excluded.
> See THIRD_PARTY_NOTICES.md for dependency and corpus credits.

- 元のソース：<https://github.com/yossy79/Koyori-TTS-Nano>（コミット `0566ff1cc0c8cd942f0d3f59c336371bf3045e62`）
- 移植した部分と変更点（C++ から Rust に書き直した）
  - `src/mora.rs`：仮名と音素の表（`TABLE`）と、拍への分け方。仮名を発音に寄せて書き換える処理は省いた。
  - `src/layout.rs`：句の切れ目の決め方（`boundaries`）と、音素ごとの特徴量（`chunk`）。無音の長さの指定と、
    長い文の分割を加えた。
  - `native/koyori_voice.cpp`：合成の準備（`prepareTables`）と、呼び出しの手順。音素ごとの長さと、
    2 倍を超える速さを指定できるようにした。

## アクセントのモデル（`accent_basic.mba`）

自作の例文（`dataset/braille_basic_raw.tsv`）に、Google の Mecari（<https://github.com/google/mecari>、Apache License 2.0）が
付けたアクセントの下書きを手本にして学習したものです。Mecari のコードとモデルは含みません。

## feature `koyori` でビルドしたもの

Koyori-TTS Nano のコード・音響モデル・読みとアクセントのモデル・英語の読みの表を含みます（英語の読みの表は、
取り込んだソースに入っているだけで、使っていません）。これらはリポジトリには
入れず、`task speech:fetch` で取得します。取得したファイルは変更していません。

ビルドしたもの（`momo-speech`、`momors_sapi.dll`）を配布するときは、次のものを添え、受け取る人にも同じ条件を
守ってもらう必要があります。

- この文書と `licenses/Apache-2.0.txt`、リポジトリの `LICENSE`
- Koyori-TTS Nano の `LICENSE`・`NOTICE`・`LICENSING.md`・`THIRD_PARTY_NOTICES.md`
- Koyori Model License 2.0（`LICENSE-model.md`）と Koyori Voice Terms 1.0（`speakers/koyori/NOTICE.md`）
- `models/frontend/DICTIONARY-COPYING.txt` と `speakers/koyori/tatoeba.tsv`（学習資料の権利表示）
- 組み込まれている Rust のライブラリの権利表示（`momors/tools/gen_rust_notices.py` で作る）

声は合成話者 Koyori のものです。使う人に、話者と Koyori Voice Terms を示してください。生成した音声を、
第三者が再利用するための素材（学習用のデータセットを含む）として配ることはできません。
