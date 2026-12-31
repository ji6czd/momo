# アクセントのモデルの道具

momo のアクセントのモデルを作るための、評価とデータ作りの道具です。

| ファイル | 内容 |
|---|---|
| `accent_lib.py` | 出力の読み取り、拍の書き方の統一、句の比較 |
| `mecari_batch.cjs` | Google の Mecari（WASM）で、読みとアクセントを付ける |
| `01_compare.py` | JSUT の人手のラベルを物差しに、Koyori・OpenJTalk・Mecari を比べる |
| `momo_data.py` | `basic_raw.tsv` の注釈を、読み上げの拍と原文の位置にする（`momors-speech` を通す） |
| `02_draft.py` | `basic_raw.tsv` に Mecari と OpenJTalk の下書きを付け、`dataset/accent_draft.tsv` に書く |
| `accent_model.py` | 拍ごとの手がかりとネットワーク、`.mba` への書き出し。Rust の `accent.rs` と同じ計算 |
| `03_train.py` | 下書きから学び、JSUT で採点し、Rust の計算と同じになるかを確かめる |

## 用意するもの（リポジトリには入れない）

- `D:\ThirdParty\jsut-label`：<https://github.com/sarulab-speech/jsut-label> を取得したもの。CC BY-SA などが
  混ざっているので、**評価だけに使い、学習には使わない**。
- `D:\ThirdParty\mecari-runtime`：次の2つから作る（Mecari は Apache-2.0）。
  - <https://google.github.io/mecari/> の `mecari_wasm_wrapper.js`（`.cjs` に改名）と `mecari_wasm_wrapper.wasm`
  - <https://github.com/google/mecari/releases> の `mecari_prons_pitch.bin`（models-20261226 を使用）を xz で圧縮した
    `mecari_prons_pitch.bin.xz`
- `momo-speech`：`task speech:build`

## 結果（2026-12-31）

JSUT 4,998 文のうち、読みがすべて一致した 3,641 文での比較。

| | Koyori | OpenJTalk | Mecari（参考） |
|---|---|---|---|
| 切れ目の適合率 | 86.1% | 94.2% | 99.2% |
| 切れ目の再現率 | 79.3% | 89.4% | 99.2% |
| 切れ目が合った句でのアクセント | 63.2% | 87.1% | 97.6% |
| 句の完全一致 | 39.5% | 68.5% | 95.7% |

**Mecari の点数は精度の証拠にならない。** 人手のラベルの例外的な付け方（59 回中 1 回だけ平板の「彼は」など）まで
再現するので、JSUT のラベルを学習しているとみられる。同じ字面で 5 回以上出て 1 割以下しか無い付け方 28 件のうち、
Mecari は 71%、OpenJTalk は 14% が一致した。

JSUT 以外の文（各 700 文のうち、読みが 3 つとも一致した文）で、切れ目が合った句のアクセントが一致した割合：

| | Mecari と OpenJTalk | Mecari と Koyori | OpenJTalk と Koyori |
|---|---|---|---|
| JSUT（517 文） | 87.1% | 63.5% | 66.4% |
| basic_raw（550 文） | 89.4% | 63.0% | 66.8% |
| CC100（465 文） | 89.7% | 68.0% | 69.9% |

## 下書き

`dataset/accent_draft.tsv` は `原文 TAB Mecari の下書き TAB OpenJTalk の下書き`。自動で作るので Git には入れない。

聞き比べ（食い違う 12 文、名前は伏せた）では OpenJTalk 7・Mecari 5 で、差が付かなかった。どちらを先生にするかは、
それぞれで学んだモデルを JSUT で比べて決めた（次の節）。

## モデル（2027-01-01）

`dataset/accent.mba`（Git には入れない）。拍ごとに「直後で下がる」「直後が句の切れ目」の点数を出す、
畳み込み 4 層・幅 192 のネットワーク（重み 90 万個を int8 にして 0.94 MB）。CPU だけで約 5 分で学べる。

    uv run --project momo-bert-train --no-sync --with ./momo-train \
        python tools/accent/03_train.py --work <作業用のフォルダー> --out dataset/accent.mba

JSUT のうち、読みがすべて一致した 3,641 文での比較（JSUT は学習に使っていない）。

| | Koyori | OpenJTalk | momo 0.94 MB | momo 0.43 MB | momo 0.42 MB |
|---|---|---|---|---|---|
| 先生 | | | Mecari | Mecari | OpenJTalk |
| 切れ目の適合率 | 86.1% | 94.2% | 93.5% | 93.5% | 93.8% |
| 切れ目の再現率 | 79.3% | 89.4% | 91.9% | 91.7% | 88.8% |
| 切れ目が合った句でのアクセント | 63.2% | 87.1% | 85.6% | 85.1% | 80.9% |
| 句の完全一致 | 39.5% | 68.5% | 70.2% | 69.5% | 62.7% |

- 先生は Mecari にした。
- 予備の比較（休止の `、。` が学習データから抜けていたときのもの）では、GBDT は同じくらい良かったが
  約 3 MB になる見込みで、線形モデルは 3 ポイントほど低かった。句への分け方をそのまま学習の目標にする
  方法は、良くならなかった。
- 弱いのは、地名（千代田区丸の内）、カタカナの複合語（点字ディスプレイ）、学習に少ない語。
