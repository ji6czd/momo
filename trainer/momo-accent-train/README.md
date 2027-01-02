# アクセントのモデルの道具

momo のアクセントのモデルを作るための、評価とデータ作りの道具です。

| ファイル | 内容 |
|---|---|
| `accent_lib.py` | 出力の読み取り、拍の書き方の統一、句の比較 |
| `mecari_batch.cjs` | Google の Mecari（WASM）で、読みとアクセントを付ける |
| `01_compare.py` | JSUT の人手のラベルを物差しに、Koyori・OpenJTalk・Mecari を比べる |
| `momo_data.py` | `braille_basic_raw.tsv` の注釈を、読み上げの拍と原文の位置にする（`momors-speech` を通す） |
| `02_draft.py` | アクセントのマスター `dataset/accent_basic_raw.tsv` を点検し、まだ無い文の下書きを後ろに足す |
| `accent_model.py` | 拍ごとの手がかりとネットワーク、`.mba` への書き出し。Rust の `accent.rs` と同じ計算 |
| `03_train.py` | `accent_basic_raw.tsv` から学び、Rust の計算と同じになるかを確かめる。`--work` を渡すと JSUT でも採点する |

## 学習のしかた

    task accent:train

`dataset/accent_basic.mba` ができる。要るのはリポジトリにある `braille_basic_raw.tsv` と `accent_basic_raw.tsv` だけで、CPU で
5 分ほど。`.mba` は作れるものなので Git には入れず、リリースのときは GitHub Actions で学習する。

`braille_basic_raw.tsv` を直しても、そのまま学習できる（アクセントがまだ無い文と、読みが合わなくなった行は使わない。
1 割を超えたら止まる）。

## アクセントのマスター

`dataset/accent_basic_raw.tsv` は `原文 TAB アクセント`。`braille_basic_raw.tsv` と同じく、手で直して育てる。

    このデータは古い。	コノ|デ'ータワ|フル'イ。

- `'` は下がる所（直前の拍まで高い）。1 つの句に 1 つまでで、無ければ平板。
- `|` は句の切れ目。`、。？` は休止で、注釈と同じ所に置く。
- `[ ]` で囲んだ所は学習に使わない。
- 仮名は `braille_basic_raw.tsv` の注釈のまま（長音は `ー`、助詞の「は・へ・を」は `ワ`・`エ`・`ヲ`）。

例文を足したら、次のコマンドで下書きを後ろに足す。**今ある行は書き換えない。** 書き方の誤りと、注釈と合わない行も
行番号で示す。足す文が無ければ Mecari は要らない。

    task accent:draft

注釈の読みを直して合わなくなった行は、手で直すか、`task accent:draft -- --redo` で、その行だけ下書きを作り直す。

## 下書き作りと評価に用意するもの（リポジトリには入れない）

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
| braille_basic_raw（550 文） | 89.4% | 63.0% | 66.8% |
| CC100（465 文） | 89.7% | 68.0% | 69.9% |

## 下書き

最初の 16,790 文は、Mecari の下書きのまま入れた（2027-01-01）。

聞き比べ（食い違う 12 文、名前は伏せた）では OpenJTalk 7・Mecari 5 で、差が付かなかった。どちらを先生にするかは、
それぞれで学んだモデルを JSUT で比べて決めた（次の節）。

## モデル（2027-01-01）

`dataset/accent_basic.mba`。拍ごとに「直後で下がる」「直後が句の切れ目」の点数を出す、
畳み込み 4 層・幅 192 のネットワーク（重み 90 万個を int8 にして 0.94 MB）。JSUT で採点するには、次のようにする。

    task accent:train -- --work <01_compare.py の作業用のフォルダー>

JSUT のうち、読みがすべて一致した 3,641 文での比較（JSUT は学習に使っていない）。

| | Koyori | OpenJTalk | momo 0.94 MB | momo 0.43 MB | momo 0.42 MB |
|---|---|---|---|---|---|
| 先生 | | | Mecari | Mecari | OpenJTalk |
| 切れ目の適合率 | 86.1% | 94.2% | 93.5% | 93.5% | 93.8% |
| 切れ目の再現率 | 79.3% | 89.4% | 91.9% | 91.7% | 88.8% |
| 切れ目が合った句でのアクセント | 63.2% | 87.1% | 85.6% | 85.1% | 80.9% |
| 句の完全一致 | 39.5% | 68.5% | 70.2% | 69.5% | 62.7% |

- 先生は Mecari にした。OpenJTalk の下書きは、比べ終わったので残していない。
- 予備の比較（休止の `、。` が学習データから抜けていたときのもの）では、GBDT は同じくらい良かったが
  約 3 MB になる見込みで、線形モデルは 3 ポイントほど低かった。句への分け方をそのまま学習の目標にする
  方法は、良くならなかった。
- 弱いのは、地名（千代田区丸の内）、カタカナの複合語（点字ディスプレイ）、学習に少ない語。
