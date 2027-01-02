# momo-train

Momo の基本のモデルを学習するツールです。漢字の読みと、点字のマスあけを、人が読みを付けた文から学習します。

できたモデル（`.mbm`）は、Rust で書かれた本体の [momors](../../momors) が読み込んで使います。文を点字に変換する機能は、
ここにはありません。変換には `momo` コマンドを使ってください。

## 学習する

リポジトリのいちばん上で動かします。必要なものは [BUILD.md](../../BUILD.md) にあります。

```bash
task train            # 8 並列
task train JOBS=16    # 並列の数を変える
```

30 分以上かかります。終わると、`dataset/` に次のモデルができます。

| ファイル | 大きさの名前 | 内容 |
|---|---|---|
| `braille_basic_large.mbm` | large | 前後 3 字ずつを見て読みを決める |
| `braille_basic_medium.mbm` | medium | large から、影響の小さい重みを除いて小さくしたもの。組み込み機器にも向く |

学習の設定は、[Taskfile.yml](Taskfile.yml) の `train` にあります。モデルは作れるものなので、Git には入れません。

## 間違いを直す

Momo の変換の間違いは、プログラムではなくデータで直します。間違えた語を含む文を `dataset/braille_basic_raw.tsv` に足して、
学習し直します。

1 行に 1 文ずつ、「原文 TAB 読み」を書きます。

```
[今日]はいい天気です。	キョー/ワ/ /イ/イ/ /テン/キ/デ/ス/。
{徳川}{光圀}は3月に旅をした。	トク/ガワ/ /ミツ/クニ/ワ/ /3/ガツ/ニ/ /タビ/ヲ/ /シ/タ/。
```

- 読みは、原文の 1 字ごとに `/` で区切ります。マスあけは、間に空白を 1 つ入れて `/ /` と書きます。
- 読みは、点字の仮名遣いのカタカナで書きます（助詞の「は」は `ワ`、「今日」は `キョー`）。
- 1 字ずつに分けられない読みは、原文のほうを `[ ]` で囲みます。
- 人名は `{ }` で囲みます。姓と名は別々に囲みます。
- 数字と英字は半角で書きます。
- `#` で始まる行は読み飛ばします。今のデータでは、確認のための点字を書いています。

自分で書いた文だけを入れてください。ニュースや本など、ほかの人に著作権のある文は入れられません。

書き方は、学習の前に次のコマンドで点検できます。怪しい所は行番号付きの警告で示し、書き方の誤りなら止まります。

```bash
cd trainer/momo-train
task createdata
```

## 結果を確かめる

学習し直したら、前にできていた文が崩れていないかを確かめます。`task rust` で作った `momo` を使います。

```bash
bash eval/run_regression.sh
```

なぜその読みになったのかは、`momo-inspect` で調べられます。

```bash
echo "今日はいい天気です。" | momors/target/release/momo-inspect trace
```

## しくみ

1 字ごとに、2 つのモデルが順に答えを出します。

- **読みのモデル**：その字をどう読むか。まわりの字とその種類（漢字、ひらがななど）、すでに決まった前の字の読みを
  手がかりにする線形モデルです（scikit-learn の LinearSVC）。
- **マスあけのモデル**：その字の後をあけるか。決定木を組み合わせたモデルです（LightGBM）。

`task train` は、次の順に動きます。

1. `trainer createdata`：`braille_basic_raw.tsv` を、1 行に 1 字の学習データ（`braille_basic_data.tsv`）にします。人名の辞書も作ります。
2. `makedic`：漢字 1 字ごとの読みの候補の辞書を作ります。
3. `trainer train`：2 つのモデルを学習し、`.mbm` に書き出します。
4. `python -m momo_train.exporter`：large から medium を作ります。

手がかりの作り方は、Python の [features.py](src/momo_train/features.py) と Rust の `momors-core` で同じでなければなりません。
片方だけを変えると、学習したとおりに動かなくなります。

## 開発

```bash
cd trainer/momo-train
uv run pytest               # テスト
uv run trainer train --help # 学習の設定の一覧
```

このパッケージは、もともと Momo の本体でした。そのころの記録が [diary.md](diary.md) に残っています。
