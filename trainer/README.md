# 学習ツール

Momo が使うモデルは、すべてこのディレクトリのツールで作ります。学習データは [dataset](../dataset) にあります。

| ディレクトリ | 何を学習するか | もとになるデータ | できるもの |
|---|---|---|---|
| [momo-train](momo-train) | 漢字の読みと、マスあけ | `braille_basic_raw.tsv` | `braille_basic_*.mbm` |
| [momo-bert-train](momo-bert-train) | BERT を使った読みとマスあけ（BERT 読みモード） | `braille_basic_raw.tsv` | ONNX のモデル（`momo-bert/`） |
| [momo-accent-train](momo-accent-train) | 読み上げのアクセント | `accent_basic_raw.tsv`（読みは `braille_basic_raw.tsv`） | `accent_basic.mba` |

点字に変換するだけなら、必要なのは `momo-train` のモデルだけです。

ファイル名は「用途_分野」で始まります。`basic` は分野を限らない標準のものです。0.15 までは `basic_raw.tsv`、
`basic_data_7.mbm`（large）、`basic_data_7_compact.mbm`（medium）という名前でした。[docs](../docs) の古い記録には、
この名前が残っています。

## 動かし方

リポジトリのいちばん上で動かします。

```bash
task train          # 読みとマスあけ（30 分以上かかります）
task accent:train   # アクセント（CPU で 5 分ほど）
```

BERT は GPU が要ります。手順は [momo-bert-train/README.md](momo-bert-train/README.md) にあります。

できたモデルは Git に入れません。リリースのときは、`.mbm` と `accent_basic.mba` を GitHub Actions で学習します。
