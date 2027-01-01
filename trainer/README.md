# 学習ツール

Momo が使うモデルは、すべてこのディレクトリのツールで作ります。学習データは [dataset](../dataset) にあります。

| ディレクトリ | 何を学習するか | もとになるデータ | できるもの |
|---|---|---|---|
| [momo-train](momo-train) | 漢字の読みと、マスあけ | `basic_raw.tsv` | `basic_data_*.mbm` |
| [momo-bert-train](momo-bert-train) | BERT を使った読みとマスあけ（BERT 読みモード） | `basic_raw.tsv` | ONNX のモデル（`momo-bert/`） |
| [momo-accent-train](momo-accent-train) | 読み上げのアクセント | `accent_raw.tsv`（読みは `basic_raw.tsv`） | `accent.mba` |

点字に変換するだけなら、必要なのは `momo-train` のモデルだけです。

## 動かし方

リポジトリのいちばん上で動かします。

```bash
task train          # 読みとマスあけ（30 分以上かかります）
task accent:train   # アクセント（CPU で 5 分ほど）
```

BERT は GPU が要ります。手順は [momo-bert-train/README.md](momo-bert-train/README.md) にあります。

できたモデルは Git に入れません。リリースのときは、`.mbm` と `accent.mba` を GitHub Actions で学習します。
