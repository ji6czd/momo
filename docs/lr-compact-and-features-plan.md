# 線形・GBDT モデルの軽量化と特徴量拡張計画

作成: 2026-12-14  
関連: [`ls-plan.md`](ls-plan.md)、[`esp32-mcu-feasibility.md`](esp32-mcu-feasibility.md)、[`esp32p4-plan.md`](esp32p4-plan.md)

## 背景と目的

現行の線形＋GBDT パイプライン（`momo-train` ＋ `momors-core`）は、形態素解析器・品詞辞書に依存しない設計により組み込み（ESP32-P4 / Milk-V Duo）や WASM での高速動作を実現している一方、以下の 2 つの課題を抱えている。

1. **語彙・重みサイズの肥大化**: 文字バイグラム・トライグラム（`bi_*` / `tri_*`）の低頻度エントリまで全て統合語彙テーブルへ入るため、`w4` が約 11.8MB（ESP32-P4 の 12MB フラッシュ枠ぎりぎり）、`w5` が約 24.9MB、`w7` が約 38.0MB に膨らみ、`w5` 以上が組み込み環境へ載らない。
2. **線形読みモデル（`LinearSVC`）の汎化不足**: 文字単体（`char_s`）と隣接文字種（`type_p1` / `type_n1`）が独立した重みしか持たず、また漢字連続の末尾位置が表現されていないため、低頻度語や活用語尾の変化に弱い。

本計画では、**`.mbm` フォーマット互換を保ったまま効く軽量化（Phase 1）**を先行させ、**効果検証済みの軽量特徴量追加（Phase 2、`.mbm` `0x0C`）**を段階的に進める。

> **設計原則: 助詞・活用の機械的判定は入れない**  
> ひらがな 1 文字や局所窓から「助詞か活用語尾か」を規則で判定することはできない（「に」「て」「く」「る」「た」等は名詞・副詞・助詞・語尾に広く重複する）。また境界 GBDT（LightGBM）は `categorical.py` 経由で `char_s`/`char_n1` 等の部分集合分岐を既に自動学習している。よって文字の品詞的グルーピングは導入せず、**文字種・位置から 100% 機械的に確定する構造特徴だけ**を対象とする。

> **学習データ（`dataset/basic_raw.tsv`）への影響はなし**  
> 対象とする特徴量はすべて入力文字列から O(1) で計算できるため、`basic_raw.tsv` へのアノテーション追記・変更は不要。既存の `createdata` → `train` でそのまま再学習できる。

---

## 全体フェーズ

| Phase | 内容 | `.mbm` 形式 | 主な変更先 |
|---|---|---|---|
| **0** | `w4` / `w5` / `w7` ベースライン比較 | `0x0B`（変更なし） | 評価手順（`tools/llm_reading` 等） |
| **1** | n-gram 頻度足切り・L1 正則化・重み枝刈り | `0x0B`（**変更なし**） | `momo-train`（`trainer.py`, `cli.py`） |
| **2** | 軽量特徴量の追加（アブレーション → Rust 同期） | `0x0B` → `0x0C` | `momo-train` ＋ `momors-core` |
| **3** | 回帰・実機（ESP32-P4）・WASM 確認 | `0x0C` | `eval/`, `momors-esp32`, `momors-wasm` |

---

## Phase 0：ベースライン計測（`w4` / `w5` / `w7`）

`docs/esp32-mcu-feasibility.md` で未実施のまま残っている `w4` vs `w5` の精度差と、セクション別のサイズ内訳を同一条件で計測し、判断基準を固定する。

### 計測対象
- `dataset/basic_raw.tsv` の固定分割（`tools/llm_reading/01_split.py` と同じ `train` / `dev` 分割）で学習した `window = 4, 5, 7`。

### 記録項目
1. **精度（`dev`）**: `kanji_slot_acc`、`slot_acc`、`sentence_exact`、`boundary_f1`。
2. **文脈読み分け**: `dataset/eval_context.tsv`（`dev` 行）での語別・読み別正答率。
3. **回帰テスト**: `eval/run_regression.sh`（`small`, `medium`, `large`）。
4. **サイズ・メモリ**: `.mbm` 全体サイズ、`exporter.py` 出力のセクション別内訳（語彙テーブル / 読みモデル重み / 境界モデル）、`momors-core`（`diagnostics` feature）での展開後ヒープ使用量。

---

## Phase 1：語彙足切り・L1 正則化によるモデル軽量化（フォーマット互換）

### 設計上の制約（`cat ⊆ 読み語彙` の維持）
`trainer/momo-train/src/momo_train/exporter.py` の統合語彙テーブル（version `0x07` 以降）と `momors-core/src/boundary.rs` は、**「GBDT 境界モデルのカテゴリカルキーが読みモデルの語彙の部分集合である」**ことを前提としている。

したがって、n-gram の頻度足切りは**`DictVectorizer` および `fit_categorical` に渡す前の `X_dicts` 段階で一括フィルタリング**する。これにより両モデルが同一の語彙空間を参照し、低頻度 n-gram は学習・推論とも一貫して「未登録（GBDT では欠損 `NaN`）」として扱われるため、`.mbm` フォーマット変更なしでそのまま動作する。

### 1.1 n-gram 頻度足切り（`--ngram-min-df`）
- **対象ファイル**: `trainer/momo-train/src/momo_train/trainer.py`、`trainer/momo-train/src/momo_train/cli.py`
- **足切り対象キー**:
  - **対象外（必ず残す）**: `bias`、`char_s=`、`char_p*=`、`char_n*=`、`type_*=`、`read_p*=`、`kanji_*`、`jnum_*`、`name_*`。低頻度漢字の単一文字重みを落とさないため。
  - **対象（頻度で絞る）**: bigram 6 種（`bi_p1_s=`, `bi_p2_p1=`, `bi_p3_p2=`, `bi_s_n1=`, `bi_n1_n2=`, `bi_n2_n3=`）と trigram 5 種（`tri_p3_p2_p1=`, `tri_p2_p1_s=`, `tri_p1_s_n1=`, `tri_s_n1_n2=`, `tri_n1_n2_n3=`）。
- **CLI オプション**:
  - `--ngram-min-df N`（整数、既定 `1`＝従来互換）。
  - `N > 1` の場合、`X_dicts` 全体の対象キー出現数を集計し、`count < N` のキーを各サンプル辞書から削除してから `DictVectorizer` と `fit_categorical` へ渡す。

### 1.2 L1 正則化・枝刈り調整（`--read-penalty`, `--read-c`, `--prune-threshold`）
- **対象ファイル**: `trainer/momo-train/src/momo_train/trainer.py`（`_fit_ovr_batch`, `train`）、`trainer/momo-train/src/momo_train/cli.py`
- **追加オプション**:
  - `--read-penalty {l2,l1}`（既定 `l2`）
  - `--read-c FLOAT`（省略時は既存の `window` 別デフォルト：`w4=0.1`, `w5/w7=1.0`）
  - `--prune-threshold FLOAT`（既定 `0.01`＝現行の `PRUNE_THRESHOLD`）
- **実装**:
  - `l1` 指定時は `LinearSVC(penalty="l1", dual=False, ...)` を使用し、CSC 行列の非ゼロ要素数（`nnz` → `rowind`・`data` サイズ）を削減する。
  - **死んだ列のポスト整理（任意段階）**: L1 や強い枝刈りによって「読みモデル全クラスで重み 0（`csc_col_nnz == 0`）」となった列のうち、**GBDT の木（`booster_.dump_model()`）の全分岐に一切登場しないキー**（線形境界なら重み 0 のキー）を特定できれば、統合語彙と `boundary_cat_vocabs` からも除去して `vocab_bytes` をさらに削れる。まずは `ngram_min_df` 単体での削減効果を測定した上で採否を決める。

### 1.3 実験計画と判定基準
- **探索軸**: `window ∈ {4, 5, 7}` × `ngram_min_df ∈ {1, 2, 3, 5}` × `read_penalty ∈ {l2, l1 (C=0.3, 0.5, 1.0)}` × `prune_threshold ∈ {0.01, 0.03}`。
- **判定基準**:
  - `dev` の `kanji_slot_acc`・`boundary_f1` 低下が **0.1〜0.2pt 以内** かつ `eval/run_regression.sh` を維持できる最小構成を特定する。
  - **重要確認**: 圧縮した `w5` が ESP32-P4 のモデルパーティション（12.0MB フラッシュ / 32MB PSRAM）に収まり、かつ `w4` より高精度になるかを判定する。

### 1.4 テスト
- `trainer/momo-train/tests/test_trainer.py` に、`ngram_min_df=2` および `read_penalty="l1"` で `train()` → `export()` → `.mbm` 生成まで正常完了することを確認する単体テストを追加する。

---

## Phase 2：軽量な構造特徴量の追加（Python アブレーション → Rust 同期）

### 2.1 候補特徴量

#### ① `kanji_pos_last`（漢字連続の末尾位置フラグ）
- **発火条件**: `ctype == KANJI` かつ「末尾（`i == n - 1` または次のユニットの `ctype != KANJI`）」。
- **狙い**: 現行の `kanji_pos_first` だけでは 3 字以上の漢字連続（「経済産業省」「表示義務化」等）で中間字と末尾字を区別できない。接尾字（的・性・化・者・員・年 等）の音訓や境界判定の手がかりを語彙 **+1 エントリ** で与える。
- **符号化**: ペイロードなし `FeatureType`（`0x02`）。

#### ② `char_s × type_p1` / `char_s × type_n1`（対象文字と前後文字種の結合特徴）
- **発火条件**:
  - `char_s_type_p1`: `i > 0` のとき `(seq[i].cp, seq[i - 1].ctype)`（複合ユニットは先頭コードポイント `cp`）。
  - `char_s_type_n1`: `i + 1 < n` のとき `(seq[i].cp, seq[i + 1].ctype)`。
  - ※語彙節約のため、`ctype == KANJI`（および必要に応じ `JAPANESE_NUMERIC`）の位置に限定する構成も比較する。
- **狙い**: 線形モデル（`LinearSVC`）は `char_s` と `type_n1` の積を表現できない。例えば「挑む」を学習した後に未知の活用形「挑んだ」が来た場合でも、`bi_s_n1=挑ん` ではなく `char_s_type_n1=挑:HIRAGANA` が発火するため、生文字に依存せず訓読み・境界の傾向を学習しやすい。また `w4` で欠落している `char_p1` の代替補助としても機能するか検証する。
- **符号化（`vocab.rs::pack_key` と完全整合）**:
  - `FeatureType` の `char32_t × 2` 枠（`0xA7`, `0xA8`）を使い、`cp[0] = codepoint`、`cp[1] = ctype as u32`（`0x00..=0xFF < 2^21`）とする。
  - これにより `vocab.rs` の `pack_key` / `unpack_key` および `TypeSection` の構造を変更せずに u64 1 個へ単射・順序保存で格納できる。
  - キー文字列形式: `char_s_type_p1=<char>:<CHARTYPE>` / `char_s_type_n1=<char>:<CHARTYPE>`（1 文字 + `:` + 文字種名で一意パース可能）。

> **GBDT カラム数の確認**: `boundary.rs` の `MAX_BOUNDARY_CAT_COLUMNS` は `64`、現行 `w7` は 38 列。上記 3 列を加えても 41 列であり上限内に収まる。

### 2.2 Step 2A：Python 先行アブレーション（`.mbm` フォーマット変更前）
1. `trainer/momo-train/src/momo_train/features.py` に実験フラグ（例: `use_kanji_pos_last`, `use_char_type_cross`）を設け、Python 側のみで以下を比較する：
   - ベースライン（Phase 1 適用済み）
   - `+ kanji_pos_last` のみ
   - `+ char_s_type_n1 / p1`（漢字限定 vs 全文字種）
   - 両方
2. `dev` の `kanji_slot_acc`、`boundary_f1`、`eval_context.tsv`、語彙サイズ増加量を計測し、**実際に改善に寄与した特徴量だけを採用**する（改善しないものは不採用として Rust 側に持ち込まない）。

### 2.3 Step 2B：`.mbm` `0x0C` 化と Python / Rust 同期実装
Step 2A で採用が決まった特徴量について、以下を一貫して更新する（以下は ①② とも採用した場合の作業一覧）：

1. **`momo-train` 特徴生成**:
   - `trainer/momo-train/src/momo_train/features.py`: `F_KANJI_POS_LAST`, `F_CHAR_S_TYPE_P1`, `F_CHAR_S_TYPE_N1` を追加し、`compute_source_features()` で標準出力。
2. **`momo-train` エクスポータ**:
   - `trainer/momo-train/src/momo_train/exporter.py`:
     - `VERSION = 0x0C`（`0x0B` → `0x0C`）
     - `FT` に `KANJI_POS_LAST = 0x02`、`CHAR_S_TYPE_P1 = 0xA7`、`CHAR_S_TYPE_N1 = 0xA8` を追加。
     - `parse_feature_key()` へパース処理を追加。
3. **`momors-core` 特徴定義・生成**:
   - `momors/crates/momors-core/src/feature.rs`: `FeatureType` に `KanjiPosLast = 0x02`、`CharSelfTypePrev1 = 0xA7`、`CharSelfTypeNext1 = 0xA8` を追加し、`from_u8`、`Display`、`FeatureKey::parse_name` を更新。
   - `momors/crates/momors-core/src/featurize.rs`: `compute_source_features()` に同一ロジックを追加。
4. **`momors-core` ローダ・テストデータ**:
   - `momors/crates/momors-core/src/loader.rs`: `VERSION = 12`（`0x0C`）へ更新（`float_loader.rs` は `loader::VERSION` を共有）。※旧 `0x0B` との並行検証期間が必要なら一時的に `11..=12` を許容し、定着後に `12` 固定へ戻す。
   - `momors/testdata/gen_fixture_mbm.py`、`gen_fixture_mbmf.py`、`gen_fixture_mbm_gbdt.py` を更新し、フィクスチャ `.mbm` / `.mbmf` を再生成。
5. **単体テスト・整合テスト**:
   - Python: `trainer/momo-train/tests/test_features.py`、`test_exporter.py` に新特徴量キーの生成・パース・ラウンドトリップテストを追加。
   - Rust: `cargo test` で `feature.rs` / `featurize.rs` / `loader.rs` テストを通過させ、代表文で Python 版と Rust 版の `compute_source_features` 出力キー集合が完全一致することを確認。

---

## Phase 3：最終検証とターゲット確認

1. **全データモデルでの検証**:
   - `dataset/basic_raw.tsv` 全体から Phase 1＋2 の最適設定で `w4` / `w5` / `w7` を再学習・エクスポート。
   - `eval/compare_models.py` で旧モデルからの差分（`lost`: 旧○→新× の有無）を確認。
   - `eval/run_regression.sh`（`small`, `medium`, `large`）をすべてパスさせる。
2. **デプロイ先での動作確認**:
   - **ESP32-P4（`momors-esp32`）**: 採用モデル（`w4` または軽量化 `w5`）が 12MB パーティションに収まり、実機またはメモリ計測で推論遅延・PSRAM 残量に問題がないことを確認。
   - **WASM（`momors-wasm`）**: `task wasm` でモデル同梱ビルドと基本推論が通ることを確認。
