# Momoビルド手順

## Prerequisites

以下の環境を想定しています。私は可能な限り新しものに更新する方針なので、開発環境はさらに新しいものになっている可能性があります。

### ハードウェア

現在の私の環境です。これよりメモリを搭載した環境を推奨します。

- CPU: Intel Core i9-13900H
- RAM: 32GB
- SSD: 1TB NVMe

### ソフトウェア

以下のソフトウェアが必要です。

- Python 3.13 以上
- uv 0.11.19 以上(Pythonのビルドツール)
- Rust 1.94 以上
- Cargo (Rustのビルドツール)
- Node.js 26.3 以上
- pnpm (Node.jsのパッケージマネージャー)
- C++コンパイラ
- Hugo
- Wix Toolset (Windowsの場合)

C++コンパイラは、Rustのビルドに必要です。Windowsの場合はVisual StudioのC++ビルドツールをインストールしてください。LinuxやmacOSの場合は、GCCやClangなどの一般的なC++コンパイラが必要です。

## ビルド手順

ビルドは主に二つのステップに分かれます。一つは、モデルのトレーニングと、そのモデルを使ったパッケージのビルドです。モデルのトレーニングには３０分程度かかると思います。

プロジェクトルートで以下を実行します。

```bash
task train
```

これでモデルのトレーニングが行われ、datasetディレクトリにモデルが保存されます。トレーニングが完了したら、次のコマンドでパッケージのビルドを行います。

```bash
task
```

それぞれのサブプロジェクトでビルドが行われ、成果物が生成されます。ビルドが成功したら、各サブプロジェクトのREADME.mdを参照して、生成された成果物の使用方法を確認してください。

## Windows用インストーラ

Rust版のWindowsパッケージを作成できます。wingetなどでインストールしてください。

下記のコマンドでWindows用のインストーラを生成できます。

```bash
task dist:msi
```

## ESP32-P4 ファームウェア（momors-esp32）

`momors/crates/momors-esp32` は ESP32-P4（16MB フラッシュ・32MB PSRAM）向けのシリアルコンソール
REPL です。ESP-IDF（std）上で momors-core / momors-braille をそのまま動かします。
設計と計測の記録は `docs/esp32p4-plan.md` を参照してください。

### 動かすだけの場合

ビルド環境は不要です。`espflash`（`cargo install espflash`、または GitHub Releases のバイナリ）だけ
用意し、配布された結合イメージとモデルを書き込みます。

結合イメージはチップの改版ごとに分かれています。先に `espflash board-info` で改版
（`Chip type: esp32p4 (revision v3.2)` のように表示されます）を確かめてください。

| チップの改版 | イメージ |
|---|---|
| v3.1 以上（ESP32-P4X） | `momors-esp32-esp32p4-v3.bin` |
| v1.x | `momors-esp32-esp32p4-v1.bin` |

```bash
espflash write-bin 0x0 momors-esp32-esp32p4-v3.bin    # ブートローダ + パーティション表 + アプリ
espflash write-bin 0x400000 basic_data_7_compact.mbm  # medium モデル（初回のみ。改版によらず共通）
espflash monitor                                      # 115200 bps、1 行入力すると変換結果が返る
```

### ビルドする場合

通常のビルドに加えて次が必要です。

- 日付を固定した Rust nightly と `rust-src`（`rustup toolchain install nightly-2026-10-19 --component rust-src`。
  クレート内の `rust-toolchain.toml` が自動で選択します。日付を固定している理由は同ファイルのコメント参照）
- `cargo install ldproxy espflash`
- libclang（esp-idf-sys の bindgen が使います）。ESP32-P4 は RISC-V なので上流の LLVM で足ります
  （espup の esp-clang は不要）。Windows では LLVM を既定の場所（`C:\Program Files\LLVM`）に入れてください。
  `task esp:build` がビルド中だけ `LIBCLANG_PATH` をそこへ向けます（システムの環境変数は変えません）。
  別の場所に入れた場合は環境変数 `ESP_LIBCLANG_PATH` で指定します
- Python 3、git、CMake、Ninja が PATH にあること（ESP-IDF のビルドに使います）
- 初回ビルド時に ESP-IDF v5.5.5 とツールチェーンが `~/.espressif` に自動取得されます
  （数 GB・時間がかかります。プロキシ環境では git と pip の設定が必要です）

```bash
task esp:build        # ビルド
task esp:flash        # 書き込み
task esp:flash-model  # dataset/basic_data_7_compact.mbm を 0x400000 に書き込む（初回のみ）
task esp:monitor      # シリアルモニタ
task esp:image        # 配布用の結合イメージを dist/ に保存
```

既定は ESP32-P4X（v3.1 以上）向けです。v1.x のチップでは、`esp:build`・`esp:benchbuild`・`esp:flash`・
`esp:image` のそれぞれに `ESP_REV=v1` を付けます（環境変数でも指定できます）。

```bash
task esp:build ESP_REV=v1
task esp:flash ESP_REV=v1
```

注意点:

- **Windows のパス長**: esp-idf-sys は出力ディレクトリが 88 文字を超えるとビルドを拒否します。
  momo のリポジトリパスでは target ディレクトリ（`momors/target`）でも超過するため、**Windows では
  WSL2 のネイティブ Linux ファイルシステム上でビルドしてください**（`subst` や短縮パスは不可）。
  target ディレクトリを変えたいときは環境変数 `ESP_TARGET_DIR` で指定できます。
- **チップ改版**: v3.0 未満と v3.0 以上は RAM の配置などが違い、1 つのバイナリで両方には対応できません
  （ESP-IDF の制約）。共通の設定は `sdkconfig.defaults`、改版ごとの設定は `sdkconfig.defaults.v1` と
  `sdkconfig.defaults.v3` にあり、`ESP_REV` でどちらを重ねるかを選びます。ビルドの出力も
  `p4v1` / `p4v3` に分かれます。改版が合わないファームを書くと、起動直後に
  `Illegal instruction` で panic します。v3.0 のチップは対象外です。
- **シリアルポート**: 省略時は espflash が自動検出します。複数ある場合は `PORT=COM9 task esp:flash`
  のように指定してください。

## バージョン番号の更新

以下のコマンドでバージョン番号を更新します。

```bash
task version:bump V=0.9.0
```

## さらに

Taskfile.ymlには、他にも便利なタスクが定義されています。例えば、ビルド成果物のクリーンアップや、sdkの作成などがあります。
