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
task train          # 読みのモデル
task accent:train   # 音声「Momo Koyori」のアクセントのモデル（CPU で5分ほど）
task dist:msi
```

WiX Toolset v3.14、.NET 10 SDK、C++ コンパイラが必要です。モデルがすでにあれば、`task dist:msi` だけで作れます。

インストールのときに、次のものを選べます。読みのモデルは、どれを選んでも入ります。

| 機能（`ADDLOCAL` の名前） | 入るもの |
| --- | --- |
| 点訳ツール（`Tools`） | エディタ、点字変換、`momo` コマンド、点字のフォント。.NET 10 Windows Desktop Runtime が必要 |
| 関連付け（`FileAssociation`） | `.mbr` をエディタで開く設定。点訳ツールと一緒に入れる |
| 音声 Momo Koyori（`Koyori`） | SAPI 5 の音声、`momo-speech` コマンド、アクセントのモデル |
| PATH（`EnvironmentPath`） | `momo` と `momo-speech` をどこからでも呼び出せるようにする設定 |

画面を出さずに音声だけを入れるときは、管理者のコマンドプロンプトで
`msiexec /i Momo-<版>-x64.msi /qn ADDLOCAL=Application,Koyori,EnvironmentPath` を実行します。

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
espflash write-bin 0x400000 braille_basic_medium.mbm  # medium モデル（初回のみ。改版によらず共通）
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
task esp:flash-model  # dataset/braille_basic_medium.mbm を 0x400000 に書き込む（初回のみ）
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

## 読み上げ（momors-speech、試作中）

漢字かな交じり文を読み上げる `momo-speech` を作ります。音声合成には
[Koyori-TTS Nano](https://github.com/yossy79/Koyori-TTS-Nano) を使います。C++ コンパイラが必要です。

```bash
task speech:build   # Koyori-TTS Nano の取得（初回のみ）とビルド
MOMO_DATASET_DIR=dataset momors/target/release/momo-speech --speed 2 -o out.wav "今日はいい天気です。"
```

- モデルは、環境変数 `MOMO_DATASET_DIR` のフォルダー、インストール先の順に探します。別のものを使うときは、
  読みのモデルを `--model-file`、アクセントのモデルを `--accent-file` で指定します。
- `-o` を省略すると、読みと句だけを表示します。
- `--accent` で、アクセントの決め方を選べます（`momo`・`nano`・`phrase`・`flat`）。
- 無音の長さは、場所ごとにミリ秒か `auto`（合成モデルが決める）で指定します。語の間は `--word-pause`、
  読点は `--comma-pause`、文の後は `--sentence-pause` です。ほかの場所は `--help` で確認できます。
- 語の間を 0 より長くすると、語ごとに句が切れ、アクセントも変わります。
- 読み上げの速さは `--speed` で指定します（既定は 1.5 倍）。ミリ秒で指定した無音は、速さを変えても
  同じ長さです。速さに合わせて伸び縮みさせるときは `--fixed-pauses=false` を付けます。
- 取得済みのソースを使うときは、環境変数 `KOYORI_NANO_DIR` で場所を指定してビルドします
  （`cargo build --release -p momors-speech --features koyori`）。版は `Taskfile.yml` の
  `KOYORI_NANO_COMMIT` に合わせてください。
- Koyori-TTS Nano のモデルと声には独自の利用条件（Koyori Model License 2.0、Koyori Voice Terms 1.0）が
  あります。そのためリポジトリには含めていません。ビルドしたものを配布するときに添えるものは
  [NOTICE.md](momors/crates/momors-speech/NOTICE.md) にあります。

### 音声だけの ZIP（Windows）

`momo-speech`・SAPI 5 の音声・モデル・説明書・権利表示をまとめた ZIP を `dist/` に作ります。点訳ツールが要らない人向けです。
`momo-speech` は、展開すればそのまま使えます。SAPI 5 の音声は、`install-voice.cmd` で登録し、`uninstall-voice.cmd` で外します。
説明書の元は [README-windows.txt](momors/crates/momors-speech/README-windows.txt) です。

```bash
task dist:speech
```

### SAPI 5 の音声として使う（Windows）

NVDA など、SAPI 5 に対応した 64 ビットのソフトから「Momo Koyori」という音声で使えます。
読みのモデルは、`momo` コマンドと同じく環境変数 `MOMO_DATASET_DIR` のフォルダーにあるものを使います。
そこに無いか、読み込めないときは、音声と一緒に入れたもの、インストール済みの MOMO（`C:\Program Files\Momo\data`）のものの順に探します。

アクセントのモデル `accent_basic.mba` も同じ場所から探します。無ければ Koyori-TTS Nano の推定で話します。
`task accent:train` で作れます（CPU で5分ほど。[説明](trainer/momo-accent-train/README.md)）。リポジトリには入れていません。

MOMO のインストーラで「音声 Momo Koyori」を選ぶか、上の ZIP の `install-voice.cmd` を実行すると入ります。
インストーラの音声が入っていれば、`install-voice.cmd` は何も変更しません。インストーラなら、この音声で読ませたまま、新しい版に更新できます。
アンインストールするときは声が止まるので、先に読み上げソフトの音声を別のものに切り替えてください。
声が止まってしまったときは、読み上げソフトで別の音声に切り替えてから Momo Koyori に戻すと、声が出るようになります。

開発中のものを試すときは、次のコマンドを使います。

```bash
task sapi:install     # ビルドして入れる（管理者権限の確認が出ます）
task sapi:uninstall   # 外す
```

- 配布用の ZIP と同じものを作り、DLL とモデルを `C:\Program Files\MomoKoyori` に入れます（`task train` と
  `task accent:train` で作ったモデルが要ります）。入れ直した後は、読み上げソフトを起動し直してください。
- 音声の登録は1つだけなので、インストーラの音声が入っていても、開発中のものに切り替わります。
  インストーラの音声に戻すときは、`task sapi:uninstall` のあと、インストーラをもう一度実行して「修復」を選びます。
- 速さ 0（NVDA では 50%）が `momo-speech` の既定（1.5 倍）です。10 で約 4 倍になります。
- モデルは medium です。変えるときは、レジストリの
  `HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\MomoKoyori` にある `ModelFile` を、
  `braille_basic_large.mbm`（large）のように書き換えます。モデルを変えた後は、読み上げソフトを起動し直してください。
- 32 ビットのソフトでは使えません。

## バージョン番号の更新

以下のコマンドでバージョン番号を更新します。

```bash
task version:bump V=0.9.0
```

## さらに

Taskfile.ymlには、他にも便利なタスクが定義されています。例えば、ビルド成果物のクリーンアップや、sdkの作成などがあります。
