# momoBraille（NVDA アドオン）

NVDA の点字ディスプレイへの出力を momo で点訳するアドオン。漢字かな交じり文の読みとマスあけを momo（momors_py）で推定し、日本語の点字にする。

- 対象: NVDA 2026.1 以降（64 ビット・Python 3.13）。本家・日本語版のどちらでも動く。
- 点字設定の出力テーブルで「日本語（momo）」か「日本語（momo・無変換）」を選んだときだけ momo で点訳する。ほかの表では NVDA の点訳のまま。

## 点字の書き方

| 出力テーブル | 日本語版 NVDA | 本家 NVDA |
|---|---|---|
| 日本語（momo） | 「コンピューター点字(NABCC)を使用」がオフなら 1 級、オンなら無変換 | 1 級 |
| 日本語（momo・無変換） | 無変換 | 無変換 |

- 1 級: 日本語の行は日本語の点字（1 級）、日本語を含まない行は UEB 1 級（縮約なし）。数字だけの行（`12:30` など）も英語の扱いになる。
- 無変換（momors-braille の `japanese_no_conversion`）: 英数字と記号を 1 文字 1 マスのコンピューター点字（NABCC、8 点）で書く。外字符・数符・大文字符は付けず、日本語を含まない行も UEB にしない。漢字の読みと語の切れ目のマスあけは 1 級と同じ。
- 「コンピューター点字(NABCC)を使用」の実体は NVDA の設定 `expandAtCursor` で、日本語版の kuraji もこの値で NABCC に切り替える。本家ではこれが「カーソル位置の単語をコンピューター点字に展開」で、既定でオンなので、従うと「日本語（momo）」を選んだだけで無変換になってしまう。そのため本家では見ず、代わりに無変換の表を選べるようにした。日本語版かどうかは、日本語版だけが登録する表 `ja-jp-comp6.utb` の有無で見分ける。

## しくみ

NVDA には点訳エンジンを差し替える公開 API が無い。出力の点訳はすべて `louisHelper.translate` を通る（`braille` の `Region.update` から呼ばれる）ので、グローバルプラグインがこの関数を包み、表が `momo-ja.utb` か `momo-ja-no-conversion.utb` のときだけ momo の結果を同じ形（セル・点字→原文・原文→点字・カーソル位置）で返す。

- この 2 つの `.utb` は名目上の liblouis の表。NVDA は表を選ぶと liblouis で表の情報（言語）を読むので、読める正しい表として置いている（中身は `unicode-braille.utb` を読み込むだけ）。
- 原文↔点字の位置は momors_py の `BrailleTranslator.translate_line` が Rust で組み立てる（FFI と同じ規則）。ルーティングキーと選択範囲の表示はこれで動く。
- 1 級と無変換は読みのモデルを共用する。切り替えてもモデルは読み直さない。
- 1 行の結果は 256 行ぶん覚えておく（カーソルを動かすたびに同じ行が点訳し直されるため）。
- momo が点訳できなかった行は、NVDA の言語の既定の表で点訳し、ログに 1 回だけ記録する。

## ファイル

| パス | 中身 |
|---|---|
| `addon/manifest.ini` | アドオンの情報と出力テーブル（「日本語（momo）」「日本語（momo・無変換）」）の登録。版は組み立て時に momors-pyo3 の版で書き換える |
| `addon/brailleTables/momo-ja.utb`・`momo-ja-no-conversion.utb` | 名目上の liblouis の表 |
| `addon/globalPlugins/momoBraille/__init__.py` | `louisHelper.translate` のフック・設定パネル「momo 点訳」・設定値 |
| `addon/globalPlugins/momoBraille/engine.py` | NVDA に依存しない点訳（テストはこれを直接試す） |
| `build_addon.py` | wheel から momors_py を取り出して `build/addon/` を組み、`dist/*.nvda-addon` に固める |
| `bench_engine.py` | 読み込み時間と点訳の速さを測る（診断用） |
| `bench_long_line.py` | 長い 1 行を momo と NVDA の liblouis（漢点字・UEB 2級）で点訳する時間を比べる（診断用） |
| `bench_kuraji.py` | インストール済みの日本語版 NVDA の libkuraji（日本語版の点訳エンジン）と momo の速さを、1 行ずつと長い 1 行で比べる（診断用） |
| `bench_text.py` | ベンチマーク（`bench_*.py`）が点訳させる日本語の文を読む。既定は `dataset/braille_basic_raw.tsv` の第 1 列（原文）で、注釈の印 `{}` `[]` は外す |
| `snapshot_braille.py` | momors_py の点訳結果を書き出す。速さだけを直したとき、前後で結果が同じか比べる（診断用） |
| `tests/` | 組み立て済みの engine と momors_py を試す pytest |

## 組み立てとテスト

```bash
task nvda        # BERT なしの momors_py を作り、nvda/dist/momoBraille-<版>.nvda-addon を作る
task nvda:test   # 組み立てたもの（nvda/build/addon）を試す
task dist:nvda   # 組み立てて dist/ に写す（リリースの CI は windows ジョブでこれと nvda:test を回し、ドラフトリリースに添付する）
uv run --no-project -p 3.13 python -X utf8 nvda/bench_engine.py   # 文は既定で dataset/braille_basic_raw.tsv の原文（--sentences で替えられる）
```

## 設定（NVDA の設定の「momo 点訳」）

- 読みのモデル: 標準（large）／中（medium）。同梱モデルから選ぶ。0.15 まであった小（small）が設定に残っていれば、medium に読み替える。
- カスタム辞書: momo のカスタム辞書（TSV）のパス。空欄なら使わない。

保存するときに読み込んでみて、失敗したら知らせて保存しない。

## 今回やっていないこと

- BERT 読みモード（打鍵のたびに行を点訳し直すので、速さを優先して LR だけにした）。
- 点字の入力（逆変換）。入力テーブルは別に選ぶ。
- 本家 NVDA の、カーソル位置の単語だけをコンピューター点字にする表示（`expandAtCursor`）と、書式（`typeform`）。
- 点字の表に無い文字（絵文字など）は momo の既定どおり空白のマスになる。
- 長い行・段落の上限。NVDA は読みの単位（行か、「段落単位で読む」なら段落）をまるごと点訳させ、本家に長さの上限は無い（ブラウズモードの行だけ 1 行の最大文字数＝既定 100 字で切られる。日本語版の kuraji は 65,536 字で断って liblouis に回すが、実際は MeCab の形態素 1000 個（ふつうの文で約 1,600〜1,700 字）より後ろを黙って落とす）。momo は large で 8,000 字が約 120 ms、65,536 字が約 1.0 秒（読みの推定がほとんど。liblouis の漢点字は 27 ms）で、折り返しのないエディットで長い行を編集すると、打鍵のたびにこの時間がかかる（2026-12-16 測定、`bench_long_line.py`）。braille_basic_raw.tsv の原文 500 行（平均 41 字）を 1 行ずつなら、中央値で kuraji 3.1 ms・momo large 0.7 ms・small 0.3 ms（インストール版 NVDA 2026.3.1jp の libkuraji を同じ文で測った、`bench_kuraji.py`）。
