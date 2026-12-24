#!/usr/bin/env node
// google/tenji の WASM で、文ごとの読みと原文との対応を求める。
//
//     node tenji_batch.cjs <実行環境のディレクトリ>
//
// 標準入力は1行1文の JSON 文字列、標準出力は1行1件の JSON。
//
//     "東京の23区" → {"spans":[[0,1,"とー"],[1,2,"きょー"],[2,3,"の"], …]}
//
// spans は [原文の開始, 終了, 読み] で、位置はコードポイント単位。tenji が足した
// マスあけは入れない。変換できなかった文は {"error": "…"} になる。
//
// 11_draft_annotation.py の --tenji から呼ばれる。実行環境のディレクトリには次の5つを置く。
//   tenji_wasm_wrapper.cjs / .wasm   https://google.github.io/tenji/ のもの（.js を .cjs に改名）
//   ja_tenji_whitespace.bin          https://github.com/google/tenji/releases
//   mecari_tenji.bin.xz, mecari_pron_aligner.bin   https://github.com/google/mecari/releases
'use strict';

const fs = require('node:fs');
const path = require('node:path');

const MODELS = [
  ['mecari_tenji.bin.xz', 'loadMecariModelBytesPtr'],
  ['ja_tenji_whitespace.bin', 'loadWhitespaceModelBytesPtr'],
  ['mecari_pron_aligner.bin', 'loadPronAlignerBytesPtr'],
];

function assertOk(status) {
  const message = status.ok ? null : status.message;
  status.delete();
  if (message !== null) throw new Error(message);
}

/** StatusOr の中身を取り出す。エラーなら投げる。 */
function valueOf(statusOr) {
  try {
    if (!statusOr.ok) assertOk(statusOr.status);
    return statusOr.value;
  } finally {
    statusOr.delete();
  }
}

/** UTF-8 のバイト位置 → コードポイント単位の位置。 */
function codePointIndex(text) {
  const index = new Map([[0, 0]]);
  let bytes = 0;
  let count = 0;
  for (const ch of text) {
    bytes += Buffer.byteLength(ch);
    index.set(bytes, ++count);
  }
  return index;
}

function spansOf(engine, text) {
  const result = valueOf(engine.convertJapaneseToTenji(text, true));
  const edits = result.jaToKanaEdits;
  const it = edits.getFineIterator();
  try {
    const kana = Buffer.from(result.spacedKana);
    const at = codePointIndex(text);
    const spans = [];
    while (valueOf(it.next())) {
      if (it.oldLength() === 0) continue; // 足されたマスあけ
      const from = it.sourceIndex();
      const to = it.destinationIndex();
      const span = [at.get(from), at.get(from + it.oldLength())];
      if (span.includes(undefined)) throw new Error('文字の途中で切れた対応');
      spans.push([...span, kana.toString('utf8', to, to + it.newLength())]);
    }
    return spans;
  } finally {
    it.delete();
    edits.delete();
    result.delete();
  }
}

async function main() {
  const runtime = path.resolve(process.argv[2]);
  const load = require(path.join(runtime, 'tenji_wasm_wrapper.cjs'));
  const wasm = await load({ print() {}, printErr() {} });
  const engine = new wasm.TenjiWebDemoEngine();
  for (const [name, method] of MODELS) {
    const bytes = fs.readFileSync(path.join(runtime, name));
    const ptr = wasm.AllocBuffer(bytes.length);
    wasm.HEAPU8.set(bytes, ptr);
    assertOk(engine[method](ptr, bytes.length));
    wasm.FreeBuffer(ptr);
  }
  const out = [];
  for (const line of fs.readFileSync(0, 'utf8').split('\n')) {
    if (!line) continue;
    let reply;
    try {
      reply = { spans: spansOf(engine, JSON.parse(line)) };
    } catch (e) {
      reply = { error: String((e && e.message) || e) };
    }
    out.push(JSON.stringify(reply));
  }
  fs.writeFileSync(1, out.join('\n') + '\n');
}

main().catch((e) => {
  console.error(String((e && e.stack) || e));
  process.exitCode = 1;
});
