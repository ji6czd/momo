#!/usr/bin/env node
// Google の Mecari（WASM）で、文ごとの読みとアクセントを求める。
//
//     node mecari_batch.cjs <実行環境のディレクトリ>
//
// 標準入力は1行1文の JSON 文字列、標準出力は1行1件の JSON。
//
//     "点字を読む" → {"parts":[[0,2,"てんじ",true,0],[2,3,"を",false,0],[3,5,"よむ",true,1]]}
//
// parts は [原文の開始, 終了, 読み, 句の始まりか, 下がる拍]。位置はコードポイント単位で、
// 下がる拍はその部分の中で数える（0 は、その中では下がらない）。休止の読みは "sil" で始まる。
// 解析できなかった文は {"error": "…"} になる。
//
// 実行環境のディレクトリに置くものは README.md にある。
'use strict';

const fs = require('node:fs');
const path = require('node:path');

const MODEL = 'mecari_prons_pitch';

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

function each(vector, visit) {
  try {
    for (let i = 0; i < vector.size(); i++) visit(vector.get(i));
  } finally {
    vector.delete();
  }
}

function partsOf(engine, text) {
  const result = valueOf(engine.analyze(MODEL, text));
  const at = codePointIndex(text);
  const parts = [];
  try {
    each(result.tokens, (token) => {
      const span = [at.get(token.origByteBegin), at.get(token.origByteEnd)];
      each(token.pronParts, (p) => {
        parts.push([...span, p.pronunciation, p.hasAccent && p.phraseStart, p.accentType]);
      });
      token.delete();
    });
  } finally {
    result.delete();
  }
  return parts;
}

async function main() {
  const runtime = path.resolve(process.argv[2]);
  const load = require(path.join(runtime, 'mecari_wasm_wrapper.cjs'));
  const wasm = await load({ print() {}, printErr() {} });
  const engine = new wasm.MecariWebDemoEngine();
  const xz = new wasm.StreamingXzDecompressor();
  const bytes = fs.readFileSync(path.join(runtime, `${MODEL}.bin.xz`));
  for (let i = 0; i < bytes.length; i += 1 << 20) {
    const chunk = bytes.subarray(i, i + (1 << 20));
    const ptr = wasm.AllocBuffer(chunk.length);
    wasm.HEAPU8.set(chunk, ptr);
    assertOk(xz.feedChunkPtr(ptr, chunk.length));
    wasm.FreeBuffer(ptr);
  }
  assertOk(engine.loadModelFromDecompressor(MODEL, xz));
  xz.delete();
  const out = [];
  for (const line of fs.readFileSync(0, 'utf8').split('\n')) {
    if (!line) continue;
    let reply;
    try {
      reply = { parts: partsOf(engine, JSON.parse(line)) };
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
