"""int8 版の BERT を、VNNI の無い x86-64 の onnxruntime と同じ積和の飽和つきで計算し、
飽和なしの計算と読み・マスあけを比べる（診断用）。

    uv run python -m momo_bert_train.int8_saturation <momo-bert ディレクトリ> 文 [文 ...]

VNNI の無い x86-64（AVX2 / AVX-512 だけの CPU。Cloud Run など）の onnxruntime（MLAS）は、
活性 uint8 × 重み int8 の行列積を VPMADDUBSW → VPMADDWD で計算する。VPMADDUBSW は K 方向に
隣り合う 2 つ（k, k+1）の積の和を int16 に飽和させるので、重みが 8 ビットいっぱいだと結果が
ずれる。VNNI のある CPU（手元の評価）では起きないので、ここで numpy に真似させて確かめる。

MatMulInteger だけを差し替え、2 つずつの積の和を int16 に飽和させてから int32 で足す。
A の零点の補正は MLAS と同じく別に（飽和なしで）引く。onnx.reference で計算するので遅い。
2026-11-29、web-api（Cloud Run）で BERT を選ぶと読みもマスあけも
崩れる件をこれで突き止めた（export_onnx の reduce_range で直した）。
2027-01-01 からの export_onnx は MatMulNBits を使うので、ここで調べられるのはそれより前の
int8 版（MatMulInteger）だけ。
"""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

STATS = {"pairs": 0, "saturated": 0}


class MatMulInteger(OpRun):
    """VPMADDUBSW と同じく、隣り合う 2 つの積の和を int16 に飽和させる MatMulInteger。"""

    def _run(self, A, B, a_zero_point=None, b_zero_point=None):
        a = A.astype(np.int32)
        b = B.astype(np.int32)
        lead, k = a.shape[:-1], a.shape[-1]
        a2 = a.reshape(-1, k)
        n = b.shape[1]
        assert k % 2 == 0
        ae, ao = a2[:, 0::2], a2[:, 1::2]
        be, bo = b[0::2], b[1::2]
        acc = np.zeros((a2.shape[0], n), dtype=np.int64)
        step = 64
        for j in range(0, k // 2, step):
            p = (
                ae[:, j : j + step, None] * be[None, j : j + step]
                + ao[:, j : j + step, None] * bo[None, j : j + step]
            )
            STATS["pairs"] += p.size
            STATS["saturated"] += int(((p > 32767) | (p < -32768)).sum())
            acc += np.clip(p, -32768, 32767).sum(axis=1)
        azp = (
            0 if a_zero_point is None else int(np.asarray(a_zero_point).reshape(-1)[0])
        )
        bzp = (
            np.zeros(n, dtype=np.int64)
            if b_zero_point is None
            else np.broadcast_to(np.asarray(b_zero_point, dtype=np.int64), (n,))
        )
        # (A - azp)(B - bzp) = AB - azp·colsum(B) - rowsum(A)·bzp + K·azp·bzp
        acc -= azp * b.sum(axis=0, dtype=np.int64)[None, :]
        acc -= a2.sum(axis=1, dtype=np.int64)[:, None] * bzp[None, :]
        acc += k * azp * bzp[None, :]
        return (acc.astype(np.int32).reshape(*lead, n),)


class GatherElements(OpRun):
    """onnx.reference の実装は形の扱いに難があるので take_along_axis で置き換える。"""

    def _run(self, data, indices, axis=None):
        axis = 0 if axis is None else axis
        idx = np.where(indices < 0, indices + data.shape[axis], indices)
        return (np.take_along_axis(data, idx, axis=axis),)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    d = Path(sys.argv[1])
    texts = sys.argv[2:]
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    cands = json.loads((d / "cands.json").read_text(encoding="utf-8"))["chars"]
    vocab = {}
    special = {}
    for i, tok in enumerate((d / "vocab.txt").read_text(encoding="utf-8").splitlines()):
        (vocab if len(tok) == 1 else special)[tok] = i

    def tid(c: str) -> int:
        # momors-bert の CharVocab.token_id と同じ（語彙 → NFKC で 1 文字 → [UNK]）
        if c in vocab:
            return vocab[c]
        n = unicodedata.normalize("NFKC", c)
        return vocab.get(n, special["[UNK]"]) if len(n) == 1 else special["[UNK]"]

    model = onnx.load(str(d / "reading_bert.int8.onnx"))
    # onnx.reference の DequantizeLinear は opset 19 から（18 との差は float8 対応だけ）
    for op in model.opset_import:
        if op.domain in ("", "ai.onnx") and op.version < 19:
            op.version = 19
    exact = ReferenceEvaluator(model, new_ops=[GatherElements])
    sat = ReferenceEvaluator(model, new_ops=[GatherElements, MatMulInteger])
    for text in texts:
        ids = np.array(
            [[special["[CLS]"], *map(tid, text), special["[SEP]"]]], dtype=np.int64
        )
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        STATS.update(pairs=0, saturated=0)
        print(text)
        for name, ev in (("飽和なし", exact), ("飽和あり", sat)):
            outputs = ev.run(None, feeds)
            logits = outputs[0]
            bnd = outputs[1] if len(outputs) > 1 else None
            reads = []
            for i, c in enumerate(text):
                if c in cands:
                    allowed = cands[c]
                    best = allowed[int(np.argmax(logits[0, 1 + i, allowed]))]
                    reads.append(f"{c}={labels[best] or '続'}")
            print(f"  {name} 読み: {' '.join(reads)}")
            if bnd is not None:
                spaced = "".join(
                    c + (" " if i + 1 < len(text) and bnd[0, 1 + i] >= 0 else "")
                    for i, c in enumerate(text)
                )
                print(f"  {name} マスあけ: {spaced}")
        print(
            f"  飽和した対: {STATS['saturated']}/{STATS['pairs']}"
            f"（{STATS['saturated'] / max(STATS['pairs'], 1):.4%}）",
            flush=True,
        )


if __name__ == "__main__":
    main()
