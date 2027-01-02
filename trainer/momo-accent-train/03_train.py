"""accent_basic_raw.tsv からアクセントのモデルを学ぶ。

    task accent:train

学習に要るのは dataset/ の braille_basic_raw.tsv と accent_basic_raw.tsv だけ。--work に 01_compare.py と同じ
フォルダーを渡すと、JSUT の人手のラベルでも採点する（Koyori などの結果を、比べるために読む）。JSUT は
採点だけに使う。採点は、読みが人手のラベルと全部の手法で一致した文だけで行い、重みは int8 に丸めてから使う。
"""

import argparse
import copy
import hashlib
import importlib
import random
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import accent_lib as lib
import momo_data
import torch
import torch.nn.functional as F
import numpy as np
from accent_model import Net, Sentence, save
from torch import nn

STALE = 0.1  # 使えない文がこの割合を超えたら、学習しない


def is_dev(text: str) -> bool:
    return int(hashlib.md5(text.encode()).hexdigest(), 16) % 10 == 0


def read_rows() -> list[tuple[str, list, dict]]:
    """(原文, 注釈どおりの読み, 句のアクセント)。マスターに無い文と、読みが合わない行は使わない。"""
    accents = momo_data.load_accents()
    annotated = momo_data.load()
    out = []
    missing = wrong = 0
    for text, words in annotated:
        if text not in accents:
            missing += 1
            continue
        number, accent = accents[text]
        try:
            out.append((text, words, momo_data.read_accent(words, accent)))
        except ValueError as e:
            wrong += 1
            print(f"{momo_data.ACCENTS.name} の {number} 行目 {e}")
    print(f"アクセントがまだ無い文 {missing}、注釈と合わない行 {wrong}（どちらも学習に使わない）")
    if missing + wrong > STALE * len(annotated):
        raise SystemExit("使えない文が多すぎます。task accent:draft で下書きを足してください")
    return out


def agreement(data: list, guesses: list) -> float:
    """先生の使える句のうち、切れ目もアクセントも同じものの割合。"""
    same = total = 0
    for (sentence, phrases), guess in zip(data, guesses):
        spans = lib.spans(guess)
        for (start, end), nucleus in phrases.items():
            total += 1
            same += spans.get((start, end)) == (nucleus if nucleus < end - start else 0)
    return same / total


def train(net: Net, data: list, epochs: int, batch: int = 32, rate: float = 2e-3) -> Net:
    """学習中の重みの移動平均を返す。"""
    pad = lambda rows: nn.utils.rnn.pad_sequence(rows, batch_first=True)
    average = copy.deepcopy(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01)
    total = epochs * (len(data) // batch + 1)
    step = 0
    began = time.time()
    for epoch in range(epochs):
        net.train()
        order = random.sample(range(len(data)), len(data))
        batches = []
        for a in range(0, len(order), batch * 20):  # 長さの近い文をまとめる
            part = sorted(order[a : a + batch * 20], key=lambda i: len(data[i][0]))
            batches += [part[b : b + batch] for b in range(0, len(part), batch)]
        random.shuffle(batches)
        losses = 0.0
        for part in batches:
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = rate * min(1, step / 200) * max(0.02, 1 - step / total)
            x, y, use = (pad([data[i][k] for i in part]) for k in range(3))
            chars = x[..., : net.around]
            chars[(torch.rand(chars.shape) < 0.03) & (chars > 0)] = 1  # 知らない字に慣れさせる
            loss = F.binary_cross_entropy_with_logits(net(x), y, reduction="none")
            loss = (loss * use).sum() / use.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
            losses += loss.item()
            keep = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, p in zip(average.parameters(), net.parameters()):
                    a.lerp_(p, 1 - keep)
        print(f"  {epoch + 1} 周 {time.time() - began:.0f} 秒 損失 {losses / len(batches):.4f}", flush=True)
    return average


def score_jsut(work: Path, jsut: Path, guess: Callable[[list], list]) -> None:
    """JSUT の人手のラベルで、Koyori と OpenJTalk と並べて採点する。"""
    compare = importlib.import_module("01_compare")
    gold = compare.load_gold(jsut)
    texts = [t for _, t, _ in gold]
    tested = [  # 行ごとの (行全体, 文の並び)
        (Sentence(text, words), [Sentence(text, part) for _, part in momo_data.utterances(words)])
        for text, words in zip(texts, momo_data.predict(texts))
    ]
    read = lambda name: [
        lib.from_marks(x) for x in (work / f"{name}.txt").read_text("utf-8").splitlines()
    ]
    results = {"Koyori": read("Koyori"), "OpenJTalk": read("OpenJTalk"), "momo": guess(tested)}
    mecari = read("Mecari")
    moras = [lib.moras_of(p) for *_, p in gold]
    common = [
        i for i, m in enumerate(moras)
        if all(lib.moras_of(r[i]) == m for r in (*results.values(), mecari))
    ]
    print(f"JSUT {len(common)} 文")
    table = {n: lib.score([gold[i][2] for i in common], [r[i] for i in common]) for n, r in results.items()}
    for key in table["momo"]:
        print(f"  {key}: " + "、".join(f"{n} {t[key]:.1%}" for n, t in table.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, help="JSUT でも採点するときの、作業用のフォルダー")
    ap.add_argument("--out", type=Path, default=momo_data.ROOT / "dataset/accent_basic.mba")
    ap.add_argument("--min-agreement", type=float, default=0.0, help="先生との一致がこれより低ければ失敗にする")
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=9)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jsut", type=Path, default=Path("D:/ThirdParty/jsut-label"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    learn, dev = [], []
    for text, words, phrases in read_rows():
        for start, part in momo_data.utterances(words):
            sentence = Sentence(text, part)
            end = start + len(sentence.moras)
            here = {(a - start, b - start): n for (a, b), n in phrases.items() if start <= a < end}
            if here:
                (dev if is_dev(text) else learn).append((sentence, here))

    count = Counter(around[len(around) // 2] for s, _ in learn for around in s.chars)
    chars = {c: i for i, c in enumerate(sorted(c for c, n in count.items() if n >= 3), 2)}
    kana = {m: i for i, m in enumerate(sorted({m for s, _ in learn for m in s.moras}), 1)}
    net = Net(len(chars) + 2, len(kana) + 1, args.width, args.layers)
    print(f"学習 {len(learn)} 文、確認用 {len(dev)} 文、重み {sum(p.numel() for p in net.parameters())} 個")
    net = train(net, [(s.encode(chars, kana), *s.labels(p)) for s, p in learn], args.epochs)

    def guess(data: list) -> list:
        """文ごとに点数を出し、行にまとめて句にする。"""
        scores = iter(net.scores([s.encode(chars, kana) for _, parts in data for s in parts]))
        return [line.phrases(np.concatenate([next(scores) for _ in parts])) for line, parts in data]

    known = [(s, [s]) for s, _ in dev]
    before = agreement(dev, guess(known))
    save(net, chars, kana, args.out)
    after = agreement(dev, guess(known))
    print(f"先生との一致（確認用の文） {before:.1%} → int8 に丸めて {after:.1%}")

    # Rust の計算が同じ点数になるか。
    checked = [(t, words) for t, words in momo_data.load(accent=args.out) if is_dev(t)]
    parts = [Sentence(t, part) for t, words in checked for _, part in momo_data.utterances(words)]
    ours = np.concatenate(net.scores([s.encode(chars, kana) for s in parts]))
    theirs = np.array([z for _, words in checked for w in words for z in w.scores])
    gap = np.abs(ours - theirs).max()
    print(f"Rust との点数の差は、いちばん大きくて {gap:.1e}")
    print(f"{args.out}（{args.out.stat().st_size / 1e6:.2f} MB）")
    if args.work:
        score_jsut(args.work, args.jsut, guess)
    if gap > 1e-2 or after < args.min_agreement:
        raise SystemExit("できたモデルが基準に届きません")


if __name__ == "__main__":
    main()
