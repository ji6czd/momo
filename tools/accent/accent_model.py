"""アクセントのモデル：拍ごとの手がかりと、小さな畳み込みのネットワーク。

計算は momors-speech の `accent.rs` と同じで、片方だけを変えてはいけない。

1拍ごとに「直後で下がる」「直後が句の切れ目」の2つの点数を出す。平らな句では、最後の拍を
「下がる所」とする（momors-speech の `layout.rs` と同じ約束）。点数は、そのまま `lib.decode()` に渡せる
大きさにそろえてある。
"""

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import accent_lib as lib
from momo_data import BREATH, Word

SPAN = 3  # 原文の前後何字を見るか
KERNEL = 5
PAUSES = ["", "Word", "Dot", "Quote", "Bracket", "Symbol", "Comma", "Sentence", "Question"]
FLAGS = [6, 6, len(PAUSES), 2, 2]  # 読みの中の位置、残り、後の区切り、語の頭、語の終わり
FLAG_SIZES = [6, 6, 8, 2, 2]


# Rust の側は、英数字の幅をそろえてから見る。
WIDTH = {c: c - 0xFEE0 for c in [*range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)]}


def char_type(c: str) -> int:
    if not c:
        return 0
    if "\u3040" <= c <= "\u309f":
        return 1
    if "\u30a0" <= c <= "\u30ff":
        return 2
    if c in "0123456789":
        return 3
    if c.isascii() and c.isalpha():
        return 4
    if c in "々〇" or "\u3400" <= c <= "\u9fff" or c > "\uffff":
        return 5
    return 6


class Sentence:
    """1文の拍と手がかり。`text` は、その文を含む行の全体。momors-speech の `accent.rs` と同じ。"""

    def __init__(self, text: str, words: list[Word]):
        text = text.translate(WIDTH)
        words = [w for w in words if w.moras or w.pause in BREATH]
        self.moras = [m for w in words for m in w.moras]
        sources = [i for w in words for i in w.sources]
        n = len(self.moras)
        self.pause, self.first, self.last = [0] * n, [0] * n, [0] * n
        at = 0
        for w in words:
            if w.moras:
                self.first[at] = 1
                at += len(w.moras)
                self.last[at - 1] = 1
            if at:
                self.pause[at - 1] = max(self.pause[at - 1], PAUSES.index(w.pause))
        # 休止までの拍の数
        ends = [i + 1 for i, p in enumerate(self.pause) if PAUSES[p] in BREATH or i + 1 == n]
        self.runs = [b - a for a, b in zip([0, *ends], ends)]
        self.chars = [
            [text[i + d] if 0 <= i + d < len(text) else "" for d in range(-SPAN, SPAN + 1)]
            for i in sources
        ]
        # 同じ字から出た拍の中で、何拍目か・あと何拍あるか
        self.place, self.rest = [0] * n, [0] * n
        for i in range(1, n):
            if sources[i] == sources[i - 1] and not self.first[i]:
                self.place[i] = min(self.place[i - 1] + 1, 5)
        for i in range(n - 2, -1, -1):
            if sources[i] == sources[i + 1] and not self.first[i + 1]:
                self.rest[i] = min(self.rest[i + 1] + 1, 5)

    def encode(self, chars: dict[str, int], kana: dict[str, int]) -> torch.Tensor:
        rows = [
            [0 if not c else chars.get(c, 1) for c in around]
            + [char_type(c) for c in around]
            + [kana.get(m, 0), *flags]
            for around, m, *flags in zip(
                self.chars, self.moras, self.place, self.rest, self.pause, self.first, self.last
            )
        ]
        return torch.tensor(rows, dtype=torch.int64)

    def labels(self, phrases: dict[tuple[int, int], int]) -> tuple[torch.Tensor, torch.Tensor]:
        """下書きの句 → 正解と、それを学習に使うか。"""
        y, use = np.zeros((2, len(self.moras), 2), np.float32)
        for (start, end), nucleus in phrases.items():
            use[start:end] = 1
            y[end - 1, 1] = 1
            y[start + nucleus - 1 if nucleus else end - 1, 0] = 1
        for i, p in enumerate(self.pause):  # 休止では必ず切るので、学ばない
            if PAUSES[p] in BREATH:
                use[i, 1] = 0
        return torch.from_numpy(y), torch.from_numpy(use)

    def phrases(self, scores: np.ndarray) -> list[lib.Phrase]:
        return lib.decode(self.moras, self.runs, scores[:, 0].tolist(), scores[:, 1].tolist())


class Net(nn.Module):
    def __init__(self, chars: int, kana: int, width: int, layers: int, dropout: float = 0.2):
        super().__init__()
        self.around = 2 * SPAN + 1
        self.char = nn.Embedding(chars, 32)
        self.kind = nn.Embedding(7, 4)
        self.kana = nn.Embedding(kana, 24)
        self.flags = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(FLAGS, FLAG_SIZES))
        self.input = nn.Linear(self.around * 36 + 24 + sum(FLAG_SIZES), width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, KERNEL, padding=KERNEL // 2) for _ in range(layers)
        )
        self.output = nn.Linear(width, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """対数オッズ（下がる、切れ目）。"""
        k = self.around
        real = (x[..., SPAN] > 0).unsqueeze(-1).float()  # 長さをそろえるための詰め物は 0
        around = torch.cat([self.char(x[..., :k]), self.kind(x[..., k : 2 * k])], -1).flatten(2)
        rest = [self.kana(x[..., 2 * k])]
        rest += [flag(x[..., 2 * k + 1 + i]) for i, flag in enumerate(self.flags)]
        h = F.relu(self.input(torch.cat([around, *rest], -1)))
        for norm, conv in zip(self.norms, self.convs):
            h = h + self.dropout(F.relu(conv((norm(h) * real).transpose(1, 2)).transpose(1, 2)))
        return self.output(h)

    @torch.no_grad()
    def scores(self, rows: list[torch.Tensor]) -> list[np.ndarray]:
        """文ごとの点数。`boundaries()` は 1.5 × 下がる ＋ 切れ目 ＋ 1.5 を足すので、それを打ち消す。"""
        self.eval()
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        out: list = [None] * len(rows)
        for a in range(0, len(order), 64):
            part = order[a : a + 64]
            z = self(nn.utils.rnn.pad_sequence([rows[i] for i in part], batch_first=True))
            z = torch.stack([z[..., 0] / 1.5, z[..., 1] - 1.5], -1).numpy()
            for i, row in zip(part, z):
                out[i] = row[: len(rows[i])]
        return out


@torch.no_grad()
def save(net: Net, chars: dict[str, int], kana: dict[str, int], path: Path) -> None:
    """重みを行ごとの倍率で int8 に丸め、`.mba` に書く。`net` の重みも、丸めた値に置き換える。"""
    out = bytearray(b"MOMA\x01")
    size = lambda n: out.extend(struct.pack("<I", n))
    floats = lambda p: out.extend(p.detach().numpy().astype("<f4").tobytes())

    def matrix(p: torch.Tensor) -> None:
        scale = p.flatten(1).abs().amax(1).clamp_min(1e-9) / 127
        rounded = (p.flatten(1) / scale[:, None]).round()
        floats(scale)
        out.extend(rounded.numpy().astype(np.int8).tobytes())
        p.copy_((rounded * scale[:, None]).view_as(p))

    size(net.input.out_features)
    size(len(net.convs))
    size(len(chars))
    for i, c in enumerate(sorted(chars, key=chars.get), 2):
        assert chars[c] == i
        size(ord(c))
    size(len(kana))
    for i, m in enumerate(sorted(kana, key=kana.get), 1):
        assert kana[m] == i
        size(len(m.encode()))
        out.extend(m.encode())
    for table in (net.char, net.kind, net.kana, *net.flags):
        size(table.embedding_dim)
        matrix(table.weight)
    matrix(net.input.weight)
    floats(net.input.bias)
    for norm, conv in zip(net.norms, net.convs):
        floats(norm.weight)
        floats(norm.bias)
        matrix(conv.weight)
        floats(conv.bias)
    matrix(net.output.weight)
    floats(net.output.bias)
    path.write_bytes(out)
