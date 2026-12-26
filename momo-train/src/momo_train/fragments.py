"""マスあけで区切った一片を、それだけの短い入力として読む学習例を作る。

学習データは 1 行がほぼ 1 文なので、読みモデルは前後に文字がある入力ばかりを見て育つ。
そのため、1 語や「漢字 1 字＋助詞」だけの短い入力では、学習データにある言い回しでも読みを
外しやすい（例: 「日の」がニチノ、「方が」がカタガになる）。スクリーンリーダーでは、
こうした短い入力がよく来る。

そこで、文を注釈のマスあけ（+S）・空白・句読点・括弧で区切り、できた一片だけを文とみなした
特徴量を、軽い重みで読みモデルの学習に足す。隠すのは一片の外の文字だけで、一片の中の
送り仮名・助詞・数字は元のまま。同じ一片は 1 件にまとめ、出てきた回数を重みに掛ける。

2026-12-26 の比較（学習に使わない 1 割、1,456 文、w7、重み 0.25）では、漢字の読みの誤りが
799 → 730 字、学習データにある一片だけを入力したときの誤りが 48 → 2 件に減った。
"""

from collections import Counter
from typing import Dict, List, NamedTuple, Tuple

from .features import (
    LABEL_CONTEXT_ONLY,
    MORA_SPLIT,
    FeatureDict,
    SourceEntry,
    compute_source_features,
)
from .name_dict import compute_name_flags
from .utils import CharType

# 一片の切れ目にする句読点と括弧（一片には含めない）
_BREAK_CHARS = frozenset("。、，．「」『』（）()！？!?")

# (文字, 文字種, 読みラベル) の並び
_Fragment = Tuple[Tuple[str, str, str], ...]


class FragmentExamples(NamedTuple):
    """一片の学習例。counts は、その行の一片が学習データに出てきた回数。"""

    features: List[FeatureDict]
    labels: List[str]
    counts: List[int]


class FragmentCollector:
    """文を順に受け取って一片を数え、最後に学習例を作る。"""

    def __init__(self) -> None:
        self._counts: Counter[_Fragment] = Counter()

    def __len__(self) -> int:
        """一片の種類の数。"""
        return len(self._counts)

    def total(self) -> int:
        """一片が出てきた回数の合計。"""
        return self._counts.total()

    def add_sentence(
        self,
        source_seq: List[SourceEntry],
        raw_labels: List[str],
        read_labels: List[str],
    ) -> None:
        """1 文を加える。raw_labels は +S つき、read_labels は +S を除いた読みラベル。"""
        current: List[Tuple[str, str, str]] = []
        for (char, _, char_type), raw, label in zip(
            source_seq, raw_labels, read_labels
        ):
            if char in _BREAK_CHARS or char_type == CharType.SPACE:
                self._add_fragment(current, len(source_seq))
                current = []
                continue
            current.append((char, char_type, label))
            if MORA_SPLIT in raw:
                self._add_fragment(current, len(source_seq))
                current = []
        self._add_fragment(current, len(source_seq))

    def _add_fragment(
        self, fragment: List[Tuple[str, str, str]], sentence_len: int
    ) -> None:
        # 文全体と同じ一片は、元の学習例と同じものなので足さない
        if not fragment or len(fragment) == sentence_len:
            return
        # 読みを学習させない行（括弧の圧縮トークン）を含む一片は使わない
        if any(label == LABEL_CONTEXT_ONLY for _, _, label in fragment):
            return
        self._counts[tuple(fragment)] += 1

    def build(self, window: int, name_index: Dict) -> FragmentExamples:
        """集めた一片の学習例を作る。人名のフラグも、一片だけを入力したときのものにする。"""
        examples = FragmentExamples([], [], [])
        for fragment, count in self._counts.items():
            source_seq: List[SourceEntry] = [
                (char, i, char_type) for i, (char, char_type, _) in enumerate(fragment)
            ]
            labels = [label for _, _, label in fragment]
            name_flags = (
                compute_name_flags(source_seq, name_index) if name_index else None
            )
            examples.features.extend(
                compute_source_features(
                    source_seq,
                    window=window,
                    name_flags=name_flags,
                    read_labels=labels,
                )
            )
            examples.labels.extend(labels)
            examples.counts.extend([count] * len(fragment))
        return examples
