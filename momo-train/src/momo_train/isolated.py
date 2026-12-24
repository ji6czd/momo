"""出現の少ない漢字語を「語の中だけ」で読む学習例（周りを隠した複製）を作る。

読みモデルは 1 文字ずつ、前後 3 字までの手がかりをまとめて学習する。学習データに少ししか
出てこない語では、語そのものではなく、たまたま隣にあった文字が読みの手がかりになりやすく、
学習データにある語でも、別の文脈に出ると読み間違える（例: 「母音」がボオン・ハハオンになる）。

そこで、対象の語の各文字について、周りの文字を隠した（＝語だけを文とみなした）特徴量の
複製を足し、元の例と複製の重みを半分ずつにする。1 文字ぶんの重みの合計は 1 のままなので、
対象の語だけが強く扱われることはない。対象でない文字は複製せず、重みも変えない。

2026-12-25 の比較（学習に使わない 1 割、1,144 文、w7）では、文の完全一致が 60.3% → 62.8% に
なった。隠さずに重みだけ 2 倍にしても 60.5% で、効くのは「隠すこと」。w4 では効果が
見られなかった（50.3% → 50.8%）ので、window=7 だけで使う。
"""

import re
from collections import Counter, defaultdict
from typing import Dict, List, NamedTuple, Set

from .features import (
    F_KANJI_POS_FIRST,
    F_KANJI_RUN,
    LABEL_CONTINUE,
    LABEL_SKIP,
    MORA_SPLIT,
    FeatureDict,
    SourceEntry,
    compute_source_features,
)
from .name_dict import NAME_FLAG_OUT
from .utils import CharType

# 元の例と複製それぞれの重み（合計 1）
ISOLATED_WEIGHT = 0.5

# 語の直後にあっても送り仮名とはみなさない、助詞の先頭のかな
_PARTICLE_HEADS = frozenset("をはがのにでともへやだなかまよ")
_HIRAGANA = re.compile("[ぁ-ん]")
_KATAKANA_READING = re.compile("[ァ-ヺー]+")
# 漢字の並びの長さと位置は、語を切り出すと元の文と変わるので複製には入れない
_KANJI_RUN_PREFIXES = (F_KANJI_RUN, F_KANJI_POS_FIRST)


class IsolatedCopies(NamedTuple):
    """複製の特徴量・読みラベルと、それぞれの元になった学習例の行番号。"""

    features: List[FeatureDict]
    labels: List[str]
    source_rows: List[int]
    words: Set[str]


class _Occurrence(NamedTuple):
    entries: List[SourceEntry]
    labels: List[str]
    rows: List[int]


class IsolatedWordCollector:
    """文を順に受け取って漢字語を数え、最後に対象の語の複製を作る。

    語は、注釈のマスあけ（+S）で区切った漢字の並び（2 字以上）。
    """

    def __init__(self) -> None:
        self._readings: Dict[str, Counter] = defaultdict(Counter)
        self._occurrences: Dict[str, List[_Occurrence]] = defaultdict(list)

    def add_sentence(
        self,
        source_seq: List[SourceEntry],
        raw_labels: List[str],
        read_labels: List[str],
        name_flags: List[str] | None,
        rows: List[int | None],
    ) -> None:
        """1 文を加える。rows は各文字の学習例の行番号（学習しない文字は None）。"""
        n = len(source_seq)
        i = 0
        while i < n:
            if source_seq[i][2] != CharType.KANJI:
                i += 1
                continue
            end = i + 1
            while (
                end < n
                and source_seq[end][2] == CharType.KANJI
                and MORA_SPLIT not in raw_labels[end - 1]
            ):
                end += 1
            self._add_word(
                source_seq, raw_labels, read_labels, name_flags, rows, i, end
            )
            i = end

    def _add_word(
        self, source_seq, raw_labels, read_labels, name_flags, rows, start, end
    ) -> None:
        word = "".join(entry[0] for entry in source_seq[start:end])
        # [...] でまとめたブロックを含む語は、文字と読みが 1 対 1 にならないので使わない
        if len(word) < 2 or len(word) != end - start:
            return
        labels = read_labels[start:end]
        # 読みの種類と出現の数は、複製に使わない例（人名や送り仮名つき）も含めて数える
        self._readings[word]["/".join(labels)] += 1

        if not all(_is_learned_reading(label) for label in labels):
            return
        if name_flags is not None and any(
            flag != NAME_FLAG_OUT for flag in name_flags[start:end]
        ):
            return
        word_rows = rows[start:end]
        if any(row is None for row in word_rows):
            return
        if end < len(source_seq) and MORA_SPLIT not in raw_labels[end - 1]:
            following = source_seq[end][0][:1]
            if _HIRAGANA.match(following) and following not in _PARTICLE_HEADS:
                return  # 送り仮名が続く（語の外の文字が読みを決めうる）
        self._occurrences[word].append(
            _Occurrence(source_seq[start:end], labels, word_rows)
        )

    def build(self, max_count: int, window: int) -> IsolatedCopies:
        """読みが 1 通りで、出現が max_count 回以下の語の複製を作る。"""
        copies = IsolatedCopies([], [], [], set())
        for word, occurrences in self._occurrences.items():
            readings = self._readings[word]
            if len(readings) != 1 or readings.total() > max_count:
                continue
            copies.words.add(word)
            for occ in occurrences:
                features = compute_source_features(
                    occ.entries, window=window, read_labels=occ.labels
                )
                for feat, label, row in zip(features, occ.labels, occ.rows):
                    copies.features.append(_strip_kanji_run(feat))
                    copies.labels.append(label)
                    copies.source_rows.append(row)
        return copies


def _is_learned_reading(label: str) -> bool:
    return label not in (LABEL_SKIP, LABEL_CONTINUE) and bool(
        _KATAKANA_READING.fullmatch(label)
    )


def _strip_kanji_run(feat: FeatureDict) -> FeatureDict:
    return {k: v for k, v in feat.items() if not k.startswith(_KANJI_RUN_PREFIXES)}
