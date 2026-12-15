# momoBraille: momo で 1 行を点訳し、NVDA の louisHelper.translate と同じ形で返す。
#
# NVDA のモジュールには依存しない（NVDA の外でテストできるように）。momors_py は
# 呼び出し側が読み込んで渡す。

from functools import lru_cache

MODELS = ("large", "medium", "small")
"""同梱モデルの名前（`Predictor.from_bundled` と同じ）。"""

ENGLISH_TABLE = "english_ueb_grade1"
"""日本語を含まない行の点訳に使う英語のテーブル（UEB 1級・無縮約）。"""

CACHE_SIZE = 256
"""点訳結果を覚えておく行数。カーソルを動かすたびに同じ行が点訳し直されるので、それを省く。"""

_BRAILLE_PATTERNS = 0x2800


def _cell(char: str) -> int:
    """Unicode 点字 1 文字を NVDA のセル（点 1〜8 のビット）にする。点字でなければ空白のマス。"""
    dots = ord(char) - _BRAILLE_PATTERNS
    return dots if 0 <= dots < 0x100 else 0


def _rawToBraille(sourceToBraille: list[list[int]], cellCount: int) -> tuple[int, ...]:
    """原文の各文字 → その文字の先頭セル。

    点字を生まない文字は次の文字の位置（末尾なら `cellCount`）にする。liblouis と同じ考え方で、
    選択範囲の端やカーソルが次のマスに寄る。
    """
    positions = []
    following = cellCount
    for cells in reversed(sourceToBraille):
        if cells:
            following = cells[0]
        positions.append(following)
    positions.reverse()
    return tuple(positions)


class MomoEngine:
    """momo の読み推定と点訳をまとめて、NVDA の点訳の形で返す。

    :param momors: 読み込んだ momors_py モジュール。
    :param model: 同梱モデルの名前（:data:`MODELS`）。
    :param customDict: カスタム辞書（TSV）のパス。空なら使わない。
    """

    def __init__(
        self,
        momors,
        model: str = "large",
        customDict: str = "",
        cacheSize: int = CACHE_SIZE,
    ):
        if model not in MODELS:
            raise ValueError(f"unknown model: {model!r}")
        self.model = model
        self.customDict = customDict
        self._predictor = momors.Predictor.from_bundled(
            model, custom_dict=customDict or None
        )
        self._translator = momors.BrailleTranslator(english=ENGLISH_TABLE)
        self._translateLine = lru_cache(maxsize=cacheSize)(self._translateUncached)

    def _translateUncached(
        self, text: str
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        line = self._translator.translate_line(text, self._predictor)
        cells = tuple(_cell(c) for c in line.braille)
        return (
            cells,
            tuple(line.braille_to_source),
            _rawToBraille(line.source_to_braille, len(cells)),
        )

    def reading(self, text: str) -> str:
        """点訳に使った読み（日本語の行はかな、英語の行は原文そのもの）。"""
        return self._translator.translate_line(
            text.replace("\0", ""), self._predictor
        ).reading

    def translate(
        self,
        inbuf: str,
        cursorPos: int | None = None,
    ) -> tuple[list[int], list[int], list[int], int | None]:
        """1 行を点訳する。戻り値は louisHelper.translate と同じ。

        :return: セル、点字の各位置 → 原文の位置、原文の各位置 → 点字の位置、
                点字でのカーソル位置（``cursorPos`` が ``None`` なら ``None``）。
        """
        # louisHelper.translate と同じく NUL を除いてから点訳する（位置は除いた後の文字列で数える）。
        text = inbuf.replace("\0", "")
        if text:
            cells, brailleToRaw, rawToBraille = self._translateLine(text)
        else:
            cells = brailleToRaw = rawToBraille = ()
        if cursorPos is None:
            brailleCursorPos = None
        elif 0 <= cursorPos < len(rawToBraille):
            brailleCursorPos = rawToBraille[cursorPos]
        else:
            brailleCursorPos = len(cells)
        # NVDA は選択範囲の印をセルに書き込むので、覚えている結果を渡さず毎回新しいリストにする。
        return list(cells), list(brailleToRaw), list(rawToBraille), brailleCursorPos
