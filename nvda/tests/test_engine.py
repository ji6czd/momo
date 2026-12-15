"""engine.MomoEngine が louisHelper.translate と同じ形・同じ約束で結果を返すことを確かめる。"""

import momors_py
import pytest
from engine import MODELS, MomoEngine

SAMPLES = [
    "吾輩は猫である",
    "保存 ボタン",
    "NHKラジオを聞く",
    "2026年12月15日（月）",
    "テスト ",
    "  前後に 空白  ",
    "😀テスト",
    "OK",
    "and the",
    "https://example.com/",
    "12:30",
]


def braille(cells: list[int]) -> str:
    return "".join(chr(0x2800 + c) for c in cells)


@pytest.fixture(scope="module")
def engine() -> MomoEngine:
    return MomoEngine(momors_py, "large")


@pytest.mark.parametrize("text", SAMPLES)
def test_shape_matches_louis_helper(engine: MomoEngine, text: str):
    cells, brailleToRaw, rawToBraille, cursor = engine.translate(text, None)
    assert cells, "点字が空"
    assert all(0 <= c < 0x40 for c in cells), "6点のセル"
    assert len(brailleToRaw) == len(cells)
    assert len(rawToBraille) == len(text)
    assert all(0 <= p < len(text) for p in brailleToRaw)
    assert all(0 <= p <= len(cells) for p in rawToBraille)
    assert brailleToRaw == sorted(brailleToRaw), "点字→原文は単調"
    assert rawToBraille == sorted(rawToBraille), "原文→点字は単調"
    assert cursor is None


@pytest.mark.parametrize("text", SAMPLES)
def test_round_trip_positions(engine: MomoEngine, text: str):
    """原文の文字の先頭セルは、その文字（か、点字を生まない文字ならその後ろの文字）に戻る。"""
    _, brailleToRaw, rawToBraille, _ = engine.translate(text)
    for i, cell in enumerate(rawToBraille):
        if cell < len(brailleToRaw):
            assert brailleToRaw[cell] >= i


@pytest.mark.parametrize("text", SAMPLES)
def test_cursor(engine: MomoEngine, text: str):
    cells, _, rawToBraille, _ = engine.translate(text)
    for pos in range(len(text)):
        assert engine.translate(text, pos)[3] == rawToBraille[pos]
    # 行末より後ろは点字の終わり
    assert engine.translate(text, len(text))[3] == len(cells)


def test_japanese(engine: MomoEngine):
    cells, _, _, _ = engine.translate("吾輩は猫である")
    assert braille(cells) == "⠄⠐⠡⠥⠃⠄⠀⠏⠪⠐⠟⠀⠁⠙"


def test_english_line_is_ueb_grade1(engine: MomoEngine):
    """日本語を含まない行は UEB 1級（縮約しない）。2級なら ⠯⠀⠮。"""
    assert braille(engine.translate("and the")[0]) == "⠁⠝⠙⠀⠞⠓⠑"
    assert braille(engine.translate("OK")[0]) == "⠠⠠⠕⠅"


def test_trailing_space_is_kept(engine: MomoEngine):
    """NVDA は行末のカーソル用に空白を足すので、それが点字に残ってカーソルを置けること。"""
    text = "テスト "
    cells, _, rawToBraille, cursor = engine.translate(text, len(text) - 1)
    assert cells[-1] == 0
    assert cursor == rawToBraille[-1] == len(cells) - 1


def test_empty(engine: MomoEngine):
    assert engine.translate("") == ([], [], [], None)
    assert engine.translate("", 0) == ([], [], [], 0)


def test_nul_is_removed_like_louis_helper(engine: MomoEngine):
    """louisHelper.translate と同じく NUL を除いてから点訳する。位置は除いた後の文字列で数える。"""
    assert engine.translate("吾輩\0は猫である") == engine.translate("吾輩は猫である")


def test_astral_char_positions(engine: MomoEngine):
    """BMP 外の文字も Python の str と同じくコードポイント 1 つで数える。"""
    text = "😀テスト"
    cells, brailleToRaw, rawToBraille, _ = engine.translate(text)
    assert len(rawToBraille) == 4
    assert cells[0] == 0, "表に無い文字は空白のマス"
    assert brailleToRaw[rawToBraille[1]] == 1


def test_results_are_fresh_lists(engine: MomoEngine):
    """NVDA は選択範囲の印をセルに書き込むので、覚えている結果を壊さないこと。"""
    first = engine.translate("吾輩は猫である")
    for i in range(len(first[0])):
        first[0][i] |= 0xC0
    assert engine.translate("吾輩は猫である")[0] != first[0]


@pytest.mark.parametrize("model", MODELS)
def test_models(model: str):
    cells, _, _, _ = MomoEngine(momors_py, model).translate("吾輩は猫である")
    assert cells


def test_unknown_model():
    with pytest.raises(ValueError):
        MomoEngine(momors_py, "huge")


def test_reading(engine: MomoEngine):
    assert engine.reading("吾輩は猫である") == "ワガハイワ ネコデ アル"
    assert engine.reading("OK") == "OK"


def test_translate_line_english_none_uses_japanese_table():
    """english=None なら英語の行も日本語の点字（外字符）で書く。"""
    translator = momors_py.BrailleTranslator(english=None)
    line = translator.translate_line("OK", momors_py.Predictor.from_bundled("small"))
    assert line.language == "japanese"
    assert line.has_prediction


def test_braille_translator_rejects_unknown_table():
    with pytest.raises(ValueError):
        momors_py.BrailleTranslator(english="english_ueb_grade9")
