"""
trainer.py の単体テスト
  - is_suspicious()
  - process_line_to_tsv()
  - KUTOUTEN 定数
  - train() の read_c / read_tol（読みモデルの C と tol）と far_context（遠い文脈の選び方）
  - train() の boundary_bin_sample（境界モデルの区切りに使う行数）
"""
import io
import json
import zipfile

import joblib
import pytest
from momo_train.bracket import ASIDE_TOKEN, INLINE_CLOSE_TOKEN, INLINE_OPEN_TOKEN, LABEL_CONTEXT_ONLY
from momo_train.features import far_context_excluded
from momo_train.trainer import (
    KUTOUTEN,
    _check_japanese_reading,
    _check_non_ascii_identity,
    _load_sentences,
    _tokenize_bracket_sentences,
    create_data,
    is_suspicious,
    process_line_to_tsv,
    train,
)


# ------------------------------------------------------------------ #
# is_suspicious
# ------------------------------------------------------------------ #
class TestIsSuspicious:
    # 正常ケース（疑わしくない）
    def test_katakana_identity(self):
        assert is_suspicious("ア", "ア") is False

    def test_hiragana_to_katakana(self):
        assert is_suspicious("か", "カ") is False

    def test_hiragana_double_mora(self):
        assert is_suspicious("きゃ", "キャ") is False

    def test_particle_ha_wa(self):
        # 助詞「は」は「ワ」も許可
        assert is_suspicious("は", "ワ") is False
        assert is_suspicious("は", "ハ") is False

    def test_particle_he_e(self):
        # 助詞「へ」は「エ」も許可
        assert is_suspicious("へ", "エ") is False
        assert is_suspicious("へ", "ヘ") is False

    def test_u_to_prolonged(self):
        # 「う」→「ー」（長音変換）は許可
        assert is_suspicious("う", "ー") is False

    def test_reading_with_split_marker(self):
        # +S が含まれていても判定できる
        assert is_suspicious("か", "カ+S") is False

    def test_skip_marker(self):
        # "_" は常にFalse
        assert is_suspicious("！", "_") is False

    def test_empty_raw_space_read(self):
        assert is_suspicious("", " ") is False

    # 異常ケース（疑わしい）
    def test_katakana_mismatch(self):
        assert is_suspicious("ア", "イ") is True

    def test_hiragana_mismatch(self):
        assert is_suspicious("か", "サ") is True


# ------------------------------------------------------------------ #
# process_line_to_tsv
# ------------------------------------------------------------------ #
class TestProcessLineToTsv:
    def test_basic(self):
        # 漢字1文字=1ユニットなのでラベルは「トウ/キョウ」の中区切り形式
        rows = process_line_to_tsv("東京\tトウ/キョウ", 1)
        assert len(rows) == 2
        assert rows[0].startswith("東\t")
        assert rows[1].startswith("京\t")

    def test_no_tab_raises(self):
        with pytest.raises(ValueError, match="タブが見つかりません"):
            process_line_to_tsv("タブなし行", 1)

    def test_multiple_tabs_raises(self):
        with pytest.raises(ValueError, match="タブが複数"):
            process_line_to_tsv("A\tB\tC", 1)

    def test_too_many_labels_raises(self):
        # 読みブロックが原文より多い
        with pytest.raises(ValueError, match="読みラベル過多"):
            process_line_to_tsv("あ\tア/イ", 1)

    def test_too_few_labels_raises(self):
        # 原文が読みより多い
        with pytest.raises(ValueError, match="原文余り"):
            process_line_to_tsv("あい\tア", 1)

    def test_kutouten_is_skipped(self):
        # 句読点（SYMBOL_STOP/PAUSE）はバイパス文字として LABEL_SKIP="_" で格納される
        rows = process_line_to_tsv("東京。\tトウ/キョウ/。", 1)
        kutouten_row = next(r for r in rows if r.startswith("。\t"))
        label = kutouten_row.split("\t")[1]
        assert label == "_"

    def test_space_label_appends_split_marker(self):
        # 読み部分のスペースは直前の行に +S を付ける
        # 「東 京」は「東」「 」「京」の3ユニット、「ToU/ /KyoU」のラベル形式
        rows = process_line_to_tsv("東 京\tトウ/ /キョウ", 1)
        labels = [r.split("\t")[1] for r in rows]
        assert any("+S" in lbl for lbl in labels)

    def test_single_char_row_format(self):
        # 1文字は「原文\t読み\t文字種\t原文位置\t人名フラグ」の5列で返る
        rows = process_line_to_tsv("あ\tア", 1)
        cols = rows[0].split("\t")
        assert cols[0] == "あ"
        assert cols[1] == "ア"
        assert cols[2] == "HIRAGANA"
        assert cols[3] == "0"
        assert cols[4] == "O"

    def test_compound_mora_is_single_row(self):
        # 拗音「きゃ」は1ユニット → LABEL_CONTINUE を使わず1行で格納される
        rows = process_line_to_tsv("きゃく\tキャ/ク", 1)
        assert len(rows) == 2
        assert rows[0].startswith("きゃ\t")
        assert rows[1].startswith("く\t")

    def test_name_marks(self):
        # {…} マークは除去され、人名フラグ列（B/I/O）が付与される
        rows = process_line_to_tsv("{佐藤}さんだ。\tサ/トー/ /サ/ン/ダ/。", 1)
        cells = [r.split("\t") for r in rows]
        assert [c[0] for c in cells] == ["佐", "藤", "さ", "ん", "だ", "。"]
        assert [c[4] for c in cells] == ["B", "I", "O", "O", "O", "O"]
        # 人名と敬称の間には +S（空白）が付く
        assert cells[1][1] == "トー+S"

    def test_name_marks_surname_and_given(self):
        rows = process_line_to_tsv(
            "{佐藤}{太郎}さんだ。\tサ/トー/ /タ/ロー/ /サ/ン/ダ/。", 1
        )
        cells = [r.split("\t") for r in rows]
        assert [c[4] for c in cells] == ["B", "I", "B", "I", "O", "O", "O", "O"]

    def test_unmatched_name_mark_raises(self):
        with pytest.raises(ValueError, match="対応の取れていない"):
            process_line_to_tsv("{佐藤さんだ。\tサ/トー/ /サ/ン/ダ/。", 1)

    @pytest.mark.parametrize(
        ("line", "message"),
        [
            ("３冊\t3/サツ", "原文に全角の数字 '３'"),
            ("3冊\t３/サツ", "読みに全角の数字 '３'"),
            ("三冊\t３/サツ", "読みに全角の数字 '３'"),
            ("Ｑの\tQ/ノ", "原文に全角の英字 'Ｑ'"),
            ("ｑの\tq/ノ", "原文に全角の英字 'ｑ'"),
            ("ｶの\tカ/ノ", "原文に半角のカタカナ 'ｶ'"),
            ("知れ\tｼ/レ", "読みに半角のカタカナ 'ｼ'"),
        ],
    )
    def test_forbidden_width_raises(self, line, message):
        # 英数字は半角、カタカナは全角だけ。行番号を示して止まる
        with pytest.raises(ValueError, match=rf"Line 7\): {message}"):
            process_line_to_tsv(line, 7)

    def test_halfwidth_alnum_and_fullwidth_symbols_are_ok(self, capsys):
        rows = process_line_to_tsv("3冊のQ！？\t3/サツ/ノ/Q/！/？", 1)
        assert "🚨 警告" not in capsys.readouterr().out
        cells = [r.split("\t") for r in rows]
        assert [c[0] for c in cells] == ["3", "冊", "の", "Q", "！", "？"]
        assert cells[0][1] == "3"
        assert cells[0][2] == "NUM"
        assert cells[3][1] == "_"  # ALPHA は素通し（ラベルは LABEL_SKIP）

    def test_ascii_block_gets_char_type_per_char(self):
        # 英字と記号のブロックも、推論側と同じく文字ごとの文字種を付ける。
        # マスあけ（+S）はブロックの最後の文字（ここでは .）に付く
        rows = process_line_to_tsv("Apple Inc.は\tApple Inc./ /ワ", 1)
        cells = [r.split("\t") for r in rows]
        assert [c[0] for c in cells][4:11] == ["e", " ", "I", "n", "c", ".", "は"]
        assert [c[2] for c in cells][4:10] == [
            "ALPHA",
            "SPACE",
            "ALPHA",
            "ALPHA",
            "ALPHA",
            "SYMBOL_STOP",
        ]
        assert cells[9][1] == "_+S"


# ------------------------------------------------------------------ #
# _check_non_ascii_identity
# ------------------------------------------------------------------ #
class TestCheckNonAsciiIdentity:
    WARN = "🚨 警告"

    # 警告されるケース：全角→半角の置換は点字変換側で行う
    def test_fullwidth_symbol_to_halfwidth_warns(self, capsys):
        _check_non_ascii_identity("％", "SYMBOL", "%", 1)
        assert self.WARN in capsys.readouterr().out

    def test_other_char_with_kana_reading_warns(self, capsys):
        # OTHER（丸数字など）はバイパスして点字変換側で処理するため恒等であるべき
        _check_non_ascii_identity("②", "OTHER", "ニ", 1)
        assert self.WARN in capsys.readouterr().out

    # 警告されないケース
    def test_identity_is_ok(self, capsys):
        _check_non_ascii_identity("％", "SYMBOL", "％", 1)
        assert capsys.readouterr().out == ""

    def test_identity_with_split_marker_is_ok(self, capsys):
        _check_non_ascii_identity("％", "SYMBOL", "％+S", 1)
        assert capsys.readouterr().out == ""

    def test_skip_label_is_ok(self, capsys):
        _check_non_ascii_identity("％", "SYMBOL", "_", 1)
        assert capsys.readouterr().out == ""

    def test_ascii_char_is_not_checked(self, capsys):
        # ASCII範囲の文字は対象外（既存の注釈スタイルを許容）
        _check_non_ascii_identity("%", "SYMBOL", "パーセント", 1)
        assert capsys.readouterr().out == ""

    def test_japanese_char_is_not_checked(self, capsys):
        # かな・漢字・漢数字は読みを学習する文字種なので対象外
        _check_non_ascii_identity("東", "KANJI", "トウ", 1)
        _check_non_ascii_identity("三", "JAPANESE_NUMERIC", "ミッ", 1)
        assert capsys.readouterr().out == ""

    def test_process_line_integration(self, capsys):
        # process_line_to_tsv 経由でも警告が出る
        process_line_to_tsv("5％\t5/%", 1)
        assert self.WARN in capsys.readouterr().out


# ------------------------------------------------------------------ #
# _check_japanese_reading
# ------------------------------------------------------------------ #
class TestCheckJapaneseReading:
    WARN = "🚨 警告"

    # 警告されるケース：日本語ユニットの読みに半角の数字以外の文字（スペース・英字）
    def test_halfwidth_alpha_warns(self, capsys):
        _check_japanese_reading("東", "KANJI", "to", 1)
        assert self.WARN in capsys.readouterr().out

    def test_halfwidth_alpha_mixed_with_digit_warns(self, capsys):
        # 数字は許容しても、英字が 1 文字でも混ざれば警告
        _check_japanese_reading("三", "JAPANESE_NUMERIC", "3a", 1)
        assert self.WARN in capsys.readouterr().out

    def test_stray_space_with_split_marker_warns(self, capsys):
        # +S を除去した上で判定する（+S の "S" 自体は警告の対象にしない）
        _check_japanese_reading("尋", "KANJI", " ジン+S", 1)
        assert self.WARN in capsys.readouterr().out

    def test_stray_space_in_label_warns(self, capsys):
        # '/' 抜けでラベルに残った半角スペースも検出する
        _check_japanese_reading("尋", "KANJI", " ジン", 1)
        assert self.WARN in capsys.readouterr().out

    def test_hiragana_stray_space_warns(self, capsys):
        _check_japanese_reading("か", "HIRAGANA", "カ ", 1)
        assert self.WARN in capsys.readouterr().out

    # 警告されないケース
    def test_katakana_reading_is_ok(self, capsys):
        _check_japanese_reading("三", "JAPANESE_NUMERIC", "ミッ", 1)
        _check_japanese_reading("東", "KANJI", "トウ", 1)
        assert capsys.readouterr().out == ""

    def test_halfwidth_digit_reading_is_ok(self, capsys):
        # 漢数字を数字で読む注釈（"三"→"3"）は警告しない
        _check_japanese_reading("三", "JAPANESE_NUMERIC", "3", 1)
        # 位取り文字単独（昇格せず KANJI 扱い）の数字読み
        _check_japanese_reading("十", "KANJI", "10", 1)
        assert capsys.readouterr().out == ""

    def test_halfwidth_digit_with_split_marker_is_ok(self, capsys):
        _check_japanese_reading("三", "JAPANESE_NUMERIC", "3+S", 1)
        assert capsys.readouterr().out == ""

    def test_skip_label_is_ok(self, capsys):
        _check_japanese_reading("〇", "JAPANESE_NUMERIC", "_", 1)
        assert capsys.readouterr().out == ""

    def test_continue_label_is_ok(self, capsys):
        # 手動入力の '---'（読み継続）は正当なラベル
        _check_japanese_reading("日", "KANJI", "---", 1)
        process_line_to_tsv("今日\tキョー/---", 1)
        assert "🚨 警告" not in capsys.readouterr().out

    def test_kanji_numeral_skip_label_is_ok(self, capsys):
        # 位取り文字のスキップ（"二十五"→"2/_/5" の '十'）は警告しない
        rows = process_line_to_tsv("二十五\t2/_/5", 1)
        assert "🚨 警告" not in capsys.readouterr().out
        labels = {r.split("\t")[0]: r.split("\t")[1] for r in rows}
        assert labels == {"二": "2", "十": "_", "五": "5"}

    def test_non_japanese_ctype_is_not_checked(self, capsys):
        # 日本語以外の文字種は対象外（NUMERIC の恒等注釈 "3"→"3" など）
        _check_japanese_reading("3", "NUM", "3", 1)
        _check_japanese_reading("A", "ALPHA", "A", 1)
        assert capsys.readouterr().out == ""

    def test_process_line_integration(self, capsys):
        # process_line_to_tsv 経由でも警告が出る（'/' 抜けで残った半角スペース）
        process_line_to_tsv("尋ねる\t ジン/ネ/ル", 1)
        assert self.WARN in capsys.readouterr().out

    def test_process_line_halfwidth_digit_is_ok(self, capsys):
        # process_line_to_tsv 経由でも、漢数字の半角数字読みは警告しない
        process_line_to_tsv("三個\t3/コ", 1)
        assert self.WARN not in capsys.readouterr().out


# ------------------------------------------------------------------ #
# _load_sentences
# ------------------------------------------------------------------ #
class TestLoadSentences:
    def test_space_source_char_row_is_preserved(self, tmp_path):
        # 原文列が空白文字の行（ASCII連内のスペース）で列がずれないこと。
        # strip() でパースすると先頭列が消え、文字種列に OrigIdx が入る
        # 列ズレが起き、export が不正な特徴量キーで失敗する（回帰テスト）。
        tsv = tmp_path / "data.tsv"
        tsv.write_text(
            "#原文\t読み\t文字種\tOrigIdx\t人名\n"
            "N\t_\tALPHA\t0\tO\n"
            " \t_\tALPHA\t1\tO\n"
            "B\t_\tALPHA\t2\tO\n",
            encoding="utf-8",
        )
        sentences = _load_sentences(str(tsv))
        assert len(sentences) == 1
        rows = sentences[0]
        assert len(rows) == 3
        assert rows[1][0] == " "  # 原文列に空白文字が残る
        assert rows[1][2] == "ALPHA"  # 文字種列がずれていない

    def test_sentence_split_on_blank_line(self, tmp_path):
        tsv = tmp_path / "data.tsv"
        tsv.write_text(
            "あ\tア\tHIRAGANA\t0\tO\n\nい\tイ\tHIRAGANA\t0\tO\n",
            encoding="utf-8",
        )
        sentences = _load_sentences(str(tsv))
        assert len(sentences) == 2


# ------------------------------------------------------------------ #
# create_data（人名辞書の自動生成）
# ------------------------------------------------------------------ #
class TestCreateDataNameDict:
    def test_creates_name_dict(self, tmp_path):
        raw = tmp_path / "braille_basic_raw.tsv"
        raw.write_text(
            "{佐藤}さんだ。\tサ/トー/ /サ/ン/ダ/。\n"
            "{佐藤}{花子}さんだ。\tサ/トー/ /ハナ/コ/ /サ/ン/ダ/。\n",
            encoding="utf-8",
        )
        out = tmp_path / "braille_basic_data.tsv"
        create_data(str(raw), str(out))

        tsv = out.read_text(encoding="utf-8")
        assert tsv.splitlines()[0] == "#原文\t読み\t文字種\tOrigIdx\t人名"
        assert "佐\tサ\tKANJI\t0\tB" in tsv
        assert "藤\tトー+S\tKANJI\t1\tI" in tsv

        dict_path = tmp_path / "person_name_dic.tsv"
        assert dict_path.exists()
        content = dict_path.read_text(encoding="utf-8")
        # 読みは +S 除去済みのユニット別 '/' 区切りで自動抽出される
        assert "佐藤\tサ/トー\t2" in content
        assert "花子\tハナ/コ\t1" in content

    def test_no_marks_no_dict_file(self, tmp_path):
        raw = tmp_path / "braille_basic_raw.tsv"
        raw.write_text("東京だ。\tトー/キョー/ダ/。\n", encoding="utf-8")
        out = tmp_path / "braille_basic_data.tsv"
        create_data(str(raw), str(out))
        assert not (tmp_path / "person_name_dic.tsv").exists()


# ------------------------------------------------------------------ #
# 括弧のトークン化（学習/推論のstrip不一致解消。bracket.py参照）
# ------------------------------------------------------------------ #
class TestTokenizeBracketSentences:
    def test_no_bracket_returns_single_sentence(self):
        rows = process_line_to_tsv("東京だ。\tトー/キョー/ダ/。", 1)
        sentences = _tokenize_bracket_sentences(rows)
        assert len(sentences) == 1
        assert sentences[0] == rows

    def test_inline_bracket_becomes_token_not_removed(self):
        rows = process_line_to_tsv("先「あ」だ。\tセン/「/ア/」/ダ/。", 1)
        sentences = _tokenize_bracket_sentences(rows)
        assert len(sentences) == 1
        chars = [line.split("\t")[0] for line in sentences[0]]
        assert chars == ["先", INLINE_OPEN_TOKEN, "あ", INLINE_CLOSE_TOKEN, "だ", "。"]

    def test_aside_bracket_becomes_separate_sentence(self):
        rows = process_line_to_tsv(
            "東京（首都）です。\tトー/キョー/（/シュ/ト/）/デ/ス/。", 1
        )
        sentences = _tokenize_bracket_sentences(rows)
        assert len(sentences) == 2
        main_chars = [line.split("\t")[0] for line in sentences[0]]
        sub_chars = [line.split("\t")[0] for line in sentences[1]]
        assert main_chars == ["東", "京", ASIDE_TOKEN, "で", "す", "。"]
        assert sub_chars == ["首", "都"]


class TestCreateDataBracketTokenize:
    def test_aside_content_written_as_separate_block(self, tmp_path):
        raw = tmp_path / "braille_basic_raw.tsv"
        raw.write_text(
            "東京（首都）です。\tトー/キョー/（/シュ/ト/）/デ/ス/。\n",
            encoding="utf-8",
        )
        out = tmp_path / "braille_basic_data.tsv"
        create_data(str(raw), str(out))

        sentences = _load_sentences(str(out))
        assert len(sentences) == 2
        assert [row[0] for row in sentences[0]] == ["東", "京", ASIDE_TOKEN, "で", "す", "。"]
        assert [row[0] for row in sentences[1]] == ["首", "都"]
        # プレースホルダ行のラベルはLABEL_CONTEXT_ONLY（学習対象から除外する目印）
        aside_row = [row for row in sentences[0] if row[0] == ASIDE_TOKEN][0]
        assert aside_row[1] == LABEL_CONTEXT_ONLY
        # 括弧の実文字そのものは出力TSVに残らない（token化されている）
        tsv = out.read_text(encoding="utf-8")
        assert "（\t" not in tsv
        assert "）\t" not in tsv


# ------------------------------------------------------------------ #
# KUTOUTEN 定数
# ------------------------------------------------------------------ #
class TestKutouten:
    def test_is_frozenset(self):
        assert isinstance(KUTOUTEN, frozenset)

    def test_contains_japanese_punctuation(self):
        assert "。" in KUTOUTEN
        assert "、" in KUTOUTEN
        assert "？" in KUTOUTEN
        assert "！" in KUTOUTEN

    def test_contains_ascii_punctuation(self):
        assert "." in KUTOUTEN
        assert "," in KUTOUTEN


# ------------------------------------------------------------------ #
# train(read_c=..., read_tol=..., far_context=..., boundary_bin_sample=...)
# ------------------------------------------------------------------ #
_TINY_RAW = (
    "東京へ行く。\tトー/キョー/エ/ /イ/ク/。",
    "学校へ行った。\tガッ/コー/エ/ /イ/ッ/タ/。",
    "京都で会う。\tキョー/ト/デ/ /ア/ウ/。",
    "大学で学ぶ。\tダイ/ガク/デ/ /マナ/ブ/。",
    "二人三人と来た。\tフタ/リ/ /3/ニン/ト/ /キ/タ/。",
)


def _train_tiny(tmp_path, window, model_file=None, **kw):
    """小さな学習データで学習し、(version_info, bundle) を返す。"""
    raw = tmp_path / "braille_basic_raw.tsv"
    raw.write_text("\n".join(_TINY_RAW) + "\n", encoding="utf-8")
    data = tmp_path / "braille_basic_data.tsv"
    create_data(str(raw), str(data))
    train(
        tsvdata=str(data),
        model_file=model_file,
        window=window,
        n_jobs=1,
        boundary_n_estimators=2,
        boundary_num_leaves=4,
        **kw,
    )
    base = model_file or str(tmp_path / f"braille_basic_data_{window}")
    with zipfile.ZipFile(base + ".zip") as zf:
        info = json.loads(zf.read("version_info.json"))
        bundle = joblib.load(io.BytesIO(zf.read(info["model_bundle"])))
    return info, bundle


def test_model_file_is_used_as_is(tmp_path):
    """--model の名前には、窓の番号を付けない。"""
    _train_tiny(tmp_path, 7, model_file=str(tmp_path / "braille_basic_large"))
    made = {p.name for p in tmp_path.glob("braille_basic_*") if p.suffix != ".tsv"}
    assert made == {f"braille_basic_large{e}" for e in (".zip", ".mbm", ".mbmf")}


class TestTrainReadC:
    def test_read_c_is_recorded(self, tmp_path):
        info, _ = _train_tiny(tmp_path, 4, read_c=0.25)
        assert info["read_c"] == 0.25

    def test_window_default_when_omitted(self, tmp_path):
        # window=4 の既定は C=0.1
        info, _ = _train_tiny(tmp_path, 4)
        assert info["read_c"] == 0.1

    @pytest.mark.parametrize("read_c", [0.0, -1.0])
    def test_non_positive_read_c_raises(self, tmp_path, read_c):
        with pytest.raises(ValueError, match="read_c"):
            train(tsvdata=str(tmp_path / "none.tsv"), model_file=None, read_c=read_c)


class TestTrainReadTol:
    def test_read_tol_is_recorded(self, tmp_path):
        info, _ = _train_tiny(tmp_path, 4, read_tol=1e-3)
        assert info["read_tol"] == 1e-3
        # C は窓の既定のまま
        assert info["read_c"] == 0.1

    @pytest.mark.parametrize("window, tol", [(4, 1e-4), (5, 1e-4), (7, 1e-4)])
    def test_window_default_when_omitted(self, tmp_path, window, tol):
        info, _ = _train_tiny(tmp_path, window)
        assert info["read_tol"] == tol

    @pytest.mark.parametrize("read_tol", [0.0, -1e-3])
    def test_non_positive_read_tol_raises(self, tmp_path, read_tol):
        with pytest.raises(ValueError, match="read_tol"):
            train(
                tsvdata=str(tmp_path / "none.tsv"), model_file=None, read_tol=read_tol
            )


class TestTrainBoundaryBinSample:
    def test_all_rows_when_omitted(self, tmp_path):
        info, _ = _train_tiny(tmp_path, 4)
        lines = (tmp_path / "braille_basic_data.tsv").read_text(encoding="utf-8").splitlines()
        n_rows = sum(1 for ln in lines if ln.strip() and not ln.startswith("#"))
        assert info["boundary_bin_sample"] == n_rows

    def test_given_value_is_recorded(self, tmp_path):
        info, _ = _train_tiny(tmp_path, 4, boundary_bin_sample=10)
        assert info["boundary_bin_sample"] == 10

    @pytest.mark.parametrize("bin_sample", [0, -1])
    def test_non_positive_raises(self, tmp_path, bin_sample):
        with pytest.raises(ValueError, match="boundary_bin_sample"):
            train(
                tsvdata=str(tmp_path / "none.tsv"),
                model_file=None,
                boundary_bin_sample=bin_sample,
            )


class TestTrainFarContext:
    def _weighted_keys(self, bundle):
        nz = bundle.coef_read_sparse.tocsc().getnnz(axis=0)
        return {k for k, i in bundle.vectorizer_read.vocabulary_.items() if nz[i] > 0}

    def test_kanji_keeps_only_all_kanji_far_features(self, tmp_path):
        info, bundle = _train_tiny(tmp_path, 7, far_context="kanji")
        assert info["far_context"] == "kanji"
        weighted = self._weighted_keys(bundle)
        # 外した族・値には読みの重みが無い
        assert not any(far_context_excluded(k, "kanji") for k in weighted)
        # 漢字だけの遠い組（二 から見た 3 字先 人・2 字組 三人）は残る
        assert "char_n3=人" in weighted
        assert "bi_n2_n3=三人" in weighted
        # 語彙そのものは残す（境界 GBDT のキーは読み語彙の部分集合が前提）
        assert "type_n3=HIRAGANA" in bundle.vectorizer_read.vocabulary_

    def test_all_is_default_and_keeps_far_features(self, tmp_path):
        info, bundle = _train_tiny(tmp_path, 7)
        assert info["far_context"] == "all"
        weighted = self._weighted_keys(bundle)
        assert any(far_context_excluded(k, "kanji") for k in weighted)

    def test_kanji_requires_window_7(self, tmp_path):
        with pytest.raises(ValueError, match="window=7"):
            train(
                tsvdata=str(tmp_path / "none.tsv"),
                model_file=None,
                window=5,
                far_context="kanji",
            )

    def test_unknown_mode_raises(self, tmp_path):
        with pytest.raises(ValueError, match="far_context"):
            train(tsvdata=str(tmp_path / "none.tsv"), model_file=None, far_context="kana")
