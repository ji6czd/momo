"""
exporter.py の単体テスト
  - parse_feature_key()（人名フラグ系）
  - export()（人名辞書テーブルの書き出し）
"""

import io
import json
import struct
import zipfile

import joblib
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier

from momo_train.exporter import (
    FT,
    char32_count,
    chartype_count,
    export,
    export_float,
    is_uint8_payload,
    parse_feature_key,
    resolve_read_feature_keys,
)
from momo_train.bundle import LRModelBundle


# ------------------------------------------------------------------ #
# parse_feature_key（人名フラグ系）
# ------------------------------------------------------------------ #
class TestParseNameFlagKeys:
    def test_name_s(self):
        assert parse_feature_key("name_s=B") == (FT.NAME_FLAG_SELF, [], [], 1)
        assert parse_feature_key("name_s=I") == (FT.NAME_FLAG_SELF, [], [], 2)

    def test_name_p1(self):
        assert parse_feature_key("name_p1=B") == (FT.NAME_FLAG_PREV1, [], [], 1)
        assert parse_feature_key("name_p1=I") == (FT.NAME_FLAG_PREV1, [], [], 2)

    def test_name_n1(self):
        assert parse_feature_key("name_n1=B") == (FT.NAME_FLAG_NEXT1, [], [], 1)
        assert parse_feature_key("name_n1=I") == (FT.NAME_FLAG_NEXT1, [], [], 2)

    def test_unknown_key_raises(self):
        with pytest.raises(ValueError, match="未知の特徴量キー"):
            parse_feature_key("name_s=X")


# ------------------------------------------------------------------ #
# parse_feature_key / resolve_read_feature_keys（確定済みの前方読み系）
# ------------------------------------------------------------------ #
class TestReadPrevKeys:
    def test_resolved_form_parses_to_class_index(self):
        assert parse_feature_key("read_p1=#0") == (FT.READ_PREV1, [], [0], None)
        assert parse_feature_key("read_p2=#12") == (FT.READ_PREV2, [], [12], None)
        assert parse_feature_key("read_p3=#1587") == (FT.READ_PREV3, [], [1587], None)

    def test_read_prev_is_char32x1_payload(self):
        for ft in (FT.READ_PREV1, FT.READ_PREV2, FT.READ_PREV3):
            assert char32_count(ft) == 1
            assert chartype_count(ft) == 0
            assert not is_uint8_payload(ft)
        # char_n3 (0x96) の直後に並ぶ（語彙セクションの昇順）。
        assert FT.CHAR_NEXT3 < FT.READ_PREV1 < FT.READ_PREV2 < FT.READ_PREV3 < 0xA0

    def test_raw_label_form_raises(self):
        with pytest.raises(ValueError, match="未知の特徴量キー"):
            parse_feature_key("read_p1=オトトイ")

    def test_resolve_rewrites_labels_to_indices(self):
        vocab = {"bias": 0, "read_p1=トー": 1, "read_p2=サ": 2, "char_s=藤": 3}
        out = resolve_read_feature_keys(vocab, ["サ", "トー"])
        assert out == {"bias": 0, "read_p1=#1": 1, "read_p2=#0": 2, "char_s=藤": 3}

    def test_resolve_unknown_label_raises(self):
        with pytest.raises(ValueError, match="読みクラスにありません"):
            resolve_read_feature_keys({"read_p1=ナシ": 0}, ["サ", "トー"])


# ------------------------------------------------------------------ #
# export（人名辞書テーブル）
# ------------------------------------------------------------------ #
def _make_model_zip(
    tmp_path, name_dict_text=None, single_char_dict_text="漢\tカン\tゲン\n"
):
    """人名フラグ特徴量を含む最小のモデルZIPを組み立てる。"""
    feats = [
        {"bias": 1.0, "char_s=佐": 1.0, "name_s=B": 1.0, "name_n1=I": 1.0},
        {
            "bias": 1.0,
            "char_s=藤": 1.0,
            "name_s=I": 1.0,
            "name_p1=B": 1.0,
            "read_p1=サ": 1.0,
        },
    ]
    vect = DictVectorizer(sparse=True)
    X = vect.fit_transform(feats)
    X.indices = X.indices.astype(np.int32, copy=False)
    X.indptr = X.indptr.astype(np.int32, copy=False)
    n_feat = len(vect.vocabulary_)

    coef = csr_matrix(np.array([[0.5] * n_feat, [-0.25] * n_feat], dtype=np.float32))
    boundary = SGDClassifier(loss="modified_huber", max_iter=10)
    boundary.fit(X, ["0", "1"])

    bundle = LRModelBundle(
        vectorizer_read=vect,
        coef_read_sparse=coef,
        intercept_read=np.zeros(2, dtype=np.float32),
        read_classes=np.array(["サ", "トー"]),
        vectorizer_boundary=vect,
        model_boundary=boundary,
        version_info={},
    )
    buf = io.BytesIO()
    joblib.dump(bundle, buf)

    zip_path = tmp_path / "model.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("model_bundle.pkl", buf.getvalue())
        zf.writestr(
            "version_info.json", json.dumps({"model_bundle": "model_bundle.pkl"})
        )
        if name_dict_text is not None:
            zf.writestr("person_name_dic.tsv", name_dict_text)
        if single_char_dict_text is not None:
            zf.writestr("single_character_dic.tsv", single_char_dict_text)
    return zip_path


def _expected_single_char_section() -> bytes:
    """フィクスチャの単一文字辞書（漢→カン,ゲン）に対応するテーブルバイト列。"""
    expected = bytearray(struct.pack("<I", 1))
    encoded = "漢".encode("utf-8")
    expected.append(len(encoded))
    expected += encoded
    expected.append(2)  # n_readings
    for reading in ["カン", "ゲン"]:
        r_enc = reading.encode("utf-8")
        expected.append(len(r_enc))
        expected += r_enc
    return bytes(expected)


class TestExportNameDict:
    def test_with_name_dict(self, tmp_path):
        zip_path = _make_model_zip(
            tmp_path,
            "# コメント\n#表層形\t読み\t出現回数\n佐藤\tサ/トー\t2\n太郎\t1\n",
        )
        out = tmp_path / "model.mbm"
        export(str(zip_path), str(out))

        data = out.read_bytes()
        assert data[:4] == b"MOMO"
        assert data[4] == 0x0B  # version

        # 人名辞書テーブル（表層形 + ユニット別読み）+ 末尾に単一文字辞書テーブル
        expected = bytearray(struct.pack("<I", 2))
        # 佐藤: 読みあり（サ, トー）
        encoded = "佐藤".encode("utf-8")
        expected.append(len(encoded))
        expected += encoded
        expected.append(2)  # n_readings
        for reading in ["サ", "トー"]:
            r_enc = reading.encode("utf-8")
            expected.append(len(r_enc))
            expected += r_enc
        # 太郎: 旧形式（出現回数のみ）→ 読みなし
        encoded = "太郎".encode("utf-8")
        expected.append(len(encoded))
        expected += encoded
        expected.append(0)  # n_readings = 0
        expected += _expected_single_char_section()
        assert data.endswith(bytes(expected))

    def test_without_name_dict(self, tmp_path):
        zip_path = _make_model_zip(tmp_path, None)
        out = tmp_path / "model.mbm"
        export(str(zip_path), str(out))

        data = out.read_bytes()
        assert data[4] == 0x0B
        # 辞書なしモデルは n_names = 0、続けて単一文字辞書テーブル
        assert data.endswith(struct.pack("<I", 0) + _expected_single_char_section())


# ------------------------------------------------------------------ #
# export_float（.mbmf: 量子化前 float32 サイドカー）
# ------------------------------------------------------------------ #
def _skip_vocab(buf: bytes, offset: int, n_features: int, has_cat: bool = False) -> int:
    """統合語彙テーブル（version 0x09）を読み飛ばして直後のオフセットを返す。

    n_sections(u32) + セクションヘッダ 16B × n_sections + 詰めたキー 8B × n_features。
    `has_cat` は 0x08 までの互換のために引数に残してあるが、0x09 では
    レイアウトが同じなので使わない（列はセクションヘッダが持つ）。
    """
    del has_cat
    (n_sections,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    total = 0
    for i in range(n_sections):
        (count,) = struct.unpack_from("<I", buf, offset + 16 * i + 4)
        total += count
    offset += 16 * n_sections
    assert total == n_features, (
        f"セクションの件数合計 {total} != n_features {n_features}"
    )
    return offset + 8 * n_features


def _skip_labels(buf: bytes, offset: int, n_classes: int) -> int:
    """読みラベルテーブルを読み飛ばして直後のオフセットを返す。"""
    for _ in range(n_classes):
        length = buf[offset]
        offset += 1 + length
    return offset


def _read_csc_weights(buf: bytes, offset: int, n_features: int, value_fmt: str):
    """読みモデル重み（CSC）を読む。`.mbm` / `.mbmf` で疎構造は同一、値の型だけが違う。

    `value_fmt` は struct の書式（`.mbm` は "b" = int8、`.mbmf` は "f" = float32）。
    戻り値: (colptr, rowind, data, next_offset)
    """
    (n_nonzero,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    # version 0x09: 列長 (u16) を読んで前置和し、従来の colptr を作る。
    col_len = struct.unpack_from(f"<{n_features}H", buf, offset)
    offset += 2 * n_features
    colptr = [0]
    for n in col_len:
        colptr.append(colptr[-1] + n)
    colptr = tuple(colptr)
    rowind = struct.unpack_from(f"<{n_nonzero}H", buf, offset)
    offset += 2 * n_nonzero
    data = struct.unpack_from(f"<{n_nonzero}{value_fmt}", buf, offset)
    offset += struct.calcsize(f"<{n_nonzero}{value_fmt}")
    return colptr, rowind, data, offset


class TestExportFloat:
    def test_header_magic_and_version(self, tmp_path):
        zip_path = _make_model_zip(tmp_path, None)
        out = tmp_path / "model.mbmf"
        export_float(str(zip_path), str(out))

        data = out.read_bytes()
        assert data[:4] == b"MBMF"
        assert data[4] == 0x0B  # version（.mbm と共有。区別は magic だけで行う）

    def test_read_weights_are_plain_float32(self, tmp_path):
        zip_path = _make_model_zip(tmp_path, None)
        out = tmp_path / "model.mbmf"
        # バイト列を直接読むので固定幅レイアウトで書く
        export_float(str(zip_path), str(out), compact=False)

        data = out.read_bytes()
        n_classes, n_features = struct.unpack_from("<II", data, 8)

        offset = _skip_vocab(data, 16, n_features)
        offset = _skip_labels(data, offset, n_classes)

        colptr, rowind, read_data, _ = _read_csc_weights(data, offset, n_features, "f")

        # _make_model_zip の coef は全要素が非ゼロ（0.5 / -0.25 の密行列）
        assert len(read_data) == n_classes * n_features
        assert colptr[-1] == n_classes * n_features
        # CSC なので値は列順に並ぶ。値はクラス (行) で決まるので rowind で引く。
        expected = {0: 0.5, 1: -0.25}
        for row, v in zip(rowind, read_data):
            assert abs(v - expected[row]) < 1e-6

    def test_matches_quantized_export_within_tolerance(self, tmp_path):
        """.mbm（量子化）と .mbmf（非量子化）が同じ .zip から生成されたとき、
        int8 * scale ≈ float32 の関係が読みモデル・境界モデル双方で成り立つこと。"""
        zip_path = _make_model_zip(tmp_path, None)
        mbm_path = tmp_path / "model.mbm"
        mbmf_path = tmp_path / "model.mbmf"
        # バイト列を直接読むので固定幅レイアウトで書く
        export(str(zip_path), str(mbm_path), compact=False)
        export_float(str(zip_path), str(mbmf_path), compact=False)

        mbm = mbm_path.read_bytes()
        mbmf = mbmf_path.read_bytes()

        n_classes, n_features = struct.unpack_from("<II", mbmf, 8)
        assert struct.unpack_from("<II", mbm, 8) == (n_classes, n_features)

        # --- .mbmf: 読みモデル重み + 境界モデル重み ---
        off_f = _skip_vocab(mbmf, 16, n_features)
        off_f = _skip_labels(mbmf, off_f, n_classes)
        _, rowind_f, read_data_f, off_f = _read_csc_weights(
            mbmf, off_f, n_features, "f"
        )
        off_f += 4 * n_classes  # intercept_read
        boundary_data_f = struct.unpack_from(f"<{n_features}f", mbmf, off_f)

        # --- .mbm: 読みモデル重み（量子化）+ 境界モデル重み（量子化）---
        off_q = _skip_vocab(mbm, 16, n_features)
        off_q = _skip_labels(mbm, off_q, n_classes)
        scales_r = struct.unpack_from(f"<{n_classes}f", mbm, off_q)
        off_q += 4 * n_classes
        _, rowind_q, data_q, off_q = _read_csc_weights(mbm, off_q, n_features, "b")
        off_q += 4 * n_classes  # intercept_read
        (scale_b,) = struct.unpack_from("<f", mbm, off_q)
        off_q += 4
        boundary_data_q = struct.unpack_from(f"<{n_features}b", mbm, off_q)

        # 疎構造は量子化の有無に関係なく同一のはず
        assert rowind_f == rowind_q

        # 量子化 scale はクラス (行) ごとなので、CSC では rowind から引く
        for j, row in enumerate(rowind_q):
            dequantized = data_q[j] * scales_r[row]
            assert abs(dequantized - read_data_f[j]) < abs(scales_r[row]) + 1e-6

        for q, f in zip(boundary_data_q, boundary_data_f):
            dequantized = q * scale_b
            assert abs(dequantized - f) < abs(scale_b) + 1e-6


# ------------------------------------------------------------------ #
# 統合語彙テーブル（version 0x08）: キー順ソート・feature_id明示・
# カテゴリカルの埋め込みと cat⊆読み 強制
# ------------------------------------------------------------------ #
from momo_train.exporter import (  # noqa: E402
    NO_CAT_COLUMN,
    _build_cat_by_feature_id,
    _build_vocab_bytes,
    _plan_vocab_layout,
)


class TestUnifiedVocab:
    def test_cat_by_feature_id_maps_reading_ids(self):
        # 読み語彙のキー文字列とカテゴリカルのキー文字列は、正準化すれば一致する。
        vocab = {"bias": 0, "char_s=漢": 1, "char_s=字": 2}
        cat_names = ["char_s"]
        cat_vocabs = {"char_s": {"漢": 0, "字": 1}}
        cat_by_id = _build_cat_by_feature_id(vocab, cat_names, cat_vocabs)
        assert cat_by_id == {1: (0, 0), 2: (0, 1)}

    def test_cat_not_in_reading_vocab_raises(self):
        # カテゴリカルキーが読み語彙に無ければ、統合語彙に居場所がないので失敗させる。
        vocab = {"bias": 0, "char_s=漢": 1}
        cat_names = ["char_s"]
        cat_vocabs = {"char_s": {"雨": 0}}  # char_s=雨 は読み語彙に無い
        with pytest.raises(ValueError, match="読み語彙に存在しません"):
            _build_cat_by_feature_id(vocab, cat_names, cat_vocabs)

    def test_vocab_bytes_is_sections_of_packed_keys(self):
        # version 0x09: セクションヘッダ（16B × n_sections）＋ 詰めたキー（8B × 件数）。
        # feature_id / cat_code はエントリに書かない（添字からの足し算で決まる）。
        vocab = {"bias": 0, "char_s=漢": 1}
        layout = _plan_vocab_layout(vocab, None)
        data = _build_vocab_bytes(layout)
        assert len(data) == 4 + 16 * 2 + 8 * 2

        (n_sections,) = struct.unpack_from("<I", data, 0)
        assert n_sections == 2

        # セクションは feature_type 昇順。bias(0x00) が先、char_s(0x90) が後。
        ft0, _, _, _, count0, col0, base0 = struct.unpack_from("<BBBBIII", data, 4)
        assert (ft0, count0, col0) == (FT.BIAS, 1, NO_CAT_COLUMN)
        ft1, _, _, _, count1, col1, base1 = struct.unpack_from("<BBBBIII", data, 4 + 16)
        assert (ft1, count1, col1) == (FT.CHAR_SELF, 1, NO_CAT_COLUMN)
        assert (base0, base1) == (0, 0)

        keys_at = 4 + 16 * 2
        (bias_key,) = struct.unpack_from("<Q", data, keys_at)
        (kanji_key,) = struct.unpack_from("<Q", data, keys_at + 8)
        assert bias_key == 0  # ペイロードなし
        assert kanji_key == 0x6F22  # char32×1 はコードポイントそのもの

    def test_feature_ids_are_renumbered_in_key_order(self):
        # 行順はキー順（Rust FeatureKey の Ord 順）。version 0x09 では feature_id も
        # その順に採番し直すので、元の feature_id は `old_fid_order` に残る
        # （CSC の列と線形境界の重みをこの順に並べ替えるため）。
        vocab = {"char_s=漢": 0, "bias": 1}
        layout = _plan_vocab_layout(vocab, None)
        # 新 feature_id 0 は bias（元 1）、新 1 は char_s=漢（元 0）
        assert layout.old_fid_order == [1, 0]
        assert [sec["feature_type"] for sec in layout.sections] == [
            FT.BIAS,
            FT.CHAR_SELF,
        ]

    def test_cat_codes_are_renumbered_in_key_order(self):
        # GBDT: 列はセクションが持ち、コードはキー順の通し番号に振り直す。
        # 元のコード（漢=5）はそのままでは使わず、`cat_remap` で木を書き換える。
        vocab = {"bias": 0, "char_s=字": 1, "char_s=漢": 2}
        cat_by_id = {1: (0, 5), 2: (0, 3)}
        layout = _plan_vocab_layout(vocab, cat_by_id)

        char_sec = [s for s in layout.sections if s["feature_type"] == FT.CHAR_SELF][0]
        assert char_sec["cat_column"] == 0
        assert char_sec["cat_code_base"] == 0
        # 字(U+5B57) が先、漢(U+6F22) が後 → 字=0、漢=1
        assert layout.cat_remap == {(0, 5): 0, (0, 3): 1}

        bias_sec = [s for s in layout.sections if s["feature_type"] == FT.BIAS][0]
        assert bias_sec["cat_column"] == NO_CAT_COLUMN

    def test_mixed_cat_column_per_type_raises(self):
        # 「列は feature_type ごとに 1 個」が崩れたら、セクションが列を 1 個だけ持つ
        # 設計が成立しないので明示的に失敗させる。
        vocab = {"char_s=字": 0, "char_s=漢": 1}
        cat_by_id = {0: (0, 0), 1: (1, 0)}
        with pytest.raises(ValueError, match="複数のカテゴリカル列"):
            _plan_vocab_layout(vocab, cat_by_id)


# ------------------------------------------------------------------ #
# 重み 0 の特徴量を語彙から除く（_live_feature_vocab）
# ------------------------------------------------------------------ #
from types import SimpleNamespace  # noqa: E402

from momo_train.exporter import _live_feature_vocab  # noqa: E402


def _zip_bundle(tmp_path, bundle):
    """LRModelBundle を最小のモデルZIPに詰める。"""
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    zip_path = tmp_path / "model.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("model_bundle.pkl", buf.getvalue())
        zf.writestr(
            "version_info.json", json.dumps({"model_bundle": "model_bundle.pkl"})
        )
        zf.writestr("single_character_dic.tsv", "漢\tカン\tゲン\n")
    return zip_path


def _section_counts(buf: bytes) -> dict:
    """統合語彙テーブルのセクションヘッダを読み、{feature_type: 件数} を返す。"""
    (n_sections,) = struct.unpack_from("<I", buf, 16)
    counts = {}
    for i in range(n_sections):
        ft, _, _, _, count, _, _ = struct.unpack_from("<BBBBIII", buf, 20 + 16 * i)
        counts[ft] = count
    return counts


def _fake_gbdt_bundle(coef, trees):
    """dump_model() だけを持つ偽の GBDT 境界モデルのバンドル。"""
    booster = SimpleNamespace(
        dump_model=lambda: {"tree_info": [{"tree_structure": t} for t in trees]}
    )
    return SimpleNamespace(
        coef_read_sparse=csr_matrix(np.asarray(coef, dtype=np.float32)),
        model_boundary=SimpleNamespace(booster_=booster),
    )


def _split(column, threshold, *, default_left=False, decision_type="=="):
    return {
        "split_feature": column,
        "threshold": threshold,
        "decision_type": decision_type,
        "default_left": default_left,
        "left_child": {"leaf_value": 1.0},
        "right_child": {"leaf_value": -1.0},
    }


class TestLiveFeatureVocab:
    def test_linear_drops_columns_zero_in_both_models(self, tmp_path):
        # 読みも境界も重み 0 の char_s=佐 だけを除く。読みが 0 でも境界の重みが
        # 残る name_n1=I は残す。
        feats = [
            {"bias": 1.0, "char_s=佐": 1.0, "name_s=B": 1.0, "name_n1=I": 1.0},
            {"bias": 1.0, "char_s=藤": 1.0, "name_s=I": 1.0, "name_p1=B": 1.0},
        ]
        vect = DictVectorizer(sparse=True)
        X = vect.fit_transform(feats)
        X.indices = X.indices.astype(np.int32, copy=False)
        X.indptr = X.indptr.astype(np.int32, copy=False)
        n_feat = len(vect.vocabulary_)
        dead = vect.vocabulary_["char_s=佐"]
        boundary_only = vect.vocabulary_["name_n1=I"]

        coef = np.array([[0.5] * n_feat, [-0.25] * n_feat], dtype=np.float32)
        coef[:, [dead, boundary_only]] = 0.0
        boundary = SGDClassifier(loss="modified_huber", max_iter=10)
        boundary.fit(X, ["0", "1"])
        boundary.coef_[:] = 0.3
        boundary.coef_[0, dead] = 0.0

        bundle = LRModelBundle(
            vectorizer_read=vect,
            coef_read_sparse=csr_matrix(coef),
            intercept_read=np.zeros(2, dtype=np.float32),
            read_classes=np.array(["サ", "トー"]),
            vectorizer_boundary=vect,
            model_boundary=boundary,
            version_info={},
        )
        zip_path = _zip_bundle(tmp_path, bundle)
        mbm_path = tmp_path / "model.mbm"
        mbmf_path = tmp_path / "model.mbmf"
        export(str(zip_path), str(mbm_path), compact=False)
        export_float(str(zip_path), str(mbmf_path), compact=False)

        for path in (mbm_path, mbmf_path):
            data = path.read_bytes()
            _, n_features = struct.unpack_from("<II", data, 8)
            assert n_features == n_feat - 1
            counts = _section_counts(data)
            assert counts[FT.CHAR_SELF] == 1  # char_s=藤 だけ
            assert counts[FT.NAME_FLAG_NEXT1] == 1  # name_n1=I は残る

        # 境界の重みベクトルも除いた列のぶん短くなる（.mbmf は float32 で末尾から読める）
        mbmf = mbmf_path.read_bytes()
        n_classes, n_features = struct.unpack_from("<II", mbmf, 8)
        off = _skip_vocab(mbmf, 16, n_features)
        off = _skip_labels(mbmf, off, n_classes)
        colptr, _, read_data, off = _read_csc_weights(mbmf, off, n_features, "f")
        assert colptr[-1] == len(read_data) == 2 * (n_feat - 2)
        off += 4 * n_classes  # intercept_read
        assert mbmf[off] == 0x00  # algo_tag = 線形
        b = struct.unpack_from(f"<{n_features}f", mbmf, off + 1)
        assert all(abs(v - 0.3) < 1e-6 for v in b)

    def test_gbdt_keeps_codes_used_by_splits(self):
        # 読みの重みは bias だけ。char_s は分岐に出る 字(コード1) だけを残す。
        vocab = {"bias": 0, "char_s=漢": 1, "char_s=字": 2, "char_s=雨": 3}
        cat_by_id = {1: (0, 0), 2: (0, 1), 3: (0, 2)}
        bundle = _fake_gbdt_bundle([[0.5, 0, 0, 0]], [_split(0, "1")])
        kept = _live_feature_vocab(bundle, vocab, cat_by_id, "gbdt")
        assert kept == {"bias": 0, "char_s=字": 2}

    def test_gbdt_keeps_whole_column_when_missing_goes_left(self):
        # default_left=True の分岐を持つ列は、語彙から除くと行き先が「cats に無いので右」
        # から「欠損なので左」に変わるので、列のキーを全部残す。
        vocab = {"bias": 0, "char_s=漢": 1, "type_s=KANJI": 2, "type_s=HIRAGANA": 3}
        cat_by_id = {1: (0, 0), 2: (1, 0), 3: (1, 1)}
        trees = [_split(1, "1", default_left=True), _split(0, "5")]
        bundle = _fake_gbdt_bundle([[0.5, 0, 0, 0]], trees)
        kept = _live_feature_vocab(bundle, vocab, cat_by_id, "gbdt")
        assert kept == {"bias": 0, "type_s=KANJI": 2, "type_s=HIRAGANA": 3}

    def test_vocab_size_must_match_weight_columns(self):
        bundle = _fake_gbdt_bundle([[0.5, 0.5]], [])
        with pytest.raises(ValueError, match="一致しません"):
            _live_feature_vocab(bundle, {"bias": 0}, {}, "gbdt")


# ------------------------------------------------------------------ #
# 読みモデルの重みの枝刈り（prune_threshold）
# ------------------------------------------------------------------ #
from momo_train.exporter import _prune_read_weights  # noqa: E402


def _prune_test_zip(tmp_path):
    """char_s=佐 の列は全クラス 0.02、char_s=藤 の列はクラス1だけ 0.02 のモデルZIP。

    境界（線形）の重みは char_s=佐 の列だけ 0、ほかは 0.3。
    戻り値: (zip_path, 特徴量数)
    """
    feats = [
        {"bias": 1.0, "char_s=佐": 1.0, "name_s=B": 1.0},
        {"bias": 1.0, "char_s=藤": 1.0, "name_s=I": 1.0},
    ]
    vect = DictVectorizer(sparse=True)
    X = vect.fit_transform(feats)
    X.indices = X.indices.astype(np.int32, copy=False)
    X.indptr = X.indptr.astype(np.int32, copy=False)
    n_feat = len(vect.vocabulary_)
    sa = vect.vocabulary_["char_s=佐"]
    fuji = vect.vocabulary_["char_s=藤"]

    coef = np.array([[0.5] * n_feat, [-0.25] * n_feat], dtype=np.float32)
    coef[:, sa] = [0.02, -0.02]
    coef[1, fuji] = 0.02
    boundary = SGDClassifier(loss="modified_huber", max_iter=10)
    boundary.fit(X, ["0", "1"])
    boundary.coef_[:] = 0.3
    boundary.coef_[0, sa] = 0.0

    bundle = LRModelBundle(
        vectorizer_read=vect,
        coef_read_sparse=csr_matrix(coef),
        intercept_read=np.zeros(2, dtype=np.float32),
        read_classes=np.array(["サ", "トー"]),
        vectorizer_boundary=vect,
        model_boundary=boundary,
        version_info={},
    )
    return _zip_bundle(tmp_path, bundle), n_feat


def _read_mbmf_weights(path):
    """.mbmf（固定幅）から (n_features, 読みモデル重みの値) を読む。"""
    data = path.read_bytes()
    n_classes, n_features = struct.unpack_from("<II", data, 8)
    off = _skip_vocab(data, 16, n_features)
    off = _skip_labels(data, off, n_classes)
    _, _, read_data, _ = _read_csc_weights(data, off, n_features, "f")
    return n_features, read_data


class TestPruneThreshold:
    def test_prunes_small_weights_and_drops_emptied_columns(self, tmp_path):
        zip_path, n_feat = _prune_test_zip(tmp_path)
        plain = tmp_path / "plain.mbmf"
        pruned = tmp_path / "pruned.mbmf"
        export_float(str(zip_path), str(plain), compact=False)
        export_float(str(zip_path), str(pruned), compact=False, prune_threshold=0.03)

        n_plain, data_plain = _read_mbmf_weights(plain)
        assert n_plain == n_feat
        assert len(data_plain) == 2 * n_feat

        # 0.02 の 3 つが消え、全クラス 0 になった char_s=佐 は語彙からも消える。
        n_pruned, data_pruned = _read_mbmf_weights(pruned)
        assert n_pruned == n_feat - 1
        assert len(data_pruned) == 2 * n_feat - 3
        assert all(abs(v) >= 0.03 for v in data_pruned)

    def test_threshold_below_all_weights_changes_nothing(self, tmp_path):
        zip_path, _ = _prune_test_zip(tmp_path)
        plain = tmp_path / "plain.mbm"
        pruned = tmp_path / "pruned.mbm"
        export(str(zip_path), str(plain))
        export(str(zip_path), str(pruned), prune_threshold=0.01)
        assert plain.read_bytes() == pruned.read_bytes()

    def test_negative_threshold_raises(self):
        bundle = SimpleNamespace(coef_read_sparse=csr_matrix(np.ones((1, 2))))
        with pytest.raises(ValueError, match="0 以上"):
            _prune_read_weights(bundle, -0.1)


# ------------------------------------------------------------------ #
# 差分 + varint レイアウト（version 0x0A、flags bit1）
# ------------------------------------------------------------------ #
from momo_train.exporter import (  # noqa: E402
    FLAG_DELTA_VARINT,
    _encode_delta_varints,
    _encode_varints,
)


def _decode_varints(buf: bytes, offset: int, count: int):
    """LEB128 varint を count 個読む。戻り値: (values, next_offset)"""
    values = []
    for _ in range(count):
        v = 0
        shift = 0
        while True:
            byte = buf[offset]
            offset += 1
            v |= (byte & 0x7F) << shift
            if byte & 0x80 == 0:
                break
            shift += 7
        values.append(v)
    return values, offset


def _undelta(deltas):
    out = []
    for d in deltas:
        out.append(d if not out else out[-1] + d)
    return out


class TestDeltaVarint:
    def test_varint_roundtrip(self):
        values = [0, 1, 127, 128, 300, 2**32 - 1, 2**63, 2**64 - 1]
        data = _encode_varints(values)
        # u64::MAX は 10 バイトぴったり
        assert len(data) == 1 + 1 + 1 + 2 + 2 + 5 + 10 + 10
        decoded, off = _decode_varints(data, 0, len(values))
        assert decoded == values and off == len(data)

    def test_delta_varints_split_by_starts(self):
        # 区切り [0,3) [3,3) [3,6) [6,7)。区切りの先頭は値そのもの、以降は差分。
        rowind = np.array([0, 3, 7, 1, 2, 9, 9], dtype=np.uint64)
        data = _encode_delta_varints(rowind, starts=[0, 3, 3, 6])
        decoded, _ = _decode_varints(data, 0, len(rowind))
        assert decoded == [0, 3, 4, 1, 1, 7, 9]

    def test_delta_varints_reject_descending(self):
        with pytest.raises(ValueError, match="昇順"):
            _encode_delta_varints(np.array([3, 1], dtype=np.uint64))

    def test_vocab_bytes_delta_decodes_to_fixed_keys(self):
        vocab = {"bias": 0, "char_s=漢": 1, "char_s=字": 2}
        layout = _plan_vocab_layout(vocab, None)
        fixed = _build_vocab_bytes(layout, delta=False)
        delta = _build_vocab_bytes(layout, delta=True)
        # セクションヘッダは同一。キー配列だけが変わる。
        head = 4 + 16 * 2
        assert fixed[:head] == delta[:head]
        assert len(delta) < len(fixed)

        # bias セクション 1 件、char_s セクション 2 件（字 U+5B57 < 漢 U+6F22）
        fixed_keys = list(struct.unpack_from("<3Q", fixed, head))
        off = head
        bias_keys, off = _decode_varints(delta, off, 1)
        char_keys, off = _decode_varints(delta, off, 2)
        assert off == len(delta)
        assert _undelta(bias_keys) + _undelta(char_keys) == fixed_keys
        assert _undelta(char_keys) == [0x5B57, 0x6F22]

    def test_export_compact_sets_flag_and_is_smaller(self, tmp_path):
        zip_path = _make_model_zip(tmp_path, None)
        fixed_path = tmp_path / "fixed.mbm"
        compact_path = tmp_path / "compact.mbm"
        export(str(zip_path), str(fixed_path), compact=False)
        export(str(zip_path), str(compact_path))  # 既定は圧縮形

        fixed = fixed_path.read_bytes()
        compact = compact_path.read_bytes()
        assert fixed[5] & FLAG_DELTA_VARINT == 0
        assert compact[5] & FLAG_DELTA_VARINT != 0
        # ヘッダのそれ以外と末尾の辞書テーブルは同一
        assert fixed[:5] == compact[:5] and fixed[6:16] == compact[6:16]
        assert compact.endswith(struct.pack("<I", 0) + _expected_single_char_section())
        assert len(compact) < len(fixed)

        # CSC を復号して固定幅と一致すること
        n_classes, n_features = struct.unpack_from("<II", fixed, 8)
        off_f = _skip_vocab(fixed, 16, n_features)
        off_f = _skip_labels(fixed, off_f, n_classes) + 4 * n_classes
        colptr_f, rowind_f, data_f, _ = _read_csc_weights(fixed, off_f, n_features, "b")

        # 圧縮形: 語彙はセクションごとの varint 列なので、件数ぶん読み飛ばす
        (n_sections,) = struct.unpack_from("<I", compact, 0 + 16)
        off_c = 16 + 4
        counts = [
            struct.unpack_from("<I", compact, off_c + 16 * i + 4)[0]
            for i in range(n_sections)
        ]
        off_c += 16 * n_sections
        for c in counts:
            _, off_c = _decode_varints(compact, off_c, c)
        off_c = _skip_labels(compact, off_c, n_classes) + 4 * n_classes
        (n_nonzero,) = struct.unpack_from("<I", compact, off_c)
        off_c += 4
        col_len, off_c = _decode_varints(compact, off_c, n_features)
        rowind_c = []
        for n in col_len:
            d, off_c = _decode_varints(compact, off_c, n)
            rowind_c += _undelta(d)
        data_c = struct.unpack_from(f"<{n_nonzero}b", compact, off_c)

        assert n_nonzero == colptr_f[-1]
        assert tuple(np.diff(colptr_f)) == tuple(col_len)
        assert tuple(rowind_c) == rowind_f
        assert data_c == data_f
