"""
fragments.py（マスあけで区切った一片）と train() の fragment_weight の単体テスト
"""

import numpy as np
import pytest
from momo_train import trainer
from momo_train.features import compute_source_features
from momo_train.fragments import FragmentCollector
from momo_train.name_dict import build_name_index
from momo_train.trainer import _split_labels, process_line_to_tsv, train

from .test_trainer import _train_tiny


def _collect(*lines):
    """RAW 形式の行を加えた collector を返す。"""
    collector = FragmentCollector()
    for line in lines:
        cells = [r.split("\t") for r in process_line_to_tsv(line, 1)]
        seq = [(c[0], int(c[3]), c[2]) for c in cells]
        raw = [c[1] for c in cells]
        collector.add_sentence(seq, raw, _split_labels(raw)[0])
    return collector


def _fragments(collector):
    """一片の文字列 → 出てきた回数。"""
    return {
        "".join(char for char, _, _ in fragment): count
        for fragment, count in collector._counts.items()
    }


class TestFragmentCollector:
    def test_split_at_spaces_and_punctuation(self):
        collector = _collect("日の光が、窓に。\tヒ/ノ/ /ヒカリ/ガ/、/マド/ニ/。")
        assert _fragments(collector) == {"日の": 1, "光が": 1, "窓に": 1}

    def test_split_at_brackets(self):
        collector = _collect("本の「山」を\tホン/ノ/ /「/ヤマ/」/オ")
        assert _fragments(collector) == {"本の": 1, "山": 1, "を": 1}

    def test_whole_sentence_is_not_repeated(self):
        assert len(_collect("日の\tヒ/ノ")) == 0

    def test_same_fragment_is_counted(self):
        collector = _collect(*["日の光\tヒ/ノ/ /ヒカリ"] * 2, "日の山\tヒ/ノ/ /ヤマ")
        assert len(collector) == 3
        assert collector.total() == 6
        examples = collector.build(7, {})
        assert examples.labels == ["ヒ", "ノ", "ヒカリ", "ヤマ"]
        assert examples.counts == [3, 3, 2, 1]

    def test_same_text_with_other_reading_is_kept_apart(self):
        collector = _collect("日の光\tヒ/ノ/ /ヒカリ", "日の丸\tニチ/ノ/ /マル")
        assert collector.build(7, {}).labels[:2] == ["ヒ", "ノ"]
        assert len(collector) == 4

    def test_unlearned_row_is_skipped(self):
        collector = FragmentCollector()
        seq = [("山", 0, "KANJI"), ("※", 1, "SYMBOL"), ("川", 2, "KANJI")]
        collector.add_sentence(seq, ["ヤマ+S", "@+S", "カワ"], ["ヤマ", "@", "カワ"])
        assert _fragments(collector) == {"山": 1, "川": 1}

    @pytest.mark.parametrize("window", [4, 5, 7])
    def test_features_are_those_of_the_fragment_alone(self, window):
        examples = _collect("日の光が\tヒ/ノ/ /ヒカリ/ガ").build(window, {})
        alone = [("日", 0, "KANJI"), ("の", 1, "HIRAGANA")]
        assert examples.features[:2] == compute_source_features(
            alone, window=window, read_labels=["ヒ", "ノ"]
        )

    def test_name_flags_are_those_of_the_fragment_alone(self):
        index = build_name_index([("佐藤", "サトー")])
        examples = _collect("佐藤が 来た\tサ/トー/ガ/ /キ/タ").build(7, index)
        flagged = [any(k.startswith("name") for k in f) for f in examples.features]
        assert flagged[:2] == [True, True]


class TestTrainFragmentWeight:
    @pytest.fixture
    def seen(self, monkeypatch):
        """読みモデルの学習に渡された行列・ラベル・重みを控える。"""
        seen = {}
        fit = trainer._fit_ovr_batch

        def spy(X, y_arr, chunk, use_svc, svc_params, sample_weight=None):
            seen.update(X=X, y=y_arr, weight=sample_weight)
            return fit(X, y_arr, chunk, use_svc, svc_params, sample_weight)

        monkeypatch.setattr(trainer, "_fit_ovr_batch", spy)
        return seen

    def test_off_by_default(self, tmp_path, seen):
        info, _ = _train_tiny(tmp_path, 4)
        assert info["fragment_weight"] == 0
        assert seen["weight"] is None

    @pytest.mark.parametrize("window", [4, 7])
    def test_rows_weights_and_shared_vocabulary(self, tmp_path, seen, window):
        off_dir, on_dir = tmp_path / "off", tmp_path / "on"
        off_dir.mkdir()
        on_dir.mkdir()
        _, off = _train_tiny(off_dir, window)
        n_rows = seen["X"].shape[0]

        info, on = _train_tiny(on_dir, window, fragment_weight=0.25)
        assert info["fragment_weight"] == 0.25
        weight = seen["weight"]
        assert len(weight) == len(seen["y"]) == seen["X"].shape[0] > n_rows
        # 元の例は 1、一片は 0.25 × 回数
        assert np.all(weight[:n_rows] == 1)
        assert np.all(weight[n_rows:] % 0.25 == 0) and np.all(weight[n_rows:] > 0)
        # 語彙・読みの種類・境界モデルは変わらない
        assert on.vectorizer_read.vocabulary_ == off.vectorizer_read.vocabulary_
        assert list(on.read_classes) == list(off.read_classes)
        assert (
            on.model_boundary.booster_.model_to_string()
            == off.model_boundary.booster_.model_to_string()
        )
        # 読みの重みは変わる
        assert (on.coef_read_sparse != off.coef_read_sparse).nnz > 0

    def test_works_with_far_context_and_sgd(self, tmp_path):
        info, _ = _train_tiny(
            tmp_path, 7, far_context="kanji", use_svc=False, fragment_weight=0.25
        )
        assert info["fragment_weight"] == 0.25

    @pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf")])
    def test_invalid_weight_raises(self, tmp_path, weight):
        with pytest.raises(ValueError, match="fragment_weight"):
            train(
                tsvdata=str(tmp_path / "none.tsv"),
                model_file=None,
                fragment_weight=weight,
            )
