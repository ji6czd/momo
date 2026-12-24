"""
isolated.py（周りを隠した複製）と train() の isolate_words の単体テスト
"""

import numpy as np
import pytest
from momo_train import trainer
from momo_train.isolated import IsolatedWordCollector
from momo_train.trainer import _split_labels, process_line_to_tsv, train

from .test_trainer import _train_tiny


def _collect(*lines, name_flags=None):
    """RAW 形式の行を加えた collector と、各行の最初の学習例の行番号を返す。"""
    collector = IsolatedWordCollector()
    starts = []
    total = 0
    for line in lines:
        cells = [r.split("\t") for r in process_line_to_tsv(line, 1)]
        seq = [(c[0], int(c[3]), c[2]) for c in cells]
        raw = [c[1] for c in cells]
        rows = list(range(total, total + len(cells)))
        collector.add_sentence(seq, raw, _split_labels(raw)[0], name_flags, rows)
        starts.append(total)
        total += len(cells)
    return collector, starts


class TestIsolatedWordCollector:
    def test_copy_sees_only_the_word(self):
        collector, _ = _collect("長い母音を聞く。\tナガ/イ/ /ボ/イン/オ/ /キ/ク/。")
        copies = collector.build(5, 7)
        assert copies.words == {"母音"}
        assert copies.labels == ["ボ", "イン"]
        assert copies.source_rows == [2, 3]
        first, second = copies.features
        # 語の中の手がかりは残る
        assert "bi_s_n1=母音" in first
        assert "bi_p1_s=母音" in second
        assert "read_p1=ボ" in second
        # 語の外の文字・読みと、漢字の並びの長さは入らない
        keys = set(first) | set(second)
        assert not any(c in k for k in keys for c in "長いを聞ナガオ")
        assert not any(k.startswith("kanji_") for k in keys)

    def test_space_marker_splits_words(self):
        collector, _ = _collect("母音判定の\tボ/イン/ /ハン/テイ/ノ")
        assert collector.build(5, 7).words == {"母音", "判定"}

    def test_kanji_run_without_space_is_one_word(self):
        collector, _ = _collect("長母音の\tチョー/ボ/イン/ノ")
        assert collector.build(5, 7).words == {"長母音"}

    def test_word_with_two_readings_is_skipped(self):
        collector, _ = _collect("人気が\tニン/キ/ガ", "人気が\tヒト/ケ/ガ")
        assert collector.build(5, 7).words == set()

    def test_max_count(self):
        collector, _ = _collect(*["母音が\tボ/イン/ガ"] * 3)
        assert collector.build(2, 7).words == set()
        copies = collector.build(3, 7)
        assert copies.words == {"母音"}
        assert copies.source_rows == [0, 1, 3, 4, 6, 7]

    def test_okurigana_occurrence_is_skipped(self):
        collector, _ = _collect("気持ちが\tキ/モ/チ/ガ")
        assert collector.build(5, 7).words == set()

    def test_hiragana_after_space_is_not_okurigana(self):
        collector, _ = _collect("毎朝すぐ\tマイ/アサ/ /ス/グ")
        assert collector.build(5, 7).words == {"毎朝"}

    def test_single_kanji_and_numerals_are_skipped(self):
        collector, _ = _collect("山と三人の\tヤマ/ト/ /3/ニン/ノ")
        assert collector.build(5, 7).words == set()

    def test_name_is_skipped(self):
        collector, _ = _collect("佐藤が\tサ/トー/ガ", name_flags=["B", "I", "O"])
        assert collector.build(5, 7).words == set()

    def test_unlearned_row_is_skipped(self):
        collector = IsolatedWordCollector()
        seq = [("母", 0, "KANJI"), ("音", 1, "KANJI")]
        collector.add_sentence(seq, ["ボ", "イン"], ["ボ", "イン"], None, [0, None])
        assert collector.build(5, 7).words == set()


class TestTrainIsolateWords:
    def test_off_by_default(self, tmp_path):
        info, _ = _train_tiny(tmp_path, 7)
        assert info["isolate_words"] == 0

    def test_weights_and_shared_vocabulary(self, tmp_path, monkeypatch):
        seen = {}
        fit = trainer._fit_ovr_batch

        def spy(X, y_arr, chunk, use_svc, svc_params, sample_weight=None):
            seen.update(X=X, y=y_arr, weight=sample_weight)
            return fit(X, y_arr, chunk, use_svc, svc_params, sample_weight)

        monkeypatch.setattr(trainer, "_fit_ovr_batch", spy)
        off_dir, on_dir = tmp_path / "off", tmp_path / "on"
        off_dir.mkdir()
        on_dir.mkdir()
        _, off = _train_tiny(off_dir, 7)
        assert seen["weight"] is None
        n_rows = seen["X"].shape[0]

        info, on = _train_tiny(on_dir, 7, isolate_words=5)
        assert info["isolate_words"] == 5
        weight = seen["weight"]
        n_copies = seen["X"].shape[0] - n_rows
        assert n_copies > 0
        assert len(seen["y"]) == len(weight) == n_rows + n_copies
        # 元の例と複製の重みは半分ずつで、合計は複製しないときと同じ
        assert np.all(weight[n_rows:] == 0.5)
        assert np.sum(weight[:n_rows] == 0.5) == n_copies
        assert weight.sum() == n_rows
        # 語彙と境界モデルは変わらない
        assert on.vectorizer_read.vocabulary_ == off.vectorizer_read.vocabulary_
        assert (
            on.model_boundary.booster_.model_to_string()
            == off.model_boundary.booster_.model_to_string()
        )

    def test_requires_window_7(self, tmp_path):
        with pytest.raises(ValueError, match="window=7"):
            train(
                tsvdata=str(tmp_path / "none.tsv"),
                model_file=None,
                window=4,
                isolate_words=5,
            )

    def test_negative_raises(self, tmp_path):
        with pytest.raises(ValueError, match="isolate_words"):
            train(tsvdata=str(tmp_path / "none.tsv"), model_file=None, isolate_words=-1)
