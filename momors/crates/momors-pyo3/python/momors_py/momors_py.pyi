class PredictionResult:
    """予測結果。`Predictor.predict()` の戻り値。"""

    source: str
    """入力文字列（原文）"""
    kana: str
    """変換後のカナ文字列"""
    confidences: list[float]
    """各カナ文字の自信度（0.0〜1.0）。マスあけの空白は、そこでマスをあける確率（0.5 以上）"""
    decisions: list[str]
    """各カナ文字の決定根拠（`LR`・`BERT`・`FALLBACK_NUM` など）。マスあけの空白は、確率を出したもの（`BERT` か境界モデルの `LR`）"""
    segmented: str
    """分かち書きされたカナ（例: `ワガハイ/ワ/ネコ/デ/アル`）"""
    source_segmented: str
    """分かち書きされた原文（例: `吾輩/は/猫/で/ある`）"""
    kana_to_source: list[int]
    """かな文字インデックス → 原文文字インデックス"""
    source_to_kana: list[list[int]]
    """原文文字インデックス → かな文字インデックスのリスト"""

    def __repr__(self) -> str: ...


class Predictor:
    """日本語テキスト → カナ変換器。"""

    def __init__(
        self,
        model_path: str,
        *,
        single_char_dict: str | None = None,
        custom_dict: str | None = None,
        numeric_threshold: float = 0.5,
        bert: str | None = None,
        bert_f32: bool = False,
        bert_threads: int = 0,
        bert_boundary: bool = True,
    ) -> None:
        """モデルファイルを読み込んで予測器を作成する。

        Args:
            model_path: `.mbm` モデルファイルのパス
            single_char_dict: 単一文字辞書 TSV のパス（省略可）
            custom_dict: カスタム辞書（フレーズ辞書）TSV のパス（省略可）
            numeric_threshold: 数字ルールベース変換を発動させる自信度の上限
            bert: BERT 読みモードのモデルディレクトリ（配布用 zip を展開した `momo-bert/`
                または `export_onnx` の出力、省略可）。feature `bert` 付きでビルドした
                wheel だけが受け付ける
            bert_f32: BERT を float32 版で動かす（既定は int8 版）
            bert_threads: BERT の演算スレッド数（0 は ONNX Runtime の既定）
            bert_boundary: 境界も学習した BERT モデルなら、マスあけも BERT で決める
                （偽なら BERT は読みだけに使い、マスあけは境界モデルで決める）
        """
        ...

    @property
    def has_bert(self) -> bool:
        """BERT 読みモードが有効か。"""
        ...

    @property
    def has_bert_boundary(self) -> bool:
        """マスあけも BERT で決めているか。

        モデルが境界も学習していて（`step9_finetune --boundary`）、`bert_boundary` が
        真のときだけ真。偽ならマスあけは境界モデルで決まる（BERT なしのときも偽）。
        """
        ...

    @property
    def bert_unknown_labels(self) -> list[str]:
        """BERT のラベルのうち、読みモデルのクラスに無くて使えないもの。"""
        ...

    @classmethod
    def from_bundled(
        cls,
        model: str = "large",
        *,
        single_char_dict: str | None = None,
        custom_dict: str | None = None,
        numeric_threshold: float = 0.5,
    ) -> "Predictor":
        """同梱モデルから予測器を作成する（BERT 読みモードは使えない）。

        Args:
            model: 同梱モデルの名前（"small" / "medium" / "large"、`momo --model` と同じ）。
                デフォルトは "large"。small は w4（組み込み向け・速さ重視）、medium は
                large の読みの重みを枝刈りした小さい版、large は w7（標準）。
            single_char_dict: 単一文字辞書 TSV のパス（省略可）
            custom_dict: カスタム辞書（フレーズ辞書）TSV のパス（省略可）
            numeric_threshold: 数字ルールベース変換を発動させる自信度の上限
        """
        ...

    def predict(self, text: str) -> PredictionResult:
        """テキストをカナに変換する。"""
        ...

    def __repr__(self) -> str: ...


class BrailleResult:
    """点字変換結果。`BrailleTranslator.translate()` の戻り値。"""

    language: str
    """点訳した経路（`"japanese"` / `"english"`）"""
    text: str
    """点訳したテキスト（日本語=かな / 英語=英文）"""
    braille: str
    """変換後の点字文字列"""
    text_to_braille: list[int]
    """テキスト文字インデックス → 点字先頭セルインデックス"""
    braille_to_text: list[int]
    """点字セルインデックス → テキスト文字インデックス"""

    def __repr__(self) -> str: ...


class LineResult:
    """1行の点訳結果（原文／読み／点字の3層とインデックス）。`BrailleTranslator.translate_line()` の戻り値。

    インデックスはどれもコードポイント単位。英語行は予測を通さないので、読み層は原文と同一。
    """

    language: str
    """点訳した経路（`"japanese"` / `"english"`）"""
    source: str
    """原文（漢字かな交じり）"""
    reading: str
    """読み（日本語=かな / 英語=原文）"""
    braille: str
    """点字文字列"""
    reading_to_source: list[int]
    """読み文字インデックス → 原文文字インデックス"""
    source_to_reading: list[list[int]]
    """原文文字インデックス → 読み文字インデックスのリスト"""
    braille_to_source: list[int]
    """点字セルインデックス → 原文文字インデックス"""
    source_to_braille: list[list[int]]
    """原文文字インデックス → 点字セルインデックスのリスト（昇順。点字を生まない文字は空）"""
    has_prediction: bool
    """日本語予測（かな）を通したか。英語行では偽"""

    def __repr__(self) -> str: ...


class BrailleTranslator:
    """点訳器。行の言語を判定して日本語（かな→点字）／英語（UEB）へ振り分ける。"""

    def __init__(
        self,
        *,
        japanese: str = "japanese_grade1",
        english: str | None = "english_ueb_grade2",
    ) -> None:
        """組み込みテーブルを名前で指定して変換器を作成する。

        Args:
            japanese: 日本語のテーブル名（既定 `"japanese_grade1"`）
            english: 英語（UEB）のテーブル名（既定 `"english_ueb_grade2"`、
                無縮約は `"english_ueb_grade1"`）。`None` なら英語エンジンを持たず、
                英語行も日本語テーブルで点訳する

        Raises:
            ValueError: テーブル名が組み込みテーブルに無いとき
        """
        ...

    def translate_line(
        self, line: str, predictor: Predictor, *, routing: bool = True
    ) -> LineResult:
        """原文（漢字かな交じり）の1行を点訳し、原文↔点字の対応も返す。

        `routing` が真なら、日本語文字を含まない行は予測を通さず英語（UEB）で点訳する。
        偽なら必ず予測してから日本語として点訳する。
        """
        ...

    def translate(self, text: str) -> BrailleResult:
        """1行を言語判定して点字に変換する（日本語=かな / 英語=UEB）。"""
        ...

    def translate_japanese(self, kana: str) -> BrailleResult:
        """言語判定せず、必ず日本語として点訳する（英字は外字符 ⠰ ＋無縮約）。"""
        ...

    def translate_english(self, text: str) -> BrailleResult:
        """言語判定せず、必ず英語（UEB）として点訳する。"""
        ...
