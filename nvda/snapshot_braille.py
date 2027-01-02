"""momors_py の点訳結果（点字と位置の対応）を書き出す（診断用）。

使い方: uv run --no-project -p 3.13 python -X utf8 nvda/snapshot_braille.py <momors_py のあるディレクトリ> <出力 .jsonl>

速さだけを直したとき、直す前と後の momors_py で書き出して `cmp` で比べ、結果が変わらないことを
確かめる（2026-12-15、momors-braille の 2 乗の解消で使った。24,954 行と 65,536 字の行で一致）。
直す前の momors_py は、組み立て済みアドオンの _lib/momors_py を別の場所へ写しておく。
日本語は dataset/braille_basic_raw.tsv の原文、英語はリポジトリの文書の行を使い、英語の表 2 種と
「日本語として点訳」（外字符・外国語引用符）を通す。
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGLISH_SOURCES = [
    "LICENSE",
    "README.md",
    "BUILD.md",
    "momors/crates/momors-braille/README.md",
    "nvda/build_addon.py",
]


def main() -> None:
    lib_dir, out_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    sys.path.insert(0, str(lib_dir))
    import momors_py

    if Path(momors_py.__file__).parent.parent != lib_dir:
        sys.exit(f"別の momors_py を読み込んだ: {momors_py.__file__}")

    raw = (
        (ROOT / "dataset" / "braille_basic_raw.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    jp = [line.split("\t", 1)[0] for line in raw if line.strip()]
    en = []
    for name in ENGLISH_SOURCES:
        en += [
            line
            for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    predictor = momors_py.Predictor.from_bundled("large")
    with out_path.open("w", encoding="utf-8") as out:

        def write(*record):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

        for table in ("english_ueb_grade1", "english_ueb_grade2"):
            translator = momors_py.BrailleTranslator(english=table)
            for line in jp + en:
                r = translator.translate_line(line, predictor)
                write(table, line, r.braille, r.braille_to_source, r.source_to_braille)
            for line in en:
                r = translator.translate_line(line, predictor, routing=False)
                write(
                    table,
                    "jp:" + line,
                    r.braille,
                    r.braille_to_source,
                    r.source_to_braille,
                )

        translator = momors_py.BrailleTranslator()
        for name, text in (
            ("long_jp", "".join(jp)[:65536]),
            ("long_en", " ".join(en)[:65536]),
        ):
            start = time.perf_counter()
            r = translator.translate_line(text, predictor)
            print(
                f"{name}: {len(text)} 字 {(time.perf_counter() - start) * 1000:.0f} ms"
            )
            write(name, len(text), r.braille, r.braille_to_source)
    print(f"{out_path}: {sum(1 for _ in out_path.open(encoding='utf-8'))} 行")


if __name__ == "__main__":
    main()
