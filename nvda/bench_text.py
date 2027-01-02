"""ベンチマーク（bench_*.py）が点訳させる日本語の文を読む。

既定は dataset/braille_basic_raw.tsv の第 1 列（原文）。リポジトリに入っているので、どこでも同じ文で測れる。
第 1 列が原文の TSV か、1 行 1 文のテキストなら、ほかのファイルも渡せる。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SENTENCES = ROOT / "dataset" / "braille_basic_raw.tsv"

# braille_basic_raw.tsv の原文に付いた注釈の印（人名の {} と、まとまりの []）。
# eval/compare_models.py の strip_marks と同じ。
ANNOTATION_MARKS = str.maketrans("", "", "{}[]")


def japanese_lines(path: Path = DEFAULT_SENTENCES, count: int = 0) -> list[str]:
    """第 1 列の原文から、漢字を含む行を等間隔に count 行（0 なら全部）返す。

    # で始まる行（コメント）は飛ばし、注釈の印は外す。
    """
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("#"):
            continue
        line = raw.split("\t", 1)[0].translate(ANNOTATION_MARKS).strip()
        if line and any("一" <= c <= "鿿" for c in line):
            lines.append(line)
    if 0 < count < len(lines):
        lines = [lines[i * len(lines) // count] for i in range(count)]
    return lines
