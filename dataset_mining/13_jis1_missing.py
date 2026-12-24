"""basic_raw.tsv の原文にまだ一度も出てこない JIS第1水準の漢字を、面区点番号の順に
dataset/jis1_missing.tsv へ書く（例文を足すたびに作り直してよい）。
数えるのは学習に使われる行の原文だけ。`#` の行と、注釈の列が無い行は数えない。"""

import io, csv, os
from _paths import DATASET

rows = list(csv.reader(io.open(os.path.join(DATASET, "JIS1.csv"), encoding="utf-8")))[1:]
jis1 = [r for r in rows if r[3] == "1"]

seen = set()
for line in io.open(os.path.join(DATASET, "basic_raw.tsv"), encoding="utf-8"):
    if line.startswith("#") or "\t" not in line:
        continue
    seen.update(line.split("\t")[0])

missing = [r[:3] for r in jis1 if r[0] not in seen]
with io.open(os.path.join(DATASET, "jis1_missing.tsv"), "w", encoding="utf-8", newline="\n") as f:
    f.write("漢字\tJIS面区点番号\tUnicode符号位置\n")
    f.writelines("\t".join(r) + "\n" for r in missing)
print(f"JIS1 {len(jis1):,} 字 / 収録済み {len(jis1) - len(missing):,} / 未収録 {len(missing):,}")
