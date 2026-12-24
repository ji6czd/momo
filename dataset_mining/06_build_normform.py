"""1. small_lex / core_lex から辞書形のみを抽出して work/cand_norm.tsv を作る。"""

import csv, io, re, collections
from _paths import *

csv.field_size_limit(10**7)
CLEAN = re.compile(r"^[\u3400-\u9FFF\u3041-\u3096\u30A1-\u30FCー々]+$")
KJ = re.compile(r"[\u3400-\u9FFF]")
KANA = re.compile(r"^[\u30A1-\u30FCー]+$")
KANSUJI = set("一二三四五六七八九十百千万億兆〇零")
st = collections.Counter()
out = {}
for src, path in (
    ("small", r"\small_lex.csv"),
    ("core", r"\core_lex.csv"),
):
    for rec in csv.reader(io.open(LEX_DIR + path, encoding="utf-8", newline="")):
        if len(rec) < 18:
            continue
        st[src + "_total"] += 1
        surf, reading, norm = rec[0], rec[11], rec[12]
        pos = rec[5:11]
        if surf != norm:
            continue  # 活用形・異体字表記を落とす
        st[src + "_normform"] += 1
        if not CLEAN.match(surf) or not KANA.match(reading):
            continue
        if not (2 <= len(surf) <= 8):
            continue
        if pos[1] == "固有名詞":
            continue
        if not KJ.search(surf):
            continue
        if any(c in KANSUJI for c in surf):
            continue
        st[src + "_kept"] += 1
        out.setdefault(surf, (reading, pos[0], pos[1], src))
for k, v in st.items():
    print(f"  {k:16s}{v:>9,}")
print(f"  {'unique surface':16s}{len(out):>9,}")
print("  品詞:", collections.Counter(v[1] for v in out.values()).most_common(8))
io.open(SP + r"\cand_norm.tsv", "w", encoding="utf-8").write(
    "".join(f"{s}\t{r}\t{p1}\t{p2}\t{sr}\n" for s, (r, p1, p2, sr) in out.items())
)
