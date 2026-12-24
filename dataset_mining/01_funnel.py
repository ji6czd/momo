import csv, sys, os, re, collections

csv.field_size_limit(10**7)

from _paths import *

jis1 = set()
with open(ROOT + r"\dataset\JIS1.csv", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        if row["JIS水準"] == "1":
            jis1.add(row["漢字"])
print("JIS1 kanji:", len(jis1))

KANJI = re.compile(r"[\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0002FFFF]")
BAD = re.compile(r"[0-9A-Za-z０-９Ａ-Ｚａ-ｚ]")
KANA = re.compile(r"^[\u30A1-\u30FCー]+$")

stage = collections.Counter()
rows = []
with open(SCRIPT_DIR + r"\core_lex.csv", encoding="utf-8", newline="") as f:
    for rec in csv.reader(f):
        if len(rec) < 18:
            continue
        stage["total"] += 1
        surf, cost = rec[0], rec[3]
        pos = tuple(rec[5:11])
        reading = rec[11]
        try:
            cost = int(cost)
        except:
            continue
        stage["parsed"] += 1
        if BAD.search(surf):
            continue
        stage["no_latin_digit"] += 1
        if not KANA.match(reading):
            continue
        stage["kana_reading"] += 1
        L = len(surf)
        if L < 2 or L > 8:
            continue
        stage["len2_8"] += 1
        if pos[1] == "固有名詞":
            continue
        stage["not_proper"] += 1
        ks = set(KANJI.findall(surf))
        if not ks:
            continue
        stage["has_kanji"] += 1
        if not ks <= jis1:
            continue
        stage["jis1_only"] += 1
        rows.append((cost, surf, reading, pos[0], pos[1], rec[14]))

for k, v in stage.items():
    print(f"{k:20s} {v:>9,}")

rows.sort()
print("\ncost quantiles:")
n = len(rows)
for q in (0.1, 0.25, 0.5, 0.75, 0.9):
    print(f"  p{int(q * 100)}: {rows[int(n * q)][0]}")
for thr in (3000, 4000, 5000, 6000, 7000, 8000, 10000, 12000, 16000):
    print(f"  cost<={thr}: {sum(1 for r in rows if r[0] <= thr):,}")

print("\nPOS(1,2) top:")
c = collections.Counter((r[3], r[4]) for r in rows)
for k, v in c.most_common(20):
    print(f"  {k}: {v:,}")

print("\nsplitType:")
print(collections.Counter(r[5] for r in rows).most_common())

import pickle

with open(SP + r"\rows.pkl", "wb") as f:
    pickle.dump(rows, f)
print("\nsample (lowest cost):")
for r in rows[:15]:
    print("  ", r)
