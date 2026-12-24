import io, os, re, collections, csv

csv.field_size_limit(10**7)
from _paths import *

KANJI = re.compile(r"[\u3400-\u9FFF\uF900-\uFAFF]")

fix = [
    l.rstrip("\n").split("\t") for l in io.open(SP + r"\fixable.tsv", encoding="utf-8")
]  # unseen,cost,surf,exp,pred,split
conf_lines = [l.rstrip("\n") for l in io.open(SP + r"\conf.txt", encoding="utf-8")]
conf = []
for i in range(0, len(conf_lines), 2):
    try:
        v = [float(x) for x in conf_lines[i + 1].split()]
    except:
        v = [1.0]
    conf.append(min(v) if v else 1.0)
assert len(conf) == len(fix), (len(conf), len(fix))

# 全 core_lex 見出しの集合（送り仮名変種の検出用）
surfaces = set()
for rec in csv.reader(
    io.open(SCRIPT_DIR + r"\core_lex.csv", encoding="utf-8", newline="")
):
    if len(rec) >= 18:
        surfaces.add(rec[0])

# basic_raw に出現する漢字
corpus = "".join(
    l.split("\t")[0]
    for l in io.open(ROOT + r"\dataset\basic_raw.tsv", encoding="utf-8")
)
corpus_kanji = set(KANJI.findall(corpus))
print("basic_raw に出現する漢字:", len(corpus_kanji))

KANA = "ぁ-ゖァ-ヶー"


def has_okuri_variant(s):
    # 打切 -> 打切り / 打ち切り 等、かなを足した見出しが辞書に別途あるか
    for i in range(len(s), 0, -1):
        for k in "りいるすくつむぶぐずう":
            if s + k in surfaces:
                return True
    for i in range(1, len(s)):
        for k in "りいるすくつむぶぐずう":
            if s[:i] + k + s[i:] in surfaces:
                return True
    return False


n = len(fix)
print("model-fixable:", n)
rows = []
for (unseen, cost, surf, exp, pred, split), c in zip(fix, conf):
    rows.append(
        dict(
            surf=surf,
            exp=exp,
            pred=pred,
            split=split,
            cost=int(cost),
            conf=c,
            allkanji_in_corpus=set(KANJI.findall(surf)) <= corpus_kanji,
            pure_kanji=bool(re.fullmatch(r"[\u3400-\u9FFF]+", surf)),
            okuri=has_okuri_variant(surf),
            L=len(surf),
        )
    )


def cnt(f):
    return sum(1 for r in rows if f(r))


print(f"  splitType A         : {cnt(lambda r: r['split'] == 'A'):,}")
print(f"  splitType A or B    : {cnt(lambda r: r['split'] in 'AB'):,}")
print(f"  送り仮名変種あり(除外候補): {cnt(lambda r: r['okuri']):,}")
print(f"  漢字すべてbasic_raw既出 : {cnt(lambda r: r['allkanji_in_corpus']):,}")
print(f"  長さ2-3              : {cnt(lambda r: r['L'] <= 3):,}")
print(f"  conf<0.6            : {cnt(lambda r: r['conf'] < 0.6):,}")
print(f"  conf<0.7            : {cnt(lambda r: r['conf'] < 0.7):,}")
comb = [
    r for r in rows if r["split"] == "A" and not r["okuri"] and r["allkanji_in_corpus"]
]
print(f"\n[A] splitA & 送り仮名変種なし & 既出漢字のみ : {len(comb):,}")
comb2 = [
    r for r in rows if r["split"] in "AB" and not r["okuri"] and r["allkanji_in_corpus"]
]
print(f"[B] splitA/B & 同上                        : {len(comb2):,}")
comb3 = [r for r in comb2 if r["L"] <= 3]
print(f"[C] [B] かつ 長さ<=3                        : {len(comb3):,}")
comb.sort(key=lambda r: r["conf"])
print("\n--- [A] 低自信の例 30 ---")
for r in comb[:30]:
    print(f"  {r['conf']:.2f} {r['surf']}\t期待={r['exp']}\t予測={r['pred']}")
print("\n--- [A] 高自信(=確信をもって誤る)の例 20 ---")
for r in comb[-20:]:
    print(f"  {r['conf']:.2f} {r['surf']}\t期待={r['exp']}\t予測={r['pred']}")
io.open(SP + r"\shortlist.tsv", "w", encoding="utf-8").write(
    "".join(f"{r['conf']:.4f}\t{r['surf']}\t{r['exp']}\t{r['pred']}\n" for r in comb2)
)
