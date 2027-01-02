"""2つの .mbm（旧・新）を、braille_basic_raw 全行・eval_context の「縁」・確認文で比べる診断スクリプト。

データを足して学習し直したあと、学習済みの文が崩れていないか（旧○→新×）と、
狙った読み分けが学習データに無い文にも広がったかを見る。

    uv run --no-project python eval/compare_models.py --old dataset/basic_data_7_20261130.mbm
    uv run --no-project python eval/compare_models.py --old A.mbm --new B.mbm --out diff.tsv

momo.exe の --segment 出力は braille_basic_raw の読み列と同じ記法なので、そのまま正解と突き合わせる。
回帰セットは別に bash eval/run_regression.sh large で見る。
"""

import argparse
import csv
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOMO = os.path.join(ROOT, "momors", "target", "release", "momo.exe")
RAW = os.path.join(ROOT, "dataset", "braille_basic_raw.tsv")
EVAL = os.path.join(ROOT, "dataset", "eval_context.tsv")
SMALL_KANA = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ"

# 学習データに入れていない確認文（2026-11-30 の「縁」「〜避け」の手当てで使ったもの）。
# ここに書いた文は braille_basic_raw に足さない（足すと効果を測れなくなる）
PROBES = [
    # 〜避け＝ヨケ（学習データにある語）
    "窓に日避けを取り付けた。",
    "自転車に雨避けのカバーを付けた。",
    "畑に風避けの垣根を作った。",
    "キャンプでは虫避けのスプレーが欠かせない。",
    # 〜避け＝ヨケ（学習データに無い語）
    "花壇に猫避けのとげとげしたシートを敷いた。",
    "夏の夜は蚊避けの線香を焚いて縁側で涼んだ。",
    "山あいの畑を猪避けの柵でぐるりと囲った。",
    # 動詞の避ける＝サ
    "飛んできたボールを避けた。",
    "水たまりを避けて歩いた。",
    "混雑を避けて、朝早く出かけた。",
    "その話題は避けたほうがよい。",
    "危険を避けるため、夜間の外出は控えてください。",
    # 縁＝エン
    "不思議な縁で、二人は同じ町に住むことになった。",
    "この縁を大切にしていきたい。",
    "縁もゆかりもない土地で、一から店を始めた。",
    "親子の縁を切るとまで言われた。",
    "同じ大学の先輩だったとは、奇妙な縁もあるものだ。",
    "姉妹の縁を大事にしなさいと、母はよく言っていた。",
    "店主との縁で、限定品を分けてもらった。",
    "家族の縁が薄いまま育った。",
    # 縁＝フチ
    "鍋の縁に焦げがこびりついている。",
    "花瓶の縁を指でなぞった。",
    "湖の縁に沿って、細い道が続いている。",
    "バケツの縁まで水を満たした。",
    "皿の縁にソースを細く垂らした。",
    # 縁を含む熟語
    "縁側でお茶を飲んだ。",
    "縁起のよい初夢を見た。",
    "額縁に絵を入れた。",
]


def run(model: str, texts: list[str], segment: bool, label: str) -> list[str]:
    args = [MOMO, "--model-file", model] + (["--segment"] if segment else [])
    t = time.time()
    p = subprocess.run(
        args,
        input="\n".join(texts) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    out = p.stdout.split("\n")[: len(texts)]
    print(f"  {label}: {len(texts)} 行 {time.time() - t:.1f}s", file=sys.stderr)
    if len(out) != len(texts):
        sys.exit(f"出力の行数が合わない（{len(out)} / {len(texts)}）: {p.stderr[:500]}")
    return out


def strip_marks(s: str) -> str:
    return s.translate(str.maketrans("", "", "{}[]"))


def reading_at(seg: str, text: str, word: str, occ: int) -> str:
    """--segment 出力から、text 中 occ 番目の word の読みを取り出す。合わせられなければ '?'。"""
    blocks = [b for b in seg.split("/") if b != " "]
    # 拗音などの小書き仮名は直前の字と1ブロックにまとまる（しょ→ショ）。原文側も同じ単位に揃える
    units: list[list[int]] = []
    for i, ch in enumerate(text):
        if units and ch in SMALL_KANA:
            units[-1].append(i)
        else:
            units.append([i])
    if len(blocks) != len(units):
        return "?"
    owner = {i: u for u, idx in enumerate(units) for i in idx}
    pos = -1
    for _ in range(occ):
        pos = text.index(word, pos + 1)
    return "".join(
        blocks[u] for u in sorted({owner[i] for i in range(pos, pos + len(word))})
    )


def compare_raw(old_model: str, new_model: str, out_path: str | None) -> None:
    raw = []
    with open(RAW, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#") or "\t" not in line:
                continue
            src, gold = line.split("\t", 1)
            raw.append((n, strip_marks(src), gold))
    texts = [t for _, t, _ in raw]
    old = run(old_model, texts, True, "旧")
    new = run(new_model, texts, True, "新")
    o_ok = sum(o == g for o, (_, _, g) in zip(old, raw))
    n_ok = sum(x == g for x, (_, _, g) in zip(new, raw))
    print(f"braille_basic_raw 全 {len(raw)} 行: 正解と一致 旧 {o_ok} / 新 {n_ok}")
    groups: dict[str, list] = {"lost": [], "gained": [], "changed": []}
    for (n, t, g), o, x in zip(raw, old, new):
        if o == x:
            continue
        if o == g and x != g:
            groups["lost"].append((n, t, g, o, x))
        elif o != g and x == g:
            groups["gained"].append((n, t, g, o, x))
        else:
            groups["changed"].append((n, t, g, o, x))
    print(f"  旧○→新×（学習済みの文で崩れた）: {len(groups['lost'])}")
    print(f"  旧×→新○（直った・新しく足した文を含む）: {len(groups['gained'])}")
    print(f"  両方×で出力が変わった: {len(groups['changed'])}")
    if out_path:
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["kind", "line", "text", "gold", "old", "new"])
            for kind, rows in groups.items():
                for r in rows:
                    w.writerow([kind, *r])
        print(f"  差分を {out_path} に書いた")
    for kind in ("lost", "changed"):
        for n, t, g, o, x in groups[kind][:40]:
            print(
                f"\n  {'✗' if kind == 'lost' else '△'} {n}: {t}\n     正: {g}\n     旧: {o}\n     新: {x}"
            )


def compare_eval(old_model: str, new_model: str, word: str) -> None:
    rows = []
    with open(EVAL, encoding="utf-8") as f:
        for c in csv.reader((ln for ln in f if not ln.startswith("#")), delimiter="\t"):
            if len(c) == 10 and c[1] == word:
                rows.append(c)
    if not rows:
        return
    texts = [r[4] for r in rows]
    eo, en = run(old_model, texts, True, "旧"), run(new_model, texts, True, "新")
    print(f"\n「{word}」eval_context（id / 正 / 旧 / 新 / split）")
    score: dict[str, dict[str, list[int]]] = {"旧": {}, "新": {}}
    for r, o, x in zip(rows, eo, en):
        occ = int(r[3] or 1)
        ro, rn = reading_at(o, r[4], word, occ), reading_at(x, r[4], word, occ)
        for k, v in (("旧", ro), ("新", rn)):
            s = score[k].setdefault(r[8], [0, 0])
            s[0] += v == r[2]
            s[1] += 1

        def mark(v: str) -> str:
            return ("○" if v == r[2] else "×") + v

        print(f"  {r[0]:6} {r[2]} 旧{mark(ro)} 新{mark(rn)} [{r[8]}] {r[4][:28]}")
    for k, s in score.items():
        print(f"  {k}: " + "・".join(f"{sp} {a}/{b}" for sp, (a, b) in s.items()))


def compare_probes(old_model: str, new_model: str) -> None:
    po, pn = run(old_model, PROBES, False, "旧"), run(new_model, PROBES, False, "新")
    print("\n確認文（＊＝旧と新で違う）")
    for t, o, x in zip(PROBES, po, pn):
        print(f"{'＊' if o != x else '  '} {t}\n     旧: {o}\n     新: {x}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", required=True, help="比べる元の .mbm")
    ap.add_argument(
        "--new",
        default=os.path.join(ROOT, "dataset", "braille_basic_large.mbm"),
        help="新しい .mbm（既定: dataset/braille_basic_large.mbm）",
    )
    ap.add_argument("--out", help="braille_basic_raw の差分を書き出す TSV")
    ap.add_argument(
        "--word",
        action="append",
        default=None,
        help="eval_context で見る語（既定: 縁）",
    )
    args = ap.parse_args()
    compare_raw(args.old, args.new, args.out)
    for w in args.word or ["縁"]:
        compare_eval(args.old, args.new, w)
    compare_probes(args.old, args.new)


if __name__ == "__main__":
    main()
