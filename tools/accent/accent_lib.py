"""アクセントの比較で使う共通の処理。

どの出力も `Phrase` の並びにする。拍は表記の差をそろえてあるので、そのまま比べられる。
"""

import json
import re
import subprocess
import unicodedata
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

SMALL = "ァィゥェォャュョヮ"
VOWEL_ROWS = {
    "ア": "アカサタナハマヤラワガザダバパァャヮ",
    "イ": "イキシチニヒミリギジヂビピィ",
    "ウ": "ウクスツヌフムユルグズヅブプゥュヴ",
    "エ": "エケセテネヘメレゲゼデベペェ",
    "オ": "オコソトノホモヨロヲゴゾドボポォョ",
}
VOWEL = {k: v for v, row in VOWEL_ROWS.items() for k in row}
SAME = {"ヲ": "オ", "ヅ": "ズ", "ヂ": "ジ"}


@dataclass
class Phrase:
    """アクセント句。`nucleus` は下がる拍（1 始まり）で、0 は句の中では下がらない。"""

    moras: list[str] = field(default_factory=list)
    nucleus: int = 0


def split_moras(kana: str) -> list[str]:
    """仮名を拍に分ける。仮名でない字は捨てる。"""
    out: list[str] = []
    for c in unicodedata.normalize("NFKC", kana):
        if "ぁ" <= c <= "ゖ":
            c = chr(ord(c) + 0x60)
        if c in SMALL and out:
            out[-1] += c
        elif "ァ" <= c <= "ヶ" or c == "ー":
            out.append(c)
    return out


def unify(moras: list[str]) -> list[str]:
    """同じ音の書き方をそろえる（センセイ＝センセー、オ＝ヲ、イウ＝ユー）。拍の数は変えない。"""
    out: list[str] = []
    for m in moras:
        m = SAME.get(m[0], m[0]) + m[1:]
        before = VOWEL.get(out[-1][-1]) if out else None
        if m == "ー" and before:
            m = before
        elif (m, before) == ("イ", "エ"):
            m = "エ"
        elif (m, before) == ("ウ", "オ"):
            m = "オ"
        elif m == "ウ" and out[-1:] == ["イ"]:
            out[-1] = "ユ"
        out.append(m)
    return out


def finish(phrases: list[Phrase]) -> list[Phrase]:
    """空の句を除き、句の終わりで下がるものを 0 にそろえ、文を通して拍の書き方をそろえる。"""
    phrases = [p for p in phrases if p.moras]
    moras = unify([m for p in phrases for m in p.moras])
    at = 0
    for p in phrases:
        n = len(p.moras)
        p.moras = moras[at : at + n]
        at += n
        if p.nucleus >= n:
            p.nucleus = 0
    return phrases


def from_marks(text: str) -> list[Phrase]:
    """`momo-speech` の表示（`ハシ↓ヲ|ワタル↓`）から。"""
    out = []
    for part in re.split(r"[|、。/？\s]+", text):
        before, mark, _ = part.partition("↓")
        nucleus = len(split_moras(before)) if mark else 0
        out.append(Phrase(split_moras(part), nucleus))
    return finish(out)


def from_mecari(parts: list) -> list[Phrase]:
    """`mecari_batch.cjs` の parts から。"""
    out = [Phrase()]
    for _, _, pron, start, down in parts:
        if pron.startswith("sil"):
            out.append(Phrase())
            continue
        if start:
            out.append(Phrase())
        if down and not out[-1].nucleus:
            out[-1].nucleus = len(out[-1].moras) + down
        out[-1].moras += split_moras(pron)
    return finish(out)


def from_label(lines: list[str], kana: str) -> list[Phrase] | None:
    """jsut-label の .lab（HTS のラベル）と読みから。拍の数が合わなければ None。"""
    sizes: list[tuple[int, int]] = []
    previous = None
    for line in lines:
        context = line.split()[2]
        position = re.search(r"/A:(?:-?\d+|xx)\+(\d+|xx)\+", context)[1]
        size, accent = re.search(r"/F:(\w+)_(\w+)#", context).groups()
        if position == "xx":
            previous = None
            continue
        if previous is None or int(position) < previous:
            sizes.append((int(size), int(accent)))
        previous = int(position)
    moras = split_moras(kana)
    if sum(n for n, _ in sizes) != len(moras):
        return None
    out = []
    at = 0
    for n, accent in sizes:
        out.append(Phrase(moras[at : at + n], accent))
        at += n
    return finish(out)


JOBS = 8


def in_parts(pool, run, texts: list[str]) -> list[list[Phrase]]:
    """文を分けて並行に推定し、元の順につなぐ。"""
    size = max(1, -(-len(texts) // (JOBS * 4)))
    parts = [texts[i : i + size] for i in range(0, len(texts), size)]
    with pool(JOBS) as workers:
        return [p for part in workers.map(run, parts) for p in part]


def mecari(texts: list[str], runtime: str) -> list[list[Phrase]]:
    """Mecari（WASM）で推定する。"""
    return in_parts(ThreadPoolExecutor, lambda part: _mecari(part, runtime), texts)


def openjtalk(texts: list[str]) -> list[list[Phrase]]:
    """OpenJTalk（pyopenjtalk-plus）で推定する。読めなかった文は空。

    onnxruntime が無いと、`何` の読み分け（ナニ・ナン）が悪くなる。
    """
    return in_parts(ProcessPoolExecutor, _openjtalk, texts)


def _mecari(texts: list[str], runtime: str) -> list[list[Phrase]]:
    done = subprocess.run(
        ["node", str(Path(__file__).with_name("mecari_batch.cjs")), runtime],
        input="\n".join(json.dumps(t, ensure_ascii=False) for t in texts),
        capture_output=True, encoding="utf-8", check=True,
    )
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    return [from_mecari(r.get("parts", [])) for r in replies]


def _openjtalk(texts: list[str]) -> list[list[Phrase]]:
    import onnxruntime  # noqa: F401  無ければここで止める
    import pyopenjtalk

    out = []
    for text in texts:
        labels = [f"0 0 {x}" for x in pyopenjtalk.extract_fullcontext(text)]
        out.append(from_label(labels, pyopenjtalk.g2p(text, kana=True)) or [])
    return out


def moras_of(phrases: list[Phrase]) -> list[str]:
    return [m for p in phrases for m in p.moras]


def spans(phrases: list[Phrase]) -> dict[tuple[int, int], int]:
    """(始まり, 終わり) → 下がる拍。"""
    out = {}
    at = 0
    for p in phrases:
        out[at, at + len(p.moras)] = p.nucleus
        at += len(p.moras)
    return out


def heights(phrases: list[Phrase]) -> list[int]:
    """拍ごとの高さ（東京式。1 拍目は、そこで下がるときだけ高い）。"""
    out = []
    for p in phrases:
        for i in range(1, len(p.moras) + 1):
            high = i == 1 if p.nucleus == 1 else i > 1 and (not p.nucleus or i <= p.nucleus)
            out.append(int(high))
    return out


def marks(phrases: list[Phrase]) -> str:
    """人が読む形。"""
    return "|".join(
        "".join(m + ("↓" if i == p.nucleus else "") for i, m in enumerate(p.moras, 1))
        for p in phrases
    )


def score(gold: list, guess: list) -> dict[str, float]:
    """句ごとの比較。`gold` と `guess` の拍は同じであること。"""
    cut = [0, 0, 0]  # 一致・推定・正解
    same_split = same_accent = all_phrases = 0
    moras = agree = perfect = 0
    for g, p in zip(gold, guess):
        gs, ps = spans(g), spans(p)
        a, b = {s for s, _ in gs} - {0}, {s for s, _ in ps} - {0}
        cut[0] += len(a & b)
        cut[1] += len(b)
        cut[2] += len(a)
        common = gs.keys() & ps.keys()
        all_phrases += len(gs)
        same_split += len(common)
        same_accent += sum(gs[k] == ps[k] for k in common)
        hg, hp = heights(g), heights(p)
        moras += len(hg)
        agree += sum(x == y for x, y in zip(hg, hp))
        perfect += gs == ps
    return {
        "切れ目の適合率": cut[0] / cut[1],
        "切れ目の再現率": cut[0] / cut[2],
        "切れ目が合った句でのアクセント": same_accent / same_split,
        "句の完全一致（切れ目もアクセントも）": same_accent / all_phrases,
        "拍ごとの高低": agree / moras,
        "文の完全一致": perfect / len(gold),
    }


def boundaries(nucleus: list[float], boundary: list[float]) -> list[int]:
    """句の終わりの位置（後ろから）。momors-speech の `layout::boundaries()` と同じ計算。"""
    n = len(nucleus)
    begin = [0] * n
    left = pending = 0
    empty, full = 0.0, -1e12
    for i in range(n):
        started = empty + 1.5 * nucleus[i]
        if started > full:
            full, left = started, pending
        begin[i] = left
        closed = full + boundary[i] + 1.5
        if closed > empty:
            empty, pending = closed, i + 1
    out = []
    while n:
        out.append(n)
        n = begin[n - 1]
    return out


def decode(moras: list[str], runs: list[int], nucleus: list, boundary: list) -> list[Phrase]:
    """拍ごとの2つの点数から句を作る。`runs` は休止までの拍の数。"""
    out = []
    at = 0
    for n in runs:
        ends = boundaries(nucleus[at : at + n], boundary[at : at + n])[::-1]
        for a, b in zip([0, *ends], ends):
            peak = max(range(a, b), key=lambda i: nucleus[at + i])  # 同点なら前の拍
            out.append(Phrase(moras[at + a : at + b], peak - a + 1))
        at += n
    return finish(out)
