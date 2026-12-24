"""漢字の語をひらがなに書き換えた文（「残った」→「のこった」）を、注釈済みの文から作る。

ひらがな書きの例が学習データに無い語は、本に出てくるとマスあけが崩れる。そこで、
basic_raw.tsv の1文につき1語だけをひらがなに変え、読みとマスあけは元の注釈から移す。
残りの部分は元の文のままなので、正解を新しく付ける必要がない。

    .venv/Scripts/python 14_open_kanji.py scan          # 語ごとに数えて work/open_scan.tsv へ
    .venv/Scripts/python 14_open_kanji.py make          # 候補一覧を読んで例文を書く
    .venv/Scripts/python 14_open_kanji.py score         # 試験用の文で、今のモデルの誤りを数える

scan が数えるもの（見出しは Sudachi の正規化表記）
  本       samples/ptk*.txt（実際の本）でひらがな書きされた回数
  学習     basic_raw.tsv でひらがな書きされた回数
  試行     basic_raw.tsv の漢字書きを、1か所ずつひらがなに変えて読ませた回数（上限 TRIALS）
  崩れ     そのうち、元の文では出なかったマスあけの誤りが出た回数

make は dataset/hiraku_candidates.tsv を読み、数の欄を埋め直して例文を書く。人が決めるのは
左の5列（見出し・ひらがな・扱い・区分・理由）で、書き直して make し直せば例文も変わる。
「ひらがな」は変えたあとの書き出しの条件（実 を じつ に限る、など）。「扱い」は
  足す     例文を dataset/sample_sentences_hiraku_01.tsv（原文＋読みの行と点字の行が交互）へ。
           同じ語の別の文を dataset/hiraku_test.tsv（試験用・学習には入れない）へ
  試験だけ dataset/hiraku_test.tsv へ（足していない語に悪い影響が出ないかを見る）
  その他   何もしない

basic_raw.tsv は読むだけで、書き換えない。
"""

import glob
import importlib.util
import io
import os
import re
import sys
from collections import Counter, defaultdict

from _paths import DATASET, ROOT, SCRIPT_DIR, SP, predictor

_spec = importlib.util.spec_from_file_location(
    "draft_annotation", os.path.join(SCRIPT_DIR, "11_draft_annotation.py")
)
draft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(draft)

from sudachipy import Dictionary, SplitMode  # noqa: E402

RAW = os.path.join(DATASET, "basic_raw.tsv")
SCAN = os.path.join(SP, "open_scan.tsv")
CANDIDATES = os.path.join(DATASET, "hiraku_candidates.tsv")
OUT = os.path.join(DATASET, "sample_sentences_hiraku_01.tsv")
TEST = os.path.join(DATASET, "hiraku_test.tsv")

TRIALS = 30  # 1語あたり試す回数の上限
TRAIN_PER_WORD = {"本": 4, "一般": 3}  # 「足す」の語1つあたりの例文（区分ごと）
TEST_PER_WORD = 3  # 試験用の文

# ひらがなにすると不自然になる所（固有名詞の一部など）。例文を読んで見つけたら足す
EXCLUDE = ("甲州法度之次第", "案内上手", "喋り上手", "教え上手", "料理上手")

KANJI = re.compile(r"[一-鿿々]")
HIRA = re.compile(r"[ぁ-ゖー]+")
POS = ("名詞", "動詞", "形容詞", "副詞", "形状詞", "代名詞", "連体詞", "接続詞")
VOWEL = {}
for _row in (
    "アイウエオ カキクケコ ガギグゲゴ サシスセソ ザジズゼゾ タチツテト ダヂヅデド "
    "ナニヌネノ ハヒフヘホ バビブベボ パピプペポ マミムメモ ラリルレロ"
).split():
    VOWEL.update(zip(_row, "あいうえお"))
VOWEL.update(zip("ヤユヨワャュョ", "あうおああうお"))

tokenizer = Dictionary(dict="full").tokenizer()


def to_hiragana(reading: str) -> str | None:
    """注釈の読みを、ひらがなの書き方に戻す（コー → こう、キョー → きょう）。"""
    out = []
    prev = ""
    for c in reading:
        if c == "ー":
            if prev not in VOWEL:
                return None
            v = VOWEL[prev]
            out.append("う" if v == "お" else v)
        elif "ァ" <= c <= "ヴ":
            out.append(chr(ord(c) - 0x60))
            prev = c
        else:
            return None
    return "".join(out)


class Row:
    """basic_raw.tsv の1行。units[i] の読みが readings[i]、spaces は直前にマスあけが入る番号。"""

    def __init__(self, no: int, source: str, reading: str):
        self.no = no
        self.source = source
        self.units = draft.raw_units(source)
        self.readings, self.spaces = draft.parse_segment(reading)
        self.ok = len(self.units) == len(self.readings)
        self.plain = re.sub(r"[{}\[\]]", "", source)
        self.starts = [0]
        for u in self.units:
            self.starts.append(self.starts[-1] + len(u))
        self.ok = self.ok and self.starts[-1] == len(self.plain)
        # 印（{} []）を除いた位置 → 原文の位置
        self.to_source = [i for i, c in enumerate(source) if c not in "{}[]"] + [
            len(source)
        ]

    def words(self):
        """ひらがなに変えられる語を (正規化表記, 品詞, 開始番号, 終了番号) で返す。

        変えたあと、マスあけからマスあけまでがすべてひらがなになるものだけ。複合語の
        一部だけをひらがなにした不自然な書き方（「はなし合い」）は作らない。
        """
        index = {p: i for i, p in enumerate(self.starts)}
        for m in tokenizer.tokenize(self.plain, SplitMode.C):
            if not KANJI.search(m.surface()) or m.part_of_speech()[0] not in POS:
                continue
            if m.part_of_speech()[1] in ("固有名詞", "数詞"):
                continue
            a, b = index.get(m.begin()), index.get(m.end())
            if a is None or b is None or any(i in self.spaces for i in range(a + 1, b)):
                continue
            if (
                a
                and a not in self.spaces
                and re.match(
                    r"[ぁ-ヺー一-鿿々A-Za-z0-9０-９Ａ-Ｚａ-ｚ]", self.units[a - 1]
                )
            ):
                continue
            end = b
            while (
                end < len(self.units)
                and end not in self.spaces
                and HIRA.fullmatch(self.units[end])
            ):
                end += 1
            if (
                end < len(self.units)
                and end not in self.spaces
                and re.match(r"[ァ-ヺ一-鿿々A-Za-z0-9０-９]", self.units[end])
            ):
                continue
            if any(
                c in "{}[]"
                for c in self.source[
                    self.to_source[m.begin()] : self.to_source[m.end() - 1]
                ]
            ):
                continue
            yield m.normalized_form(), m.part_of_speech()[0], a, b

    def opened(self, a: int, b: int):
        """units[a:b] の漢字をひらがなに変えた行を作る。できなければ None。"""
        units: list[str] = []
        readings: list[str] = []
        for u, r in zip(self.units[a:b], self.readings[a:b]):
            if HIRA.fullmatch(u):
                units.append(u)
                readings.append(r)
                continue
            h = to_hiragana(r.strip("_"))
            if not h:
                return None
            p = 0
            blocks = [blk for _, blk in draft.blocks_of(h)]
            if "".join(blocks) != h:
                return None
            for blk in blocks:
                units.append(blk)
                readings.append(r[p : p + len(blk)])
                p += len(blk)
        word = "".join(units)
        # 漢字1字ずつの読みをつないだ結果、拗音や長音の切れ目がずれないか確かめる
        if [blk for _, blk in draft.blocks_of(word)] != units:
            return None
        d = len(units) - (b - a)
        s0 = self.to_source[self.starts[a]]
        s1 = self.to_source[self.starts[b] - 1] + 1
        spaces = {i if i <= a else i + d for i in self.spaces}
        line = draft.render(self.readings[:a] + readings + self.readings[b:], spaces)
        row = Row(self.no, self.source[:s0] + word + self.source[s1:], line)
        row.line = line
        row.word = word
        row.span = (a, a + len(units))
        return row if row.ok else None


def load_rows() -> list[Row]:
    rows = []
    with io.open(RAW, encoding="utf-8-sig") as f:
        for no, line in enumerate(f, 1):
            cols = line.rstrip("\r\n").split("\t")
            if line.startswith("#") or len(cols) < 2:
                continue
            row = Row(no, cols[0], cols[1])
            row.line = cols[1]
            if row.ok:
                rows.append(row)
    return rows


def wrong_spaces(model, row: Row) -> tuple[set[int], set[int]]:
    """(余分なマスあけ, 足りないマスあけ) を、直後のブロックの番号で返す。"""
    res = model.predict(row.plain)
    owner = [i for i, u in enumerate(row.units) for _ in u]
    got = set()
    pending = False
    last = -1
    for ch, src in zip(res.kana, res.kana_to_source):
        if ch == " ":
            pending = True
            continue
        if pending and owner[src] != last:
            got.add(owner[src])
        pending = False
        last = owner[src]
    gold = {i for i in row.spaces if i < len(row.units)}
    return got - gold, gold - got


def breaks(model, row: Row, new: Row, a: int, b: int, base=None) -> bool:
    """ひらがなに変えたことで、元の文には無かったマスあけの誤りが出たか。"""
    base = base or wrong_spaces(model, row)
    d = len(new.units) - len(row.units)
    for old, now in zip(base, wrong_spaces(model, new)):
        for i in now:
            if a < i < b + d:
                return True
            if (i if i <= a else i - d) not in old:
                return True
    return False


def hiragana_words(text: str) -> Counter:
    """ひらがなだけで書かれた語を、漢字を含む正規化表記で数える。"""
    out = Counter()
    for m in tokenizer.tokenize(text, SplitMode.C):
        if HIRA.fullmatch(m.surface()) and KANJI.search(m.normalized_form()):
            if m.part_of_speech()[0] in POS:
                out[m.normalized_form()] += 1
    return out


def scan() -> None:
    book = Counter()
    for path in sorted(glob.glob(os.path.join(ROOT, "samples", "ptk*.txt"))):
        with io.open(path, encoding="utf-8-sig") as f:
            for line in f:
                book += hiragana_words(line.strip())
    rows = load_rows()
    train = Counter()
    places = defaultdict(list)
    for row in rows:
        train += hiragana_words(row.plain)
        for lemma, pos, a, b in row.words():
            places[lemma, pos].append((row, a, b))
    model = predictor()
    base = {}
    lines = []
    for (lemma, pos), where in places.items():
        step = max(1, len(where) / TRIALS)
        tried = broken = 0
        forms = Counter()
        bad = Counter()
        for row, a, b in (where[int(i * step)] for i in range(min(TRIALS, len(where)))):
            new = row.opened(a, b)
            if new is None:
                continue
            if row.no not in base:
                base[row.no] = wrong_spaces(model, row)
            tried += 1
            forms[new.word] += 1
            if breaks(model, row, new, a, b, base[row.no]):
                broken += 1
                bad[new.word] += 1
        if tried:
            lines.append(
                (
                    lemma,
                    pos,
                    book[lemma],
                    train[lemma],
                    len(where),
                    tried,
                    broken,
                    forms,
                    bad,
                )
            )
    for lemma in book.keys() - {x[0] for x in lines}:
        lines.append(
            (lemma, "", book[lemma], train[lemma], 0, 0, 0, Counter(), Counter())
        )
    lines.sort(key=lambda x: (-x[2], -x[6]))
    with io.open(SCAN, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "見出し\t品詞\t本\t学習\t漢字書きの数\t試行\t崩れ\tひらがな\t崩れた形\n"
        )
        for lemma, pos, n, t, k, tried, broken, forms, bad in lines:
            show = lambda c: " ".join(f"{w}{v}" for w, v in c.most_common(5))
            f.write(
                f"{lemma}\t{pos}\t{n}\t{t}\t{k}\t{tried}\t{broken}\t{show(forms)}\t{show(bad)}\n"
            )
    print(f"{len(rows):,} 文 / {len(lines):,} 語 → {SCAN}")


class Candidate:
    """候補一覧の1行。見出しは「早い・速い」のように複数書ける。"""

    def __init__(self, cols: list[str]):
        self.lemma, self.kana, self.use, self.group, self.note = cols[:5]
        self.lemmas = self.lemma.split("・")
        self.places = []  # (元の行, 変えた行, 開始番号, 終了番号)
        self.broken = {}  # places の番号 → 崩れたか
        self.book = self.split = self.train = 0
        self.lines: list[int] = []  # OUT の行番号


def count_hiragana(cands: list[Candidate], model, rows: list[Row]) -> None:
    """本と学習データでひらがな書きされた回数と、本で語の途中が切れる回数を数える。"""
    by_lemma = defaultdict(list)
    for c in cands:
        for lemma in c.lemmas:
            by_lemma[lemma].append(c)

    def hits(text):
        for m in tokenizer.tokenize(text, SplitMode.C):
            if HIRA.fullmatch(m.surface()):
                for c in by_lemma.get(m.normalized_form(), ()):
                    if m.surface().startswith(c.kana):
                        yield c, m

    for path in sorted(glob.glob(os.path.join(ROOT, "samples", "ptk*.txt"))):
        with io.open(path, encoding="utf-8-sig") as f:
            for text in re.split(r"(?<=[。\n])", f.read()):
                text = text.strip()
                found = list(hits(text))
                if not found:
                    continue
                res = model.predict(text)
                spaces = set()
                pending = False
                for ch, src in zip(res.kana, res.kana_to_source):
                    if ch != " " and pending:
                        spaces.add(src)
                    pending = ch == " "
                for c, m in found:
                    c.book += 1
                    c.split += any(
                        i in spaces for i in range(m.begin() + 1, m.end())
                    )
    for row in rows:
        for c, _ in hits(row.plain):
            c.train += 1


def pick(c: Candidate, n: int, used: set[int]) -> list[int]:
    """崩れた所を先に、語形・前後の文字・文の中の位置が重ならないように n 文選ぶ。"""
    chosen: list[int] = []
    seen: set = set()
    while len(chosen) < n:
        best = None
        for i, (row, new, a, b) in enumerate(c.places):
            if row.no in used or i not in c.broken or len(new.plain) < 40:
                continue
            end = new.span[1]
            where = new.starts[a] / len(new.plain)
            keys = {
                ("形", new.word),
                ("前", new.plain[max(0, new.starts[a] - 1) : new.starts[a]]),
                ("後", new.plain[new.starts[end] : new.starts[end] + 2]),
                ("位置", 0 if a == 0 else 2 if where > 0.7 else 1),
            }
            score = (3 * c.broken[i] + len(keys - seen), len(new.plain) >= 50, -i)
            if best is None or score > best[0]:
                best = (score, i, keys)
        if best is None:
            break
        _, i, keys = best
        chosen.append(i)
        seen |= keys
        used.add(c.places[i][0].no)
    return chosen


def make() -> None:
    import momors_py

    with io.open(CANDIDATES, encoding="utf-8-sig") as f:
        cols = [line.rstrip("\r\n").split("\t") for line in f if line.strip()]
    cands = [Candidate(x) for x in cols if not x[0].startswith(("#", "見出し"))]
    rows = load_rows()
    model = predictor()
    count_hiragana(cands, model, rows)
    by_lemma = defaultdict(list)
    for c in cands:
        for lemma in c.lemmas:
            by_lemma[lemma].append(c)
    for row in rows:
        if any(x in row.plain for x in EXCLUDE):
            continue
        for lemma, _, a, b in row.words():
            for c in by_lemma.get(lemma, ()):
                new = row.opened(a, b)
                if new is not None and new.word.startswith(c.kana):
                    c.places.append((row, new, a, b))
    base = {}
    for c in cands:
        step = max(1, len(c.places) / 60)
        for k in range(min(60, len(c.places))):
            i = int(k * step)
            row, new, a, b = c.places[i]
            if row.no not in base:
                base[row.no] = wrong_spaces(model, row)
            c.broken[i] = breaks(model, row, new, a, b, base[row.no])

    used: set[int] = set()
    train, test = {}, {}
    for c in sorted(cands, key=lambda c: len(c.places)):  # 文の少ない語から選ぶ
        if c.use == "足す":
            train[c] = pick(c, TRAIN_PER_WORD[c.group], used)
        if c.use in ("足す", "試験だけ"):
            test[c] = pick(c, TEST_PER_WORD, used)

    translator = momors_py.BrailleTranslator()
    n = 0
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for c in cands:
            for i in train.get(c, ()):
                new = c.places[i][1]
                braille = translator.translate_japanese(draft.to_kana(new.line)).braille
                f.write(f"{new.source}\t{new.line}\n{braille}\n")
                c.lines.append(2 * n + 1)
                n += 1
    k = 0
    with io.open(TEST, "w", encoding="utf-8", newline="\n") as f:
        f.write("# 試験用。学習には入れない。 原文\t読み\t語\t扱い\tbasic_raw の行\n")
        for c in cands:
            for i in test.get(c, ()):
                row, new, _, _ = c.places[i]
                f.write(f"{new.source}\t{new.line}\t{c.lemma}\t{c.use}\t{row.no}\n")
                k += 1
    with io.open(CANDIDATES, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "見出し\tひらがな\t扱い\t区分\t理由\t本の回数\t本で語中が切れた回数\t学習データの回数"
            "\t試した回数\t崩れた回数\t崩れた割合\t例文の行\n"
        )
        for c in cands:
            tried, bad = len(c.broken), sum(c.broken.values())
            rate = f"{100 * bad / tried:.0f}%" if tried else ""
            at = " ".join(map(str, c.lines))
            f.write(
                f"{c.lemma}\t{c.kana}\t{c.use}\t{c.group}\t{c.note}\t{c.book}\t{c.split}"
                f"\t{c.train}\t{tried}\t{bad}\t{rate}\t{at}\n"
            )
    print(f"候補 {len(cands)} 語 / 例文 {n} 文 → {OUT} / 試験 {k} 文 → {TEST}")


def score() -> None:
    """試験用の文を読ませ、マスあけの誤りを扱いごとに数える（別のモデルは MOMO_MODEL_FILE で）。"""
    model = predictor()
    total = defaultdict(lambda: [0, 0, 0])
    with io.open(TEST, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            source, reading, _, use = line.rstrip("\n").split("\t")[:4]
            extra, missing = wrong_spaces(model, Row(0, source, reading))
            t = total[use]
            t[0] += 1
            t[1] += bool(extra or missing)
            t[2] += len(extra) + len(missing)
    for use, (n, bad, errors) in total.items():
        print(f"{use}: {n} 文 / マスあけを誤った文 {bad}（{100 * bad / n:.0f}%）/ 誤り {errors}")


if __name__ == "__main__" and len(sys.argv) > 1:
    {"scan": scan, "make": make, "score": score}[sys.argv[1]]()
