"""JSUT の人手のラベルを物差しに、アクセントの推定を比べる。

    uv run --no-project --python 3.13 --with "pyopenjtalk-plus[onnxruntime]" \
        python trainer/momo-accent-train/01_compare.py --work <作業用のフォルダー>

比べるのは、読みが人手のラベルと一致した文だけ。JSUT のラベルは評価だけに使い、学習には使わない。
Mecari は JSUT のラベルを学習しているとみられるので、その点数は精度の証拠にならない（README.md）。
推定の結果は --work に置き、次からはそれを使う（作り直すときは消す）。
"""

import argparse
import re
import subprocess
from pathlib import Path

import accent_lib as lib

ROOT = Path(__file__).resolve().parents[2]
MARKER = "ア。"  # momo-speech の出力で、文の区切りにする行


def load_gold(folder: Path) -> list[tuple[str, str, list[lib.Phrase]]]:
    out = []
    skipped = 0
    name = text = None
    for line in (folder / "text_kana/basic5000.yaml").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"(BASIC5000_\d+):", line):
            name = m[1]
        elif line.startswith("  text_level0: "):
            text = line.split(": ", 1)[1]
        elif line.startswith("  kana_level3: "):
            label = (folder / f"labels/basic5000/{name}.lab").read_text(encoding="utf-8")
            phrases = lib.from_label(label.splitlines(), line.split(": ", 1)[1])
            if phrases:
                out.append((name, text, phrases))
            else:
                skipped += 1
    print(f"人手のラベル {len(out)} 文（拍の数が読みと合わず除いた文 {skipped}）")
    return out


def run_speech(texts: list[str], exe: str, model: str, wav: Path, extra: list[str]):
    done = subprocess.run(
        [exe, "--model-file", model, "--quote-pause", "0", "-o", str(wav), *extra],
        input="".join(f"{t}\n{MARKER}\n" for t in texts),
        capture_output=True, encoding="utf-8", check=True,
    )
    wav.unlink(missing_ok=True)
    out = [[]]
    for line in done.stdout.splitlines():
        if line == MARKER:
            out.append([])
        elif line.startswith("  "):
            out[-1].append(line.strip())
    # 印の文も「ア'」と表示されるので、次の文の先頭から除く。
    rows = [out[0]] + [rows[1:] for rows in out[1:-1]]
    assert len(rows) == len(texts), (len(rows), len(texts))
    return [lib.from_marks("|".join(r)) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--jsut", type=Path, default=Path("D:/ThirdParty/jsut-label"))
    ap.add_argument("--mecari", default="D:/ThirdParty/mecari-runtime")
    ap.add_argument("--exe", default=str(ROOT / "momors/target/release/momo-speech.exe"))
    ap.add_argument("--model", default=str(ROOT / "dataset/braille_basic_large.mbm"))
    ap.add_argument("--examples", type=int, default=0, help="食い違いの例を表示する数")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    data = load_gold(args.jsut)
    texts = [text for _, text, _ in data]
    gold = [phrases for *_, phrases in data]
    systems = {
        "Koyori": lambda: run_speech(texts, args.exe, args.model, args.work / "tmp.wav", ["--accent", "nano"]),
        "OpenJTalk": lambda: lib.openjtalk(texts),
        "Mecari": lambda: lib.mecari(texts, args.mecari),
    }
    results = {}
    for name, run in systems.items():
        cache = args.work / f"{name}.txt"
        if not cache.exists():
            cache.write_text("\n".join(map(lib.marks, run())) + "\n", encoding="utf-8")
        results[name] = [lib.from_marks(x) for x in cache.read_text(encoding="utf-8").splitlines()]

    ok = {
        name: [lib.moras_of(g) == lib.moras_of(p) for g, p in zip(gold, guess)]
        for name, guess in results.items()
    }
    for name, flags in ok.items():
        print(f"{name}: 読みが一致した文 {sum(flags)}")
    common = [i for i in range(len(gold)) if all(flags[i] for flags in ok.values())]
    print(f"\n全部の読みが一致した {len(common)} 文で比べる")
    table = {
        name: lib.score([gold[i] for i in common], [guess[i] for i in common])
        for name, guess in results.items()
    }
    for key in next(iter(table.values())):
        print(f"  {key}: " + "、".join(f"{n} {100 * t[key]:.1f}%" for n, t in table.items()))
    for i in [i for i in common if lib.spans(results["Mecari"][i]) != lib.spans(gold[i])][: args.examples]:
        print(f"\n{texts[i]}\n  人手   {lib.marks(gold[i])}")
        for name, guess in results.items():
            print(f"  {name} {lib.marks(guess[i])}")


if __name__ == "__main__":
    main()
