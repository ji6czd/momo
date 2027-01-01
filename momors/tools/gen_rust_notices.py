#!/usr/bin/env python3
"""配布する実行ファイルに組み込まれる、Rust のライブラリの権利表示を1つのファイルにまとめる。

    uv run --no-project tools/gen_rust_notices.py OUT CARGO_TREE_ARGS...

CARGO_TREE_ARGS は `cargo tree` にそのまま渡す（`-p momors-sapi --features momors-sapi/koyori` など）。
ビルドのときだけ使うライブラリは含めない。ライセンスの文書が見つからないライブラリがあれば止まる。
"""

import json
import re
import subprocess
import sys
from pathlib import Path

TARGET = "x86_64-pc-windows-msvc"
WORKSPACE = Path(__file__).resolve().parent.parent
DOCUMENT = re.compile(r"(licen[sc]e|copying|copyright|notice|unlicense)", re.I)
# どれかを選べるライブラリでは MIT を選ぶ。そのとき要らなくなる文書。
ALTERNATIVE = re.compile(r"(apache|unlicense|zlib|copying)", re.I)

STD = """\
Rust の標準ライブラリ（MIT OR Apache-2.0、https://github.com/rust-lang/rust）

Copyright (c) The Rust Project Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def cargo(*args: str) -> str:
    return subprocess.run(
        ["cargo", *args],
        cwd=WORKSPACE,
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout


def linked(tree_args: list[str]) -> set[tuple[str, str]]:
    """実行ファイルに組み込まれるライブラリの（名前, 版）。"""
    out = cargo(
        "tree", *tree_args, "--locked", "--target", TARGET,
        "-e", "normal,no-proc-macro", "--prefix", "none", "-f", "{p}",
    )  # fmt: skip
    found = set()
    for line in out.splitlines():
        if line.strip():
            name, version = line.split()[:2]
            found.add((name, version.removeprefix("v")))
    return found


def documents(package: dict) -> list[str]:
    root = Path(package["manifest_path"]).parent
    files = sorted(f for f in root.iterdir() if f.is_file() and DOCUMENT.search(f.name))
    if any("mit" in f.name.lower() for f in files):
        files = [f for f in files if not ALTERNATIVE.search(f.name)]
    return [f.read_text(encoding="utf-8").strip() for f in files]


def main() -> None:
    out, tree_args = Path(sys.argv[1]), sys.argv[2:]
    wanted = linked(tree_args)
    metadata = json.loads(
        cargo(
            "metadata", "--format-version", "1", "--locked", "--all-features",
            "--filter-platform", TARGET,
        )  # fmt: skip
    )
    found = {(p["name"], p["version"]): p for p in metadata["packages"]}
    if unknown := wanted - found.keys():
        sys.exit(f"cargo metadata に無いライブラリがあります: {sorted(unknown)}")
    # source が無いのは、このリポジトリのクレート。
    packages = [found[key] for key in wanted if found[key]["source"]]

    # 同じ文書を使うライブラリはまとめる。
    groups: dict[str, tuple[str, list[str]]] = {}
    missing = []
    for p in sorted(packages, key=lambda p: (p["name"], p["version"])):
        texts = documents(p)
        label = f"{p['name']} {p['version']}（{p['license']}、{p['repository']}）"
        if not texts:
            missing.append(label)
        for text in texts:
            groups.setdefault(" ".join(text.split()), (text, []))[1].append(label)
    if missing:
        sys.exit("ライセンスの文書が見つかりません:\n" + "\n".join(missing))

    line = "=" * 78
    parts = ["Momo に組み込まれている Rust のライブラリの権利表示です。\n", STD]
    parts += ["\n".join(labels) + f"\n\n{text}\n" for text, labels in groups.values()]
    out.write_text(f"\n{line}\n".join(parts), encoding="utf-8-sig", newline="\r\n")
    print(f"{out}: {len(packages)} libraries, {len(groups)} texts")


if __name__ == "__main__":
    main()
