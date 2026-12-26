#!/usr/bin/env python3
"""Copy docs/ to site-anonymous/ without anything that names the authors, for blind review.

    python3 scripts/anonymous_site.py

Upload the site-anonymous folder, never this repository (its history names the authors). The script
stops if it cannot make a replacement or still finds an identifying word in any file.
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "docs", ROOT / "site-anonymous"
WORDS = rb"mateus|vieira|silveira|adaime|borba|oliveira|mackenzie|mackpesquisa|habdig|zenodo|lee_filter|/users/|@gmail"

if OUT.exists():
    shutil.rmtree(OUT)  # only ever written by this script
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns("README.md", ".*"))

page = OUT / "index.html"
html = page.read_text()
for old, new in (
    (r"</cite>, Mateus [^<]*</p>", "</cite>. Authors omitted for blind review.</p>"),
    (r"\n *<p>The directional windows come from .*?</p>", ""),
    (r"(<title>)", r'<meta name="robots" content="noindex, nofollow">\n\1'),
):
    html, n = re.subn(old, new, html, flags=re.S)
    if n != 1:
        sys.exit(f"{old!r} matched {n} times: update this script to the new text of index.html")
page.write_text(html)

files = [f for f in OUT.rglob("*") if f.is_file()]
bad = [f"{f.relative_to(OUT)}: {m.group().decode()}" for f in files if f.suffix not in (".webp", ".bin")
       for m in re.finditer(WORDS, f.read_bytes(), re.I)]
bad += [f"{f.relative_to(OUT)}: image metadata" for f in files if f.suffix == ".webp"
        and re.search(rb"EXIF|XMP ", f.read_bytes()[12:64])]
if bad:
    sys.exit("identifying content left:\n" + "\n".join(bad))
print(f"{OUT}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB, largest {max(f.stat().st_size for f in files) / 1e6:.1f} MB, no identifying words")
