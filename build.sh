#!/usr/bin/env bash
# Build everything: the paper's numbers, the site, and the blind and full PDFs of the paper and of both
# supplements. The results go to build/; docs/ and site-anonymous/ are the two versions of the site.
#
#   ./build.sh          everything (1 to 2 minutes)
#   ./build.sh --fast   the same, but keeps the scene images and statistics already in docs/
#   ./build.sh --pdf    only the PDFs, from the numbers and tables already generated
#
# The data steps read ../experiments and ../lee_filter. PY=... chooses another Python (numpy, matplotlib,
# Pillow, rasterio, h5py, scipy and insar_phase_filter). It does not run the benchmarks, commit or publish.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT=$PWD
PY=${PY:-$ROOT/../lee_filter/binds/python/.env/bin/python}
OUT=$ROOT/build LOG=$ROOT/build/log TMP=$ROOT/build/tmp
WORDS='mateus|vieira|silveira|adaime|borba|mackenzie|mackpesquisa|habdig|zenodo|lee_filter|/users/'

mode=all
case "${1:-}" in
  "") ;;
  --fast) mode=fast ;;
  --pdf) mode=pdf ;;
  -h|--help) sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 0 ;;
  *) echo "unknown option: $1 (see ./build.sh --help)" >&2; exit 2 ;;
esac

need() { command -v "$1" >/dev/null || { echo "missing program: $1" >&2; exit 1; }; }
need latexmk; need pdftotext; need pdfinfo
if [ $mode != pdf ]; then
  [ -x "$PY" ] || { echo "Python not found: $PY (set PY=...)" >&2; exit 1; }
  for d in ../experiments/results ../lee_filter; do [ -d "$d" ] || { echo "missing folder: $d (use --pdf without it)" >&2; exit 1; }; done
fi
if [ $mode = pdf ]; then
  [ -f supplement/generated/values.tex ] || { echo "missing supplement/generated: run python3 scripts/build_supplement.py first (needs numpy, matplotlib, Pillow)" >&2; exit 1; }
  [ -f supplement/generated-benchmarks/values.tex ] || { echo "missing supplement/generated-benchmarks: run ./build.sh --fast first (needs ../experiments)" >&2; exit 1; }
fi
mkdir -p "$OUT" "$LOG" "$TMP"
export SOURCE_DATE_EPOCH=$(date +%s) # PDF dates in UTC: the local time zone would hint at the authors

# run NAME COMMAND...: output to build/log/NAME.log, shown only if it fails
run() {
  local name=$1 t=$SECONDS; shift
  if "$@" >"$LOG/$name.log" 2>&1; then echo "  ok      $name ($((SECONDS - t)) s)"
  else echo "  FAILED  $name, see build/log/$name.log:"; tail -n 15 "$LOG/$name.log" | sed 's/^/          /'; return 1; fi
}
# together: wait for the jobs started with &, and stop if one failed
pids=()
together() { local bad=0 p; for p in "${pids[@]}"; do wait "$p" || bad=1; done; pids=(); [ $bad = 0 ] || exit 1; }

# pdf NAME FOLDER SOURCE VERSION: SOURCE compiled in FOLDER with the blind review switch set, to build/NAME-VERSION.pdf
pdf() {
  local job=$1-$4 on=true; [ "$4" = blind ] || on=false
  rm -f "$OUT/$job.pdf" # a failed build leaves no old PDF behind
  cd "$ROOT/$2"
  sed -E "s/^%?\\\\blindreview(true|false)[[:space:]]*$/\\\\blindreview$on/" "$3" > "$TMP/$job.tex"
  TEXINPUTS=".:$ROOT:" BIBINPUTS="$ROOT:" BSTINPUTS="$ROOT:" \
    latexmk -g -pdf -interaction=nonstopmode -halt-on-error -outdir="$TMP" "$TMP/$job.tex" || return 1
  if grep -E 'undefined (references|citations)|(Reference|Citation) .* undefined' "$TMP/$job.log"; then return 1; fi
  if [ "$4" = blind ]; then # the text and the properties must not name the authors
    { pdftotext "$TMP/$job.pdf" - > "$TMP/$job.txt" && pdfinfo "$TMP/$job.pdf" > "$TMP/$job.info"; } || return 1
    # the references may cite the authors' published papers, as any other work
    if sed -E 's/Anderson A\. De Borba, Joselito E\. De Ara[^ ,]*jo//' "$TMP/$job.txt" "$TMP/$job.info" | grep -iE "$WORDS"; then
      echo "the blind version names the authors (above)"; return 1
    fi
  fi
  cp "$TMP/$job.pdf" "$OUT/$job.pdf"
}

if [ $mode != pdf ]; then
  echo "Numbers and site"
  run numbers "$PY" scripts/numbers.py
  if [ $mode = all ]; then run site "$PY" scripts/build_site.py; else run site "$PY" scripts/build_site.py --data; fi
  echo "Anonymous site and supplement tables"
  run anonymous-site "$PY" scripts/anonymous_site.py & pids+=($!)
  run supplement-figures "$PY" scripts/build_supplement.py & pids+=($!)
  run benchmark-tables "$PY" scripts/build_benchmarks.py & pids+=($!)
  together
fi

echo "PDFs"
for v in blind full; do
  run "paper-$v" pdf paper . MACIexample-english.tex $v & pids+=($!)
  run "supplement-$v" pdf supplement supplement supplement.tex $v & pids+=($!)
  run "benchmarks-$v" pdf benchmarks supplement benchmarks.tex $v & pids+=($!)
done
together
[ ! -f supplement/benchmark-data.zip ] || cp supplement/benchmark-data.zip "$OUT/"
rm -rf "$TMP"

echo
echo "In build/ (the blind versions were searched for the authors' names):"
for f in "$OUT"/*.pdf; do printf '  %-24s %3s pages  %s\n' "$(basename "$f")" "$(pdfinfo "$f" | awk '/^Pages/{print $2}')" "$(du -h "$f" | cut -f1)"; done
[ ! -f "$OUT/benchmark-data.zip" ] || echo "  benchmark-data.zip"
pages=$(pdfinfo "$OUT/paper-blind.pdf" | awk '/^Pages/{print $2}')
[ "$pages" -le 4 ] || echo "WARNING: the paper has $pages pages, the limit is 4"
[ "$(wc -c < "$OUT/paper-blind.pdf")" -le 2000000 ] || echo "WARNING: the paper is over the 2 MB limit"
echo "Site: docs/ (with names) and site-anonymous/"
