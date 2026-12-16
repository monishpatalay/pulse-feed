#!/usr/bin/env bash
# macOS only. torch, faiss-cpu and scikit-learn wheels each bundle their own libomp, and LightGBM
# links Homebrew's. Two OpenMP runtimes in one process abort (OMP Error #15) or segfault. This
# points every bundled copy at Homebrew's libomp so the process loads exactly one runtime.
# Idempotent; originals are kept as *.orig. Undo with: uv sync --reinstall
set -euo pipefail
[ "$(uname)" = "Darwin" ] || exit 0
BREW_OMP="$(brew --prefix libomp 2>/dev/null)/lib/libomp.dylib"
if [ ! -f "$BREW_OMP" ]; then
  echo "libomp not found. Run: brew install libomp" >&2
  exit 1
fi
SP="$(cd "$(dirname "$0")/../backend" && uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
for f in "$SP"/torch/lib/libomp.dylib "$SP"/faiss/.dylibs/libomp.dylib "$SP"/sklearn/.dylibs/libomp.dylib; do
  [ -e "$f" ] || continue
  [ -L "$f" ] && continue
  mv "$f" "$f.orig"
  ln -s "$BREW_OMP" "$f"
  echo "linked $(basename "$(dirname "$(dirname "$f")")")/... -> $BREW_OMP"
done
