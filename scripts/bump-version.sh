#!/usr/bin/env bash
# Bump the ninfer-v100xN change record after a fork change: increments `changes`,
# refreshes `last_change`, and prints the resulting build stamp. The next build's
# banner then reads "Ninfer-v100xN <version> build <stamp>".
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
F="$ROOT/VERSION"
[ -f "$F" ] || { echo "error: VERSION file not found at $F" >&2; exit 1; }
changes=$(sed -n 's/^changes=\([0-9]\+\).*/\1/p' "$F")
[ -n "$changes" ] || { echo "error: no changes= line in $F" >&2; exit 1; }
changes=$((changes + 1))
now=$(date +%Y-%m-%dT%H:%M:%S%:z)
sed -i "s/^changes=.*/changes=$changes/" "$F"
sed -i "s/^last_change=.*/last_change=$now/" "$F"
echo "Ninfer-v100xN build stamp: ${now:0:10}-$changes (change #$changes at $now)"