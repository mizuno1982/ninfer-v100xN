#!/usr/bin/env bash
# Cut a ninfer-v100xN release: tag the current HEAD with the VERSION version and
# push master + the tag to origin. The GitHub Release itself is created from the
# pushed tag (GitHub UI / API / DSH release tooling) -- this script only does the
# git side so it works without a GitHub token on the build host.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VERSION=$(sed -n 's/^version=\(.*\)/\1/p' VERSION)
[ -n "$VERSION" ] || { echo "error: no version= line in VERSION" >&2; exit 1; }
BRANCH=$(git rev-parse --abbrev-ref HEAD)
if git rev-parse -q --verify "refs/tags/$VERSION" >/dev/null; then
  echo "tag $VERSION already exists; skipping tag creation"
else
  git tag "$VERSION"
  echo "created tag $VERSION at $(git rev-parse --short HEAD)"
fi
git push origin "$BRANCH"
git push origin "$VERSION"
echo
echo "pushed $BRANCH + $VERSION to origin."
echo "next: create the GitHub Release from tag $VERSION, then run scripts/publish-image.sh"