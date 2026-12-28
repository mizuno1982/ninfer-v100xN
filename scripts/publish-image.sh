#!/usr/bin/env bash
# Build the ninfer-v100xN runtime image from the repo Dockerfile and push it to
# ghcr with a version tag and a floating sm70 tag. Run on a host whose docker is
# already logged into ghcr.io (docker login ghcr.io). The repo root is resolved
# from this script's location, so it can be invoked from anywhere.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION=$(sed -n 's/^version=\(.*\)/\1/p' "$ROOT/VERSION")
[ -n "$VERSION" ] || { echo "error: no version= line in VERSION" >&2; exit 1; }
IMAGE="ghcr.io/mizuno1982/ninfer-v100xN"
FLOAT_TAG="sm70"
echo "==> building $IMAGE:$VERSION (+ $FLOAT_TAG) from $ROOT"
docker build -t "$IMAGE:$VERSION" -t "$IMAGE:$FLOAT_TAG" -f "$ROOT/Dockerfile" "$ROOT"
echo "==> pushing $IMAGE:$VERSION and $IMAGE:$FLOAT_TAG"
docker push "$IMAGE:$VERSION"
docker push "$IMAGE:$FLOAT_TAG"
echo "==> done"
docker image inspect --format "{{index .RepoDigests 0}}" "$IMAGE:$VERSION" || true