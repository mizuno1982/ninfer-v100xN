#!/usr/bin/env bash
# Build the ninfer-v100xN runtime image from the repo Dockerfile and push it to
# ghcr with a version tag and a floating sm70 tag. Run on a host whose docker is
# already logged into ghcr.io (docker login ghcr.io). The repo root is resolved
# from this script's location, so it can be invoked from anywhere.
#
# The ghcr repository name is all-lowercase: a registry repository with an
# uppercase character is rejected by docker before any upload happens.
#
# A plain `docker push` of this image times out while committing the large
# layers: the binaries are ~530 MB each and the registry refuses blob uploads
# larger than 4 MiB, so the client has to split them and re-try a commit that
# outlives the default HTTP timeout. When that happens the script uploads the
# missing blobs itself in 4 MiB chunks and then lets docker push finish the
# manifest.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION=$(sed -n 's/^version=\(.*\)/\1/p' "$ROOT/VERSION")
[ -n "$VERSION" ] || { echo "error: no version= line in VERSION" >&2; exit 1; }
IMAGE="ghcr.io/mizuno1982/ninfer-v100xn"
FLOAT_TAG="sm70"
REPO="mizuno1982/ninfer-v100xn"

echo "==> building $IMAGE:$VERSION (+ $FLOAT_TAG) from $ROOT"
docker build -t "$IMAGE:$VERSION" -t "$IMAGE:$FLOAT_TAG" -f "$ROOT/Dockerfile" "$ROOT"

echo "==> pushing $IMAGE:$VERSION and $IMAGE:$FLOAT_TAG"
if ! docker push "$IMAGE:$VERSION"; then
  echo "==> push failed; retrying with the chunked blob uploader" >&2
  "$(dirname "${BASH_SOURCE[0]}")/push-ghcr-blobs.sh" "$IMAGE:$VERSION" "$REPO"
  docker push "$IMAGE:$VERSION"
fi
docker push "$IMAGE:$FLOAT_TAG"
echo "==> done"
docker image inspect --format "{{index .RepoDigests 0}}" "$IMAGE:$VERSION" || true
