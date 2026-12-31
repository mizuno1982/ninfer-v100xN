#!/usr/bin/env bash
# Upload the layers a failed `docker push` could not commit to ghcr.
#
# `docker push` of the ninfer-v100xN image fails with "timeout awaiting
# response headers" while committing the large layers: the two binaries are
# ~530 MB each and ghcr rejects a blob upload larger than 4 MiB, so the client
# has to split the blob and re-issue a commit request that outlives the default
# HTTP timeout. Re-running `docker push` does not help -- it restarts the same
# upload and times out in the same place.
#
# This script uploads the missing blobs directly through the registry API in
# 4 MiB chunks, which the registry accepts, and then leaves the manifest to
# `docker push` (which succeeds once every blob exists).
#
# It reads the ghcr password from the docker config, so the host needs
# `docker login ghcr.io` to have been run. The image is read back from the local
# docker image store; nothing is downloaded from the network.
#
# Usage: push-ghcr-blobs.sh <image-ref> <repository>
set -euo pipefail

IMAGE_REF="${1:?usage: $0 <image-ref> <repository>}"
REPO="${2:?usage: $0 <image-ref> <repository>}"
BASE="https://ghcr.io"
CHUNK=4194304   # ghcr refuses blob upload chunks larger than 4 MiB
CT="application/octet-stream"
WORK=$(mktemp -d /tmp/ghcr-blobs-XXXXXX)
trap 'rm -rf "$WORK"' EXIT

CONFIG="${DOCKER_CONFIG:-$HOME/.docker}/config.json"
[ -f "$CONFIG" ] || { echo "error: no $CONFIG; run docker login ghcr.io first" >&2; exit 1; }

# Exchange the stored basic auth for a push-scoped registry token.
# The docker config stores the credentials as one base64 "user:password" blob
# under `auth`, and curl's -u wants that pair in plain text. Passing the
# base64 through makes curl read it as a user name with no password, so it
# prompts for one and the token request never carries credentials.
AUTH=$(python3 - "$CONFIG" <<'PY'
import base64, json, sys
cfg = json.load(open(sys.argv[1]))
entry = cfg.get("auths", {}).get("ghcr.io", {})
auth = entry.get("auth")
if auth:
    try:
        print(base64.b64decode(auth).decode("utf-8").rstrip("\n"))
    except Exception:
        print(auth)
else:
    print("%s:%s" % (entry.get("username", ""), entry.get("password", "")))
PY
)
[ -n "$AUTH" ] || { echo "error: no ghcr.io credentials in $CONFIG" >&2; exit 1; }
case "$AUTH" in
  *:*) ;;
  *) echo "error: ghcr.io credentials in $CONFIG are not a user:password pair" >&2; exit 1 ;;
esac
TOKEN_RESPONSE=$(curl -sS --max-time 60 -u "$AUTH" \
  "https://ghcr.io/token?scope=repository:${REPO}:pull,push&service=ghcr.io")
TOKEN=$(printf '%s' "$TOKEN_RESPONSE" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin).get("token",""))' 2>/dev/null)
[ -n "$TOKEN" ] || {
  echo "error: could not get a ghcr token: ${TOKEN_RESPONSE:0:200}" >&2
  exit 1
}

blob_exists() {
  curl -sS -o /dev/null -w '%{http_code}' -I -H "Authorization: Bearer $TOKEN" \
    "$BASE/v2/$REPO/blobs/sha256:$1"
}

upload_blob() {
  local file="$1" digest="$2" size offset end part resp code newloc session
  size=$(stat -c%s "$file")
  echo "--- blob $digest ($size bytes)"
  if [ "$(blob_exists "$digest")" = "200" ]; then
    echo "    already present"
    return 0
  fi
  session=$(curl -sS -D- -o /dev/null -X POST -H "Authorization: Bearer $TOKEN" \
    "$BASE/v2/$REPO/blobs/uploads/" | grep -i '^location:' | tr -d '\r' | awk '{print $2}')
  [ -n "$session" ] || { echo "    error: no upload session" >&2; return 1; }

  mkdir -p "$WORK/split"
  rm -f "$WORK"/split/part_*
  split -b "$CHUNK" -d "$file" "$WORK/split/part_"
  offset=0
  for part in $(ls "$WORK"/split/part_* | sort); do
    end=$((offset + $(stat -c%s "$part") - 1))
    resp=$(curl -sS --max-time 180 -D- -o "$WORK/resp.txt" -X PATCH \
      -H "Authorization: Bearer $TOKEN" \
      -H "Content-Type: $CT" \
      -H "Content-Range: $offset-$end" \
      --data-binary "@$part" \
      "$BASE$session" 2>&1)
    code=$(echo "$resp" | head -1 | awk '{print $2}')
    newloc=$(echo "$resp" | grep -i '^location:' | tr -d '\r' | awk '{print $2}')
    [ -n "$newloc" ] && session="$newloc"
    if [ "$code" != "202" ]; then
      echo "    error: chunk upload failed (http $code)" >&2
      head -c 300 "$WORK/resp.txt" >&2; echo >&2
      return 1
    fi
    offset=$((end + 1))
  done
  echo "    uploaded $offset/$size bytes"

  resp=$(curl -sS --max-time 300 -D- -o "$WORK/commit.txt" -X PUT \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: $CT" \
    "$BASE$session?digest=sha256:$digest" 2>&1)
  if echo "$resp" | head -1 | grep -q ' 201'; then
    echo "    committed"
    return 0
  fi
  echo "    error: commit failed" >&2
  echo "$resp" | head -5 >&2
  head -c 300 "$WORK/commit.txt" >&2; echo >&2
  return 1
}

# The layers docker could not commit are the compressed tarballs of the image.
# `docker save` writes them into blobs/sha256/<digest>, which is also the digest
# the registry stores them under.
SAVE="$WORK/image.tar"
docker save -o "$SAVE" "$IMAGE_REF"
tar tf "$SAVE" | grep '^blobs/sha256/' | sed 's|.*/||' | sort -u > "$WORK/digests.txt"
missing=0
while read -r digest; do
  [ -n "$digest" ] || continue
  if [ "$(blob_exists "$digest")" != "200" ]; then
    echo "missing blob $digest"
    tar xf "$SAVE" -C "$WORK" "blobs/sha256/$digest"
    upload_blob "$WORK/blobs/sha256/$digest" "$digest" || missing=1
  fi
done < "$WORK/digests.txt"

if [ "$missing" != "0" ]; then
  echo "error: some blobs could not be uploaded" >&2
  exit 1
fi
echo "all blobs present in $REPO; docker push can now publish the manifest"
