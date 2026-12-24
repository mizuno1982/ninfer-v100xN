#!/usr/bin/env bash
# 看当前跑的是哪一套（现网 / standby / 都没跑）
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
set -a; . ./.env; set +a
KEY="${NINFER_API_KEY:-}"

for name in ninfer-all-Qwen4 ninfer-1208-standby; do
  if docker ps --format '{{.Names}}' | grep -qx "$name"; then
    echo "[运行中] $name"
    docker ps --filter "name=$name" --format '        {{.Image}} | {{.Status}} | {{.Command}}' | cut -c1-160
  elif docker ps -a --format '{{.Names}}' | grep -qx "$name"; then
    echo "[已停止] $name"
  else
    echo "[不存在] $name"
  fi
done

echo
echo "服务探测（端口 ${NINFER_PORT:-8080}，两套共用）："
code=$(curl -s -o /tmp/ninfer_models.json -w '%{http_code}' -m 5 \
    -H "Authorization: Bearer $KEY" "http://127.0.0.1:${NINFER_PORT:-8080}/v1/models") || code="000"
if [ "$code" = "200" ]; then
  served=$(sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' /tmp/ninfer_models.json | head -1)
  case "$served" in
    Qwen4-35B-A3B-NVFP4-MTP1208) echo "    ${NINFER_PORT:-8080} → HTTP 200，在线的是【1208 standby / NVFP4+MTP1208】（model id: $served）" ;;
    Qwen4-35B-A3B-UD-IQ4_XS)    echo "    ${NINFER_PORT:-8080} → HTTP 200，在线的是【现网 v3 / IQ4_XS】（model id: $served）" ;;
    *)                          echo "    ${NINFER_PORT:-8080} → HTTP 200（model id: $served）" ;;
  esac
elif [ "$code" = "000" ]; then
  echo "    ${NINFER_PORT:-8080} → 无服务（两套都没在运行）"
else
  echo "    ${NINFER_PORT:-8080} → HTTP $code"
fi

echo
nvidia-smi --query-gpu=index,memory.used,memory.total,clocks.sm,temperature.gpu --format=csv,noheader | sed 's/^/    GPU /'
free -g | sed 's/^/    MEM /'
echo
echo "现网参数（读自 /data/docker-compose/ninfer-all-qwen4/docker-compose.yml）："
awk '/^[[:space:]]*-[[:space:]]+--(max-context|max-concurrency|draft-tokens|kv-resident|kv-dtype|prefill-chunk|vision-residency)[[:space:]]*$/ {
       f=$NF; if (getline v > 0) { gsub(/[",]/,"",v); gsub(/^[[:space:]]*-[[:space:]]*/,"",v); gsub(/^[[:space:]]+|[[:space:]]+$/,"",v); printf "    %s = %s\n", f, v }
     }' /data/docker-compose/ninfer-all-qwen4/docker-compose.yml 2>/dev/null || echo "    (读不到)"

echo
echo "standby 实际启动参数（读自运行中容器的 args，容器实况）："
if docker ps --format '{{.Names}}' | grep -qx ninfer-1208-standby; then
  docker inspect ninfer-1208-standby --format '{{json .Args}}' | python3 -c '
import json, sys
a = json.load(sys.stdin)
want = ["--max-context", "--max-concurrency", "--draft-tokens", "--spec", "--kv-dtype",
        "--vision", "--vision-device", "--vision-max-tokens", "--media-preprocess-threads"]
i = 0
while i < len(a):
    f = a[i]
    if f in want:
        if f == "--vision":
            print("    --vision = 开启（视觉塔在工件里，可直接看图）")
            i += 1
            continue
        print("    %s = %s" % (f, a[i + 1] if i + 1 < len(a) else ""))
        i += 2
        continue
    i += 1
' 2>/dev/null || echo "    (解析失败)"
else
  echo "    (standby 未运行)"
fi
