#!/usr/bin/env bash
# ============================================================================
# 退出 1208 standby：停 standby（释放 GPU + 主机 RAM）→ 恢复现网 → 验活
#
#   ./down.sh
#
# 幂等：standby 没在跑也会直接把现网拉起来。
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROD_DIR=/data/docker-compose/ninfer-all-qwen4
STANDBY_NAME=ninfer-1208-standby
PROD_NAME=ninfer-all-Qwen4

cd "$HERE"
set -a; . ./.env; set +a
KEY="${NINFER_API_KEY:-}"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
wait_gpu_free() {
  local thr="${1:-800}" i u
  for i in $(seq 1 120); do
    u="$(gpu_used | paste -sd+ | bc)"
    if [ "${u:-999999}" -lt "$thr" ]; then return 0; fi
    sleep 2
  done
  return 1
}

# ---- 1. 停 standby ----
if docker ps --format '{{.Names}}' | grep -qx "$STANDBY_NAME"; then
  log "停 standby ..."
  docker compose down >/dev/null 2>&1 || docker stop -t 60 "$STANDBY_NAME" >/dev/null
elif docker ps -a --format '{{.Names}}' | grep -qx "$STANDBY_NAME"; then
  log "清理已停止的 standby 容器 ..."
  docker compose down >/dev/null 2>&1 || true
else
  log "standby 未在运行，跳过"
fi

log "等待显存与主机内存释放 ..."
wait_gpu_free 800 || log "!! 显存 4 分钟内未释放干净（当前 $(gpu_used | paste -sd' ' -) MiB）"

# ---- 2. 恢复现网 ----
if docker ps --format '{{.Names}}' | grep -qx "$PROD_NAME"; then
  log "现网已在运行，跳过启动"
else
  log "恢复现网 ..."
  cd "$PROD_DIR"
  docker compose up -d
  cd "$HERE"
fi

# ---- 3. 等就绪 ----
log "等待现网就绪（端口 8080，最长 5 分钟）..."
ok=0
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 \
      -H "Authorization: Bearer $KEY" "http://127.0.0.1:8080/v1/models" || echo 000)
  if [ "$code" = "200" ]; then ok=1; break; fi
  sleep 5
done

if [ "$ok" = "1" ]; then
  log "现网已恢复（HTTP 200）"
else
  log "!! 现网 5 分钟内未就绪，请人工检查：docker logs --tail 50 $PROD_NAME"
fi

docker ps --filter "name=$PROD_NAME" --format '    {{.Names}} | {{.Image}} | {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,clocks.sm,temperature.gpu --format=csv,noheader | sed 's/^/    GPU /'
free -g | sed 's/^/    MEM /'
