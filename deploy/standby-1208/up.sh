#!/usr/bin/env bash
# ============================================================================
# 切到 1208 standby：停现网 → 起 standby → 等就绪 → 验活
#
#   sudo -u mikko ./up.sh
#
# 前置：standby 目录 = /data/docker-compose/ninfer-1208-standby
# 互斥：两块 V100 装不下「现网 + standby」两套权重，必须先停现网。
# 幂等：standby 已在跑就直接退出并打印状态。
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROD_DIR=/data/docker-compose/ninfer-all-qwen4
STANDBY_NAME=ninfer-1208-standby
PROD_NAME=ninfer-all-Qwen4

cd "$HERE"
# shellcheck disable=SC1091
set -a; . ./.env; set +a
PORT="${NINFER_PORT:-8080}"
KEY="${NINFER_API_KEY:-}"
MODEL_ID="${NINFER_MODEL_ID:-Qwen4-35B-A3B-NVFP4-MTP1208}"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }

wait_gpu_free() {   # $1 = 阈值 MiB
  local thr="${1:-800}" i
  for i in $(seq 1 120); do
    local u; u="$(gpu_used | paste -sd+ | bc)"
    if [ "${u:-999999}" -lt "$thr" ]; then return 0; fi
    sleep 2
  done
  return 1
}

# ---- 0. 已在跑？----
if docker ps --format '{{.Names}}' | grep -qx "$STANDBY_NAME"; then
  log "standby 已在运行（无需切换）"
  docker ps --filter "name=$STANDBY_NAME" --format '{{.Names}} | {{.Image}} | {{.Status}}'
  exit 0
fi

# ---- 1. 停现网 ----
if docker ps --format '{{.Names}}' | grep -qx "$PROD_NAME"; then
  log "停现网 $PROD_NAME ..."
  docker stop -t 60 "$PROD_NAME" >/dev/null
else
  log "现网未在运行，跳过停机"
fi

log "等待显存释放 ..."
if ! wait_gpu_free 800; then
  log "!! 显存未在 4 分钟内释放干净（当前：$(gpu_used | paste -sd' ' -) MiB）"
  log "!! 强行启动会 OOM，先查占用进程：nvidia-smi"
  exit 1
fi
log "显存已释放"

# ---- 2. 起 standby ----
log "启动 standby（冷加载 46 GB 工件 + RAM-KV 预热，需数分钟）..."
mkdir -p ./data/logs
docker compose up -d

# ---- 3. 等就绪 ----
log "等待服务就绪（端口 $PORT，最长 10 分钟）..."
ok=0
for i in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 \
      -H "Authorization: Bearer $KEY" "http://127.0.0.1:${PORT}/v1/models" || echo 000)
  if [ "$code" = "200" ]; then ok=1; break; fi
  # 容器挂了就没必要等了
  if ! docker ps --format '{{.Names}}' | grep -qx "$STANDBY_NAME"; then
    log "!! 容器已退出，最近日志："
    docker logs --tail 40 "$STANDBY_NAME" 2>&1 | sed 's/^/    /'
    exit 1
  fi
  sleep 5
done
[ "$ok" = "1" ] || { log "!! 10 分钟内未就绪"; docker logs --tail 40 "$STANDBY_NAME" 2>&1 | sed 's/^/    /'; exit 1; }

# ---- 4. 验活 ----
log "验活：发一次真实请求 ..."
resp=$(curl -s -m 180 "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"reply with OK\"}],\"max_tokens\":4096,\"temperature\":0}")
echo "$resp" | python3 -c '
import json,sys
d=json.load(sys.stdin)
c=d["choices"][0]
m=c["message"]
print("    content   :", repr((m.get("content") or "")[:60]))
print("    finish    :", c.get("finish_reason"))
print("    usage     :", d.get("usage"))
' 2>/dev/null || echo "    (响应解析失败，原文: ${resp:0:200})"

echo
log "standby 已就绪"
docker ps --filter "name=$STANDBY_NAME" --format '    {{.Names}} | {{.Image}} | {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,clocks.sm,temperature.gpu --format=csv,noheader | sed 's/^/    GPU /'
echo
echo "    接口   : http://127.0.0.1:${PORT}/v1/chat/completions  （与现网同端口，两套互斥）"
echo "    模型 id: $MODEL_ID   (现网是 Qwen4-35B-A3B-UD-IQ4_XS)"
echo "    上下文 : 1M tokens（RAM-KV）   在途并发 1（+16 排队）"
echo "    ⚠️ 客户端 max_tokens 请 ≥4096（NVFP4 thinking 长 1.8×，2048 会返回空 content）"

# ---- 5. 兼容性检查：现网 model id 能不能直接用（服务端严格校验 model 字段）----
compat=$(curl -s -o /tmp/ninfer_compat.json -w '%{http_code}' -m 60 \
    "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4-35B-A3B-UD-IQ4_XS","messages":[{"role":"user","content":"hi"}],"max_tokens":4096,"temperature":0}')
case "$compat" in
  200) echo "    ℹ️ 现网 model id（Qwen4-35B-A3B-UD-IQ4_XS）本机也能用 → 客户端连 model 都不用改" ;;
  404) echo "    ℹ️ 现网 model id 被拒（服务端严格校验 model 字段）→ 客户端 model 字段请用 $MODEL_ID" ;;
  *)   echo "    ℹ️ 现网 model id 返回 HTTP $compat → 客户端 model 字段请用 $MODEL_ID" ;;
esac

# ---- 6. 视觉自检（多模态：1208 工件自带视觉塔）----
echo
echo "    视觉自检（--vision-device cpu）..."
if [ -f ./vision_probe.py ] && command -v python3 >/dev/null 2>&1; then
  python3 ./vision_probe.py "$PORT" "$MODEL_ID" 256 2>&1 | sed 's/^/      /' \
    || echo "      (视觉探针异常，检查 docker logs $STANDBY_NAME)"
else
  echo "      (缺少 vision_probe.py，跳过)"
fi
echo "      · base64 data URL 与远程 URL 都支持（远程跟随 302）"
echo "      · ⚠️ 客户端若带 reasoning_effort 会被 chat template 拒（400），先去掉"

echo
echo "    用完请执行：./down.sh  （停 standby → 恢复现网，端口仍是 $PORT）"
