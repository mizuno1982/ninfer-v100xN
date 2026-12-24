#!/usr/bin/env bash
# ============================================================================
# 切换 1208 standby 的运行档位（profile）
#   用法：./use-profile.sh <group-c|agent-512k> [--force]
# ---------------------------------------------------------------------------
# group-c      默认档：--max-context 1048576 / --max-concurrency 1
#              （1M 上下文已实测：999,466 token 提示词 + 6/6 深位针召回）
# agent-512k   备用档：--max-context 524288 / --max-concurrency 1
#              （单流吞吐零损失，槽位最坏占用减半；>512K 文档会被 HTTP 400 拒）
#
# 约束（2026-12-24 实测结论）：
#   v0.4.2 的 Qwen4 在 TP2 下并发只能为 1：
#     "Qwen4 requires SM70 TP1/2/4 PP1, concurrency above one only for TP4 text"
#   ⇒ 两块 V100 装不下 4 卡，--max-concurrency 2 会让引擎加载完模型直接退出。
#
# 本脚本只重建 standby 容器，不碰现网；现网与 standby 互斥，请先 ./down.sh。
# ============================================================================
set -u
cd "$(dirname "$0")" || exit 1

PROFILE="${1:-}"
FORCE="${2:-}"
CONTAINER=ninfer-1208-standby
API_KEY=$(grep -E '^NINFER_API_KEY=' .env 2>/dev/null | cut -d= -f2-)
[ -n "$API_KEY" ] || API_KEY=$(grep -E '^NINFER_API_KEY=' profile-group-c.env 2>/dev/null | cut -d= -f2-)
[ -n "$API_KEY" ] || API_KEY=$(grep -E '^NINFER_API_KEY=' .env.example 2>/dev/null | cut -d= -f2-)

if [ -z "$PROFILE" ]; then
  echo "用法: $0 <group-c|agent-512k> [--force]"
  echo "可用档位："
  ls -1 profile-*.env 2>/dev/null | sed 's/^/  /'
  exit 1
fi

case "$PROFILE" in
  group-c)      SRC=profile-group-c.env ;;
  agent-512k)   SRC=profile-agent-512k.env ;;
  *) echo "未知档位: $PROFILE（可用: group-c / agent-512k）"; exit 1 ;;
esac
[ -f "$SRC" ] || { echo "缺少档位文件: $SRC"; exit 1; }

if docker ps --format '{{.Names}}' | grep -qx ninfer-all-Qwen4; then
  if [ "$FORCE" != "--force" ]; then
    echo "⚠ 现网 ninfer-all-Qwen4 正在运行。standby 与现网互斥（同两块 V100）。"
    echo "  先执行 ./down.sh 停现网，或加 --force 强行尝试（大概率启动失败）。"
    exit 2
  fi
  echo "⚠ --force：现网在运行中，继续尝试重建 standby……"
fi

echo "=== 切换档位 → $PROFILE （$(date '+%F %H:%M')）==="
BAK=".env.bak-$(date '+%m%d-%H%M')"
cp .env "$BAK" 2>/dev/null
cp "$SRC" .env
grep -E '^NINFER_(MAX_CONTEXT|MAX_CONCURRENCY|PREFIX_CACHE_TOKENS)=' .env | sed 's/^/  /'

# 本仓库公开，档位文件里的 API key 是占位符；未替换时服务仍能起（鉴权 key = 占位符），
# 但客户端必须用同一个 key。真实 key 只放在宿主机的 .env（不入库）。
NEW_KEY=$(grep -E '^NINFER_API_KEY=' .env | cut -d= -f2-)
if [ -z "$NEW_KEY" ] || [ "$NEW_KEY" = "sk-CHANGE-ME" ]; then
  echo "⚠ .env 里的 NINFER_API_KEY 还是占位符（sk-CHANGE-ME）。"
  echo "  请改 .env 与 profile-*.env 里的 NINFER_API_KEY 为真实 key，否则客户端鉴权会对不上。"
  API_KEY="$NEW_KEY"
fi

docker compose up -d --force-recreate 2>&1 | tail -4
ok=0
for i in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 3 \
    -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8080/v1/models 2>/dev/null)
  if [ "$code" = "200" ]; then echo "就绪: $((i * 3)) s"; ok=1; break; fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "✗ 容器启动失败："
    docker logs "$CONTAINER" 2>&1 | grep -m3 -iE "error|requires SM70" | cut -c1-260
    [ -f "$BAK" ] && cp "$BAK" .env && echo "已还原 .env（备份 $BAK）"
    exit 3
  fi
  sleep 3
done
[ "$ok" = "1" ] || { echo "✗ 超时未就绪"; exit 4; }

echo "=== KV 解析 ==="
docker logs "$CONTAINER" 2>&1 | grep -m1 -oE "KV capacity auto resolved=[^|]{0,220}" | cut -c1-220
echo "=== 生效参数 ==="
docker inspect "$CONTAINER" --format '{{join .Args " "}}' 2>/dev/null | tr ' ' '\n' \
  | grep -A1 --no-group-separator -E "^--(max-concurrency|max-context|prefix-cache-tokens|pending-timeout-ms)$" \
  | paste - - | sed 's/^/  /'
echo "✓ 当前档位: $PROFILE（还原用 ./use-profile.sh group-c）"
