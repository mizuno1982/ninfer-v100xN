#!/usr/bin/env python3
"""给 1208 standby 发一张真图，验证多模态链路（视觉塔 + merger）是否真的工作。"""
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

PORT = sys.argv[1] if len(sys.argv) > 1 else "8080"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen4-35B-A3B-NVFP4-MTP1208"
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 256
KEY = os.environ.get("NINFER_API_KEY", "sk-CHANGE-ME")


def make_png(w=256, h=256):
    """生成一张彩色方格图（左红右蓝、下方黑条、再叠 4×4 彩色小格），无第三方依赖。"""
    rows = []
    cell = max(1, min(w, h) // 8)
    palette = [(220, 30, 30), (30, 60, 220), (40, 180, 60), (240, 200, 20)]
    for y in range(h):
        row = bytearray([0])  # filter type 0
        for x in range(w):
            if y > h * 3 // 4:
                px = (0, 0, 0)          # 底部黑条
            elif x < w // 2:
                px = (220, 30, 30)      # 左红
            else:
                px = (30, 60, 220)      # 右蓝
            if x % (cell * 2) < cell and y % (cell * 2) < cell and y < h * 3 // 4:
                px = palette[((x // (cell * 2)) + 2 * (y // (cell * 2))) % 4]  # 网格叠加
            row += bytes(px)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    return png


png_b64 = base64.b64encode(make_png(SIZE, SIZE)).decode()
print(f"[probe] 造图完成 {SIZE}x{SIZE} PNG, base64 {len(png_b64)} 字符")

payload = {
    "model": MODEL,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image in one short sentence. What colors and shapes do you see?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
        ],
    }],
    "max_tokens": 4096,
    "temperature": 0,
}

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
)
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.loads(r.read().decode())
        print(f"[probe] HTTP {r.status}  墙钟 {time.time()-t0:.2f}s")
        ch = body["choices"][0]
        msg = ch["message"]
        print(f"[probe] finish_reason = {ch.get('finish_reason')}")
        print(f"[probe] content  = {msg.get('content')!r}")
        if msg.get("reasoning_content"):
            print(f"[probe] reasoning(前 200 字) = {msg['reasoning_content'][:200]!r}")
        print(f"[probe] usage = {body.get('usage')}")
except urllib.error.HTTPError as e:
    print(f"[probe] HTTP {e.code}  墙钟 {time.time()-t0:.2f}s")
    print("[probe] 错误体:", e.read().decode()[:800])
except Exception as e:
    print(f"[probe] 失败 {type(e).__name__}: {e}")
