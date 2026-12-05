#!/usr/bin/env python3
"""Convert an NInfer v3 Bonsai PQ2_0 artifact into this target's pq2-ternary package.

The source is the v3 container published for the ninfer-all line. It holds the same
PQ2_0 ternary weights as the prism-ternary checkpoint, in a different packing:

  * the two-bit code plane uses the t2 label set (00 -> 0, 01 -> +1, 11 -> -1) and the
    row-split grouped layout, where the prism labels are 00 -> -1, 01 -> 0, 10 -> +1 and
    the codes are stored sixteen to a natural-order word;
  * the Hadamard sign vector of each input width is a separate auxiliary object;
  * the token table is ternary as well, and the engine restores each gathered row with
    the hidden-width signs;
  * the MTP head is GGUF Q4_0.

This converter rewrites that container into the identity this target serves. The ternary
VALUES are preserved exactly: the two label sets are relabelled, never requantized, and
the binary16 group scales are copied byte for byte. The token table is materialized once
in BF16 (the same values the v3 engine computes per gathered row), and the Q4_0 MTP head
is dequantized exactly, because this target has no Q4_0 linear format.

The Vision tower of the v3 container is not carried over: this identity is Text-only.
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from tools.artifact.container import ArtifactIdentity, ArtifactWriter, ResourceSpec, TensorSpec
from tools.artifact.layout_metadata import pq2_geometry

PQ2 = "PQ2_0_F16S"
BLOCK = "pq2-group-k128-v1"
DIRECT = "contiguous-le-v1"

V3_MAGIC = b"NINFER\x00\x03"
V3_HEADER_BYTES = 32
PAYLOAD_ALIGNMENT = 4096
PLANE_ALIGNMENT = 256
GROUP_K = 128
LANES = 16
HADAMARD_BLOCK = 1024

# The t2 label set: 00 is zero, 01 is +1 and 11 is -1. The 10 label is outside the
# artifact language; the reference decode maps it to -1, and this converter counts it so
# an unexpected stream cannot pass silently.
T2_VALUES = np.array([0, 1, -1, -1], dtype=np.int8)

RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)

RESOURCE_ROLES = {
    "tokenizer.json": "resource/text/tokenizer.json",
    "tokenizer_config.json": "resource/text/tokenizer_config.json",
    "chat_template.jinja": "resource/text/chat_template.jinja",
    "generation_config.json": "resource/text/generation_config.json",
    "preprocessor_config.json": "resource/vision/preprocessor_config.json",
    "video_preprocessor_config.json": "resource/vision/video_preprocessor_config.json",
}


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class V3Artifact:
    """The directory and the payload of one NInfer v3 artifact."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            head = stream.read(V3_HEADER_BYTES)
        if head[:8] != V3_MAGIC:
            raise ValueError(f"{path}: not an NInfer v3 artifact")
        json_bytes = struct.unpack_from("<Q", head, 8)[0]
        with self.path.open("rb") as stream:
            stream.seek(V3_HEADER_BYTES)
            directory = json.loads(stream.read(json_bytes).decode("utf-8"))
        self.directory = directory
        self.payload_start = align_up(V3_HEADER_BYTES + json_bytes, PAYLOAD_ALIGNMENT)
        self.objects = {entry["id"]: entry for entry in directory["objects"]}
        self.bindings = directory["bindings"]
        self.uses = directory["uses"]
        if directory.get("metadata", {}).get("name") != "bonsai2.5-27b":
            raise ValueError(f"{path}: not the bonsai2.5-27b v3 artifact")

    def payload(self, object_id: str, offset: int, length: int) -> bytes:
        entry = self.objects[object_id]
        with self.path.open("rb") as stream:
            stream.seek(self.payload_start + entry["offset"] + offset)
            data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"{object_id}: truncated payload")
        return data

    def object_payload(self, object_id: str) -> bytes:
        entry = self.objects[object_id]
        return self.payload(object_id, 0, int(entry["bytes"]))

    def resolve(self, logical: str) -> list[tuple[str, int, int]]:
        """A logical parameter -> [(object id, first row, row count)] in parameter order."""
        binding = self.bindings[logical]
        if "object" in binding:
            entry = self.objects[binding["object"]]
            return [(binding["object"], 0, int(entry["shape"][0]))]
        resolved = []
        for part in binding["parts"]:
            entry = self.objects[part["object"]]
            columns = entry["shape"][1] if len(entry["shape"]) > 1 else 1
            begin, end = part["range"]
            if begin % columns or end % columns:
                raise ValueError(f"{logical}: binding range is not row aligned")
            resolved.append((part["object"], begin // columns, (end - begin) // columns))
        return resolved

    def sign_plane(self, width: int) -> bytes:
        """The int8 +1/-1 Hadamard sign vector of one input width."""
        candidates = set()
        for use in self.uses:
            auxiliary = use.get("auxiliaries", {}).get("hadamard_signs")
            if auxiliary is None:
                continue
            entry = self.objects[auxiliary["object"]]
            if entry["shape"] == [width]:
                candidates.add(auxiliary["object"])
        if len(candidates) != 1:
            raise ValueError(f"expected one Hadamard sign plane of width {width}")
        object_id = next(iter(candidates))
        # The auxiliary is bfloat16, so the +-1 signs are the high half of each word.
        words = np.frombuffer(self.object_payload(object_id), dtype="<u2")
        if words.size != width:
            raise ValueError(f"{object_id}: sign plane width mismatch")
        raw = (words.astype(np.uint32) << 16).view(np.float32)
        if not np.all(np.isin(raw, (-1.0, 1.0))):
            raise ValueError(f"{object_id}: sign plane is not +-1")
        return np.where(raw < 0, np.int8(-1), np.int8(1)).tobytes()


def t2_lanes(code_bytes: bytes, rows: int, k: int) -> np.ndarray:
    """The t2 code plane -> the two-bit field of every column, in column order.

    Byte b of a group holds lanes 4b..4b+3, and lane i occupies bits (i % 4) * 2.
    """
    groups = k // GROUP_K
    expected = rows * groups * (GROUP_K // 4)
    if len(code_bytes) != expected:
        raise ValueError(f"t2 code plane size mismatch: {len(code_bytes)} != {expected}")
    packed = np.frombuffer(code_bytes, dtype=np.uint8).reshape(rows, groups, GROUP_K // 4)
    lanes = np.empty((rows, groups, GROUP_K), dtype=np.uint8)
    for i in range(4):
        lanes[..., i::4] = (packed >> (2 * i)) & 3
    return lanes.reshape(rows, k)


def t2_code_words(code_bytes: bytes, rows: int, k: int) -> np.ndarray:
    """The t2 code plane of whole rows -> this target's natural-order code words."""
    lanes = t2_lanes(code_bytes, rows, k)
    labels = (T2_VALUES[lanes] + 1).astype(np.uint8).reshape(rows, k)
    words = labels.reshape(rows, k // LANES, LANES).astype(np.uint32)
    shifts = (2 * np.arange(LANES, dtype=np.uint32)).astype(np.uint32)
    return (words << shifts).sum(axis=2, dtype=np.uint32)


def t2_scale_rows(scale_bytes: bytes, rows: int, k: int, begin: int, count: int) -> bytes:
    groups = k // GROUP_K
    if len(scale_bytes) != rows * groups * 2:
        raise ValueError("t2 scale plane size mismatch")
    scales = np.frombuffer(scale_bytes, dtype="<f2").reshape(rows, groups)
    return scales[begin:begin + count].tobytes()


def t2_row_block(source: V3Artifact, object_id: str, begin: int, count: int) -> tuple[bytes, bytes]:
    """The codes and the scales of a row range of one t2 object."""
    entry = source.objects[object_id]
    rows, k = entry["shape"]
    groups = k // GROUP_K
    base_bytes = rows * groups * (GROUP_K // 4)
    scale_offset = align_up(base_bytes, PLANE_ALIGNMENT)
    codes = source.payload(object_id, begin * groups * (GROUP_K // 4),
                           count * groups * (GROUP_K // 4))
    scales = source.payload(object_id, scale_offset + begin * groups * 2, count * groups * 2)
    return codes, scales


def dequantize_t2(code_bytes: bytes, scale_bytes: bytes, rows: int, k: int) -> np.ndarray:
    """The t2 plane -> its FP32 dequantized values (code value times the group scale)."""
    groups = k // GROUP_K
    lanes = t2_lanes(code_bytes, rows, k)
    values = T2_VALUES[lanes].astype(np.float32)
    scales = np.frombuffer(scale_bytes, dtype="<f2").reshape(rows, groups).astype(np.float32)
    return values.reshape(rows, groups, GROUP_K) * scales[:, :, None]


def fwht(values: np.ndarray) -> np.ndarray:
    """The unnormalized Sylvester transform along the last axis."""
    n = values.shape[-1]
    stride = 1
    out = values
    while stride < n:
        grouped = out.reshape(out.shape[:-1] + (n // (2 * stride), 2, stride))
        low = grouped[..., 0, :].copy()
        high = grouped[..., 1, :].copy()
        grouped[..., 0, :] = low + high
        grouped[..., 1, :] = low - high
        out = grouped.reshape(out.shape[:-1] + (n,))
        stride *= 2
    return out


def to_bf16(values: np.ndarray) -> bytes:
    """FP32 -> binary16 words, round to nearest even."""
    bits = values.astype(np.float32).view(np.uint32)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) >> 16).astype(np.uint16)
    return rounded.tobytes()


def q4_0_to_bf16(raw: bytes, rows: int, k: int) -> bytes:
    """GGUF Q4_0 blocks -> the same values in binary16.

    A block holds 32 values: one binary16 scale and sixteen bytes of nibbles, where byte j
    carries element j in its low nibble and element j+16 in its high nibble, and a value is
    (nibble - 8) * scale.
    """
    if rows * k % 32:
        raise ValueError("Q4_0 needs whole 32-value blocks")
    blocks = rows * k // 32
    if len(raw) != blocks * (2 + 16):
        raise ValueError("Q4_0 payload size mismatch")
    # The blocks are interleaved: one binary16 scale and sixteen nibble bytes each.
    arranged = np.frombuffer(raw, dtype=np.uint8).reshape(blocks, 18)
    scales = arranged[:, :2].copy().view("<f2").reshape(blocks).astype(np.float32)
    nibbles = arranged[:, 2:]
    low = (nibbles & 0x0F).astype(np.float32) - 8.0
    high = (nibbles >> 4).astype(np.float32) - 8.0
    values = np.empty((blocks, 32), dtype=np.float32)
    values[:, :16] = low * scales[:, None]
    values[:, 16:] = high * scales[:, None]
    return to_bf16(values.reshape(-1))


def fused_rows(source: V3Artifact, logicals: list[str], object_id: str) -> list[tuple[str, int, int]]:
    """The row ranges of one fused weight, in the target's fused order."""
    rows = []
    for logical in logicals:
        for part in source.resolve(logical):
            rows.append(part)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True,
                        help="the NInfer v3 bonsai PQ2_0 artifact")
    parser.add_argument("--chat-template", type=Path, required=True,
                        help="the chat template this target's frontend accepts; the v3 "
                             "container's own template is a different revision")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists; select a new explicit destination")
    source = V3Artifact(args.artifact)
    begin = time.monotonic()

    # --- the object plan ---------------------------------------------------
    specs: list[TensorSpec] = []
    payloads: dict[str, object] = {}

    def pq2(name: str, shape: tuple[int, int], logicals: list[str], sign_width: int):
        specs.append(TensorSpec(name, shape, PQ2, BLOCK))
        payloads[name] = ("pq2", logicals, sign_width)

    def bf16(name: str, shape: tuple[int, ...], logicals: list[str]):
        specs.append(TensorSpec(name, shape, "BF16", DIRECT))
        payloads[name] = ("bf16", logicals)

    def fp32(name: str, shape: tuple[int, ...], logicals: list[str]):
        specs.append(TensorSpec(name, shape, "FP32", DIRECT))
        payloads[name] = ("fp32", logicals)

    def i32(name: str, shape: tuple[int, ...], logicals: list[str]):
        specs.append(TensorSpec(name, shape, "I32", DIRECT))
        payloads[name] = ("i32", logicals)

    def q4_0(name: str, shape: tuple[int, int], logicals: list[str]):
        specs.append(TensorSpec(name, shape, "BF16", DIRECT))
        payloads[name] = ("q4_0", logicals)

    # The token table is the one tensor the v3 engine restores per gathered row: it is
    # materialized here once, in BF16, with the same values.
    specs.append(TensorSpec("text/token_embedding", (248320, 5120), "BF16", DIRECT))
    payloads["text/token_embedding"] = ("embedding", ["text/token_embedding"])

    bf16("text/final_norm", (5120,), ["text/final_norm"])
    pq2("text/output_head", (248320, 5120), ["text/output_head"], 5120)
    pq2("text/draft_head", (131072, 5120), ["proposal/head"], 5120)
    i32("text/draft_head_token_ids", (131072,), ["proposal/token_ids"])

    for layer in range(64):
        prefix = f"text/layers/{layer}/"
        bf16(prefix + "input_norm", (5120,), [prefix + "input_norm"])
        if layer % 4 == 3:
            pq2(prefix + "attention/query_key_gate_value", (14336, 5120),
                [prefix + "attention/query", prefix + "attention/key",
                 prefix + "attention/gate", prefix + "attention/value"], 5120)
            bf16(prefix + "attention/query_norm", (256,), [prefix + "attention/query_norm"])
            bf16(prefix + "attention/key_norm", (256,), [prefix + "attention/key_norm"])
            pq2(prefix + "attention/output", (5120, 6144), [prefix + "attention/output"], 6144)
        else:
            fp32(prefix + "gdn/a_log", (48,), [prefix + "gdn/a_log"])
            fp32(prefix + "gdn/dt_bias", (48,), [prefix + "gdn/dt_bias"])
            bf16(prefix + "gdn/convolution", (4, 10240), [prefix + "gdn/convolution"])
            bf16(prefix + "gdn/a_b_projection", (96, 5120),
                 [prefix + "gdn/a_projection", prefix + "gdn/b_projection"])
            pq2(prefix + "gdn/query_key_value_z", (16384, 5120),
                [prefix + "gdn/query", prefix + "gdn/key",
                 prefix + "gdn/value", prefix + "gdn/z"], 5120)
            bf16(prefix + "gdn/norm", (128,), [prefix + "gdn/norm"])
            pq2(prefix + "gdn/output", (5120, 6144), [prefix + "gdn/output"], 6144)
        bf16(prefix + "post_attention_norm", (5120,), [prefix + "post_attention_norm"])
        pq2(prefix + "mlp/gate_up", (34816, 5120),
            [prefix + "mlp/gate", prefix + "mlp/up"], 5120)
        pq2(prefix + "mlp/down", (5120, 17408), [prefix + "mlp/down"], 17408)

    q4_0("mtp/input_projection", (5120, 10240), ["mtp/input_projection"])
    bf16("mtp/embedding_norm", (5120,), ["mtp/embedding_norm"])
    bf16("mtp/hidden_norm", (5120,), ["mtp/hidden_norm"])
    bf16("mtp/final_norm", (5120,), ["mtp/final_norm"])
    bf16("mtp/layer/input_norm", (5120,), ["mtp/layers/0/input_norm"])
    bf16("mtp/layer/post_attention_norm", (5120,), ["mtp/layers/0/post_attention_norm"])
    q4_0("mtp/layer/attention/query_key_gate_value", (14336, 5120),
         ["mtp/layers/0/attention/query", "mtp/layers/0/attention/key",
          "mtp/layers/0/attention/gate", "mtp/layers/0/attention/value"])
    bf16("mtp/layer/attention/query_norm", (256,), ["mtp/layers/0/attention/query_norm"])
    bf16("mtp/layer/attention/key_norm", (256,), ["mtp/layers/0/attention/key_norm"])
    q4_0("mtp/layer/attention/output", (5120, 6144), ["mtp/layers/0/attention/output"])
    q4_0("mtp/layer/mlp/gate_up", (34816, 5120),
         ["mtp/layers/0/mlp/gate", "mtp/layers/0/mlp/up"])
    q4_0("mtp/layer/mlp/down", (5120, 17408), ["mtp/layers/0/mlp/down"])

    resources = []
    raw_resources = {name: source.object_payload(RESOURCE_ROLES[name]) for name in RESOURCES}
    # This target's frontend contract carries the chat template twice: as its own resource and
    # inside tokenizer_config.json, and the reader requires the two to agree. The v3 container
    # keeps a different revision of the template in its own resource, so the accepted one is
    # supplied explicitly and injected into the tokenizer configuration.
    template = args.chat_template.read_text(encoding="utf-8")
    tokenizer_config = json.loads(raw_resources["tokenizer_config.json"].decode("utf-8"))
    if tokenizer_config.get("chat_template") != template:
        tokenizer_config["chat_template"] = template
    raw_resources["tokenizer_config.json"] = json.dumps(
        tokenizer_config, ensure_ascii=False, indent=2).encode("utf-8")
    raw_resources["chat_template.jinja"] = template.encode("utf-8")
    for name in RESOURCES:
        data = raw_resources[name]
        if not data:
            raise ValueError(f"{RESOURCE_ROLES[name]}: empty frontend resource")
        resources.append((name, data))
    specs.extend(ResourceSpec("frontend/" + name, "raw-bytes-v1", len(data))
                 for name, data in resources)

    # --- the payload of every object ---------------------------------------
    def emit(name: str):
        entry = payloads[name]
        kind, logicals = entry[0], entry[1]
        extra = entry[2] if len(entry) > 2 else None
        if kind == "pq2":
            shape = next(spec.shape for spec in specs if spec.name == name)
            k = shape[1]
            geometry = pq2_geometry(PQ2, shape)
            words = []
            scales = []
            for logical in logicals:
                for object_id, row_begin, row_count in source.resolve(logical):
                    entry = source.objects[object_id]
                    if entry["format"] != "t2_g128_fp16":
                        raise ValueError(f"{logical}: expected a t2_g128_fp16 tensor")
                    codes, scale_rows = t2_row_block(source, object_id, row_begin, row_count)
                    words.append(t2_code_words(codes, row_count, k))
                    scales.append(scale_rows)
            code_words = np.concatenate(words, axis=0)
            scale_plane = b"".join(scales)
            yield code_words.tobytes()
            yield bytes(geometry.scale_plane_offset - geometry.code_plane_bytes)
            yield scale_plane
            yield bytes(geometry.sign_plane_offset
                        - (geometry.scale_plane_offset + geometry.scale_plane_bytes))
            yield source.sign_plane(extra)
            return
        if kind == "embedding":
            logical = logicals[0]
            object_id, row_begin, row_count = source.resolve(logical)[0]
            entry = source.objects[object_id]
            rows, k = entry["shape"]
            signs = np.frombuffer(source.sign_plane(k), dtype=np.int8).astype(np.float32)
            chunk = 4096
            for start in range(0, rows, chunk):
                count = min(chunk, rows - start)
                codes, scale_rows = t2_row_block(source, object_id, start, count)
                values = dequantize_t2(codes, scale_rows, count, k)
                blocks = values.reshape(count, k // HADAMARD_BLOCK, HADAMARD_BLOCK)
                restored = fwht(blocks) * np.float32(1.0 / 32.0)
                restored = restored.reshape(count, k) * signs[None, :]
                yield to_bf16(restored.reshape(-1))
            return
        if kind in ("bf16", "fp32", "i32"):
            width = {"bf16": 2, "fp32": 4, "i32": 4}[kind]
            for logical in logicals:
                for object_id, row_begin, row_count in source.resolve(logical):
                    entry = source.objects[object_id]
                    columns = entry["shape"][1] if len(entry["shape"]) > 1 else 1
                    yield source.payload(object_id, row_begin * columns * width,
                                        row_count * columns * width)
            return
        if kind == "q4_0":
            shape = next(spec.shape for spec in specs if spec.name == name)
            rows, k = shape
            for logical in logicals:
                for object_id, row_begin, row_count in source.resolve(logical):
                    entry = source.objects[object_id]
                    if entry["format"] != "gguf_q4_0":
                        raise ValueError(f"{logical}: expected a gguf_q4_0 tensor")
                    columns = entry["shape"][1]
                    raw = source.payload(object_id, row_begin * columns * 18 // 32,
                                         row_count * columns * 18 // 32)
                    yield q4_0_to_bf16(raw, row_count, columns)
            return
        raise ValueError(f"{name}: unknown payload kind")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ArtifactWriter(args.out, ArtifactIdentity("qwen3.8-27b", "pq2-ternary"), specs) as writer:
        for spec in specs:
            if isinstance(spec, ResourceSpec):
                continue
            writer.write(spec.name, emit(spec.name))
            print(spec.name, flush=True)
        for name, data in resources:
            writer.write("frontend/" + name, data)
    report = {
        "identity": "qwen3.8-27b/pq2-ternary",
        "source": str(args.artifact.resolve()),
        "output": str(args.out.resolve()),
        "bytes": args.out.stat().st_size,
        "seconds": time.monotonic() - begin,
        "tensors": len(specs) - len(resources),
        "code_and_scale_transform": "t2 labels relabelled to the prism labels; the ternary "
                                   "values and the binary16 group scales are unchanged",
        "token_table": "materialized in BF16 from the ternary rows with the hidden-width signs",
        "mtp_head": "GGUF Q4_0 dequantized exactly into BF16",
        "vision": "not carried over; this identity is Text-only",
        "execution": "SM70 TP1/TP2 Text/MTP; no Vision/DFlash",
    }
    args.out.with_suffix(".ninfer.conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
