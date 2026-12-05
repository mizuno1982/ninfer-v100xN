"""Exact, CPU-streaming conversion of the Bonsai 2.5-27B PQ2_0 ternary Text/MTP.

Preserves the 2-bit ternary codes, binary16 group-128 scales, and the Hadamard
sign vector of the vLLM prism-ternary checkpoint. No requantization, re-rotation,
Torch, activation calibration, or GPU is used. The codes and scales are copied
verbatim in natural row order; only the BF16 control tensors widen to FP32 or
re-tap for the conv. The output is the native SM70 execution package; Vision and
DFlash are deliberately not included.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import time

import numpy as np

from tools.artifact.container import ArtifactIdentity, ArtifactWriter, ResourceSpec, TensorSpec
from tools.artifact.layout_metadata import pq2_geometry

PQ2 = "PQ2_0_F16S"
BLOCK = "pq2-group-k128-v1"
DIRECT = "contiguous-le-v1"
RESOURCES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
             "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json")

# Draft-head shortlist constants (match tools/convert/qwen3_6/common/draft_head.py).
RANKING_VOCAB = 248320
TOKEN_DOMAIN = 248077
DRAFT_HEAD_N = 131072


class Source:
    """Read exact file ranges from the explicitly selected safetensors index."""
    def __init__(self, directory: Path):
        self.directory = directory
        self.index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}
        for shard in sorted(set(self.index.values())):
            with (directory / shard).open("rb") as stream:
                length, = struct.unpack("<Q", stream.read(8))
                self.headers[shard] = (8 + length, json.loads(stream.read(length)))

    def metadata(self, name):
        shard = self.index[name]
        origin, header = self.headers[shard]
        return self.directory / shard, origin, header[name]

    def require(self, name, dtype, shape):
        _, _, meta = self.metadata(name)
        if meta["dtype"] != dtype or tuple(meta["shape"]) != tuple(shape):
            raise ValueError(f"{name}: expected {dtype} {shape}, got {meta}")
        width = {"BF16": 2, "F32": 4, "I32": 4, "F16": 2}[dtype]
        elements = 1
        for extent in shape:
            elements *= extent
        if meta["data_offsets"][1] - meta["data_offsets"][0] != elements * width:
            raise ValueError(f"{name}: inconsistent safetensors byte range")

    def chunks(self, name, begin=0, length=None):
        path, origin, meta = self.metadata(name)
        first, last = meta["data_offsets"]
        if length is None:
            length = last - first - begin
        if begin < 0 or length < 0 or begin + length > last - first:
            raise ValueError(f"{name}: invalid exact source byte range")
        with path.open("rb") as stream:
            stream.seek(origin + first + begin)
            while length:
                data = stream.read(min(length, 4 << 20))
                if not data:
                    raise ValueError(f"{name}: truncated tensor payload")
                yield data
                length -= len(data)

    def raw(self, name):
        return b"".join(self.chunks(name))


@dataclass(frozen=True)
class Rows:
    source: str
    begin: int
    count: int


@dataclass(frozen=True)
class Entry:
    spec: TensorSpec
    pieces: tuple[Rows, ...]
    transform: str = "rows"


@dataclass(frozen=True)
class PQ2Context:
    lm_codes: np.ndarray    # [248320, 320] int32, verbatim lm_head code words
    lm_scales: np.ndarray   # [248320, 40]  float16, verbatim lm_head group scales
    shortlist: np.ndarray   # [131072] int64, ranked draft-head rows
    signs: dict             # {width: bytes} int8 sign plane per input width


def attention_rows(prefix):
    # HF q_proj stores [Q256,G256] within each 512-row head. Move whole 256-row
    # units; PQ2 carries per-row group scales, so no block constraint applies.
    query = tuple(Rows(prefix + "q_proj.weight", head * 512, 256) for head in range(24))
    gate = tuple(Rows(prefix + "q_proj.weight", head * 512 + 256, 256) for head in range(24))
    return query + (Rows(prefix + "k_proj.weight", 0, 1024),) + gate + (
        Rows(prefix + "v_proj.weight", 0, 1024),)


def inventory():
    entries = []
    def add(name, shape, fmt, pieces, transform="rows"):
        entries.append(Entry(TensorSpec(name, shape, fmt, BLOCK if fmt == PQ2 else DIRECT),
                              tuple(pieces), transform))
    def direct(name, source, shape, fmt="BF16", transform="rows"):
        add(name, shape, fmt, [Rows(source, 0, shape[0])], transform)
    def matrix(name, source, n, k):
        add(name, (n, k), PQ2, [Rows(source, 0, n)])
    direct("text/token_embedding", "model.language_model.embed_tokens.weight", (248320, 5120))
    for layer in range(64):
        dst = f"text/layers/{layer}/"
        src = f"model.language_model.layers.{layer}."
        direct(dst + "input_norm", src + "input_layernorm.weight", (5120,))
        if layer % 4 == 3:
            attn = src + "self_attn."
            add(dst + "attention/query_key_gate_value", (14336, 5120), PQ2, attention_rows(attn))
            direct(dst + "attention/query_norm", attn + "q_norm.weight", (256,))
            direct(dst + "attention/key_norm", attn + "k_norm.weight", (256,))
            matrix(dst + "attention/output", attn + "o_proj.weight", 5120, 6144)
        else:
            gdn = src + "linear_attn."
            direct(dst + "gdn/a_log", gdn + "A_log", (48,), "FP32", "bf16_to_fp32")
            direct(dst + "gdn/dt_bias", gdn + "dt_bias", (48,), "FP32", "bf16_to_fp32")
            direct(dst + "gdn/convolution", gdn + "conv1d.weight", (4, 10240), transform="conv")
            add(dst + "gdn/a_b_projection", (96, 5120), "BF16", [
                Rows(gdn + "in_proj_a.weight", 0, 48), Rows(gdn + "in_proj_b.weight", 0, 48)])
            add(dst + "gdn/query_key_value_z", (16384, 5120), PQ2, [
                Rows(gdn + "in_proj_qkv.weight", 0, 10240), Rows(gdn + "in_proj_z.weight", 0, 6144)])
            direct(dst + "gdn/norm", gdn + "norm.weight", (128,))
            matrix(dst + "gdn/output", gdn + "out_proj.weight", 5120, 6144)
        direct(dst + "post_attention_norm", src + "post_attention_layernorm.weight", (5120,))
        add(dst + "mlp/gate_up", (34816, 5120), PQ2, [
            Rows(src + "mlp.gate_proj.weight", 0, 17408), Rows(src + "mlp.up_proj.weight", 0, 17408)])
        matrix(dst + "mlp/down", src + "mlp.down_proj.weight", 5120, 17408)
    direct("text/final_norm", "model.language_model.norm.weight", (5120,))
    # The complete vocabulary head (all 248320 rows) serves target verification and
    # is also the source of the optional optimized proposal head.
    add("text/output_head", (248320, 5120), PQ2, [Rows("lm_head.weight", 0, 248320)], "lm_head_all")
    # An exact ranked subset for the optional optimized proposal head. Target
    # verification always uses the complete vocabulary; --lm-head-draft selects
    # this shortlist, omitting it uses the full head for proposals as well.
    add("text/draft_head", (131072, 5120), PQ2, [], "lm_head_selected")
    add("text/draft_head_token_ids", (131072,), "I32", [], "draft_ids")
    direct("mtp/input_projection", "mtp.fc.weight", (5120, 10240))
    direct("mtp/embedding_norm", "mtp.pre_fc_norm_embedding.weight", (5120,))
    direct("mtp/hidden_norm", "mtp.pre_fc_norm_hidden.weight", (5120,))
    direct("mtp/layer/input_norm", "mtp.layers.0.input_layernorm.weight", (5120,))
    # The bonsai MTP transformer layer is stored unquantized in BF16 (only the 64 main
    # decoder layers are PQ2 ternary). The row order Q|K|Gate|V matches the MTP split.
    add("mtp/layer/attention/query_key_gate_value", (14336, 5120), "BF16",
        attention_rows("mtp.layers.0.self_attn."))
    direct("mtp/layer/attention/query_norm", "mtp.layers.0.self_attn.q_norm.weight", (256,))
    direct("mtp/layer/attention/key_norm", "mtp.layers.0.self_attn.k_norm.weight", (256,))
    direct("mtp/layer/attention/output", "mtp.layers.0.self_attn.o_proj.weight", (5120, 6144))
    direct("mtp/layer/post_attention_norm", "mtp.layers.0.post_attention_layernorm.weight", (5120,))
    add("mtp/layer/mlp/gate_up", (34816, 5120), "BF16", [
        Rows("mtp.layers.0.mlp.gate_proj.weight", 0, 17408),
        Rows("mtp.layers.0.mlp.up_proj.weight", 0, 17408)])
    direct("mtp/layer/mlp/down", "mtp.layers.0.mlp.down_proj.weight", (5120, 17408))
    direct("mtp/final_norm", "mtp.norm.weight", (5120,))
    return tuple(entries)


def preflight(source, entries):
    config = json.loads((source.directory / "config.json").read_text())
    text = config["text_config"]
    expected = {"hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 64,
                "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
                "mtp_num_hidden_layers": 1, "vocab_size": 248320,
                "rms_norm_eps": 1e-6, "max_position_embeddings": 262144}
    for key, value in expected.items():
        if text.get(key) != value:
            raise ValueError(f"text_config.{key}: expected {value}")
    quant = config["quantization_config"]
    if (quant.get("bits") != 2 or quant.get("group_size") != 128
            or quant.get("hadamard_block") != 1024):
        raise ValueError("requires the PQ2_0_F16S prism-ternary checkpoint")
    signs = quant.get("signs", {})
    for width in (5120, 6144, 17408):
        if str(width) not in signs:
            raise ValueError(f"quantization_config.signs missing input width {width}")
    for entry in entries:
        spec = entry.spec
        for piece in entry.pieces:
            _, _, meta = source.metadata(piece.source)
            shape = tuple(meta["shape"])
            if entry.transform == "conv":
                source.require(piece.source, "BF16", (10240, 1, 4))
            elif entry.transform == "bf16_to_fp32":
                source.require(piece.source, "BF16", spec.shape)
            elif spec.format == PQ2:
                n, words = shape
                k = words * 16
                if k % 128:
                    raise ValueError(f"{piece.source}: input width {k} not divisible by 128")
                if shape[1:] != (spec.shape[1] // 16,) or piece.begin + piece.count > n:
                    raise ValueError(f"{piece.source}: invalid row mapping for {spec.name}")
                source.require(piece.source, "I32", shape)
                source.require(piece.source.removesuffix(".weight") + ".scales",
                               "F16", (n, k // 128))
            else:
                source.require(piece.source, "BF16", shape)


def draft_shortlist(ranking: Path, tokenizer_dir: Path):
    """Pure-numpy port of draft_head.select_shortlist over the training ranking."""
    forced = read_special_ids(tokenizer_dir)
    total = np.fromfile(ranking, dtype="<i8", count=RANKING_VOCAB)
    if total.size != RANKING_VOCAB:
        raise ValueError(f"ranking file must carry {RANKING_VOCAB} int64 counts per row")
    counts = total[:TOKEN_DOMAIN]
    vocab = counts.size
    order = np.argsort(-counts, kind="stable")
    forced = np.array(sorted({int(t) for t in forced if 0 <= int(t) < vocab}), dtype=np.int64)
    if forced.size >= DRAFT_HEAD_N:
        selected = forced[np.argsort(-counts[forced], kind="stable")]
    else:
        forced_set = set(forced.tolist())
        wanted = DRAFT_HEAD_N - forced.size
        picked = []
        for token_id in order.tolist():
            if token_id not in forced_set:
                picked.append(token_id)
                if len(picked) == wanted:
                    break
        selected = np.concatenate((np.asarray(picked, dtype=np.int64), forced))
        selected = selected[np.argsort(-counts[selected], kind="stable")]
    if selected.size != DRAFT_HEAD_N or len(np.unique(selected)) != DRAFT_HEAD_N:
        raise ValueError("draft shortlist did not produce unique requested rows")
    return np.ascontiguousarray(selected, dtype=np.int64)


def read_special_ids(tokenizer_dir: Path):
    path = Path(tokenizer_dir) / "tokenizer_config.json"
    if not path.is_file():
        return ()
    config = json.loads(path.read_text(encoding="utf-8"))
    return sorted({
        int(token_id)
        for token_id, metadata in config.get("added_tokens_decoder", {}).items()
        if isinstance(metadata, dict) and metadata.get("special", False)
    })


def sign_planes(config):
    """Decode each Hadamard sign vector to the int8 plane the kernel consumes.

    The checkpoint packs ``signs < 0`` MSB-first; unpack the same order and map
    a set bit to -1 and a clear bit to +1.
    """
    signs = {}
    for width, blob in config["quantization_config"]["signs"].items():
        width = int(width)
        bits = np.unpackbits(np.frombuffer(base64.b64decode(blob), dtype=np.uint8))[:width]
        signs[width] = np.where(bits == 1, np.int8(-1), np.int8(1)).tobytes()
    return signs


def payload(source, entry, ctx):
    spec = entry.spec
    if entry.transform == "draft_ids":
        yield ctx.shortlist.astype("<i4").tobytes()
        return
    if entry.transform == "bf16_to_fp32":
        raw = source.raw(entry.pieces[0].source)
        # Expanding BF16 to FP32 inserts 16 zero low bits, with no arithmetic.
        yield b"".join(b"\0\0" + raw[i:i+2] for i in range(0, len(raw), 2))
        return
    if entry.transform == "conv":
        raw = source.raw(entry.pieces[0].source)
        yield b"".join(raw[(channel * 4 + tap) * 2:(channel * 4 + tap) * 2 + 2]
                        for tap in range(4) for channel in range(10240))
        return
    if entry.transform == "lm_head_all":
        k = spec.shape[1]
        geometry = pq2_geometry(PQ2, spec.shape)
        yield ctx.lm_codes.tobytes()
        yield bytes(geometry.scale_plane_offset - geometry.code_plane_bytes)
        yield ctx.lm_scales.tobytes()
        yield bytes(geometry.sign_plane_offset - (geometry.scale_plane_offset
                                                 + geometry.scale_plane_bytes))
        yield ctx.signs[k]
        return
    if entry.transform == "lm_head_selected":
        k = spec.shape[1]
        geometry = pq2_geometry(PQ2, spec.shape)
        codes = ctx.lm_codes[ctx.shortlist]
        scales = ctx.lm_scales[ctx.shortlist]
        yield codes.tobytes()
        yield bytes(geometry.scale_plane_offset - geometry.code_plane_bytes)
        yield scales.tobytes()
        yield bytes(geometry.sign_plane_offset - (geometry.scale_plane_offset
                                                 + geometry.scale_plane_bytes))
        yield ctx.signs[k]
        return
    if spec.format == PQ2:
        k = spec.shape[1]
        geometry = pq2_geometry(PQ2, spec.shape)
        code_stride = k // 4            # int32 code words per row
        for piece in entry.pieces:
            yield from source.chunks(piece.source, piece.begin * code_stride,
                                     piece.count * code_stride)
        yield bytes(geometry.scale_plane_offset - geometry.code_plane_bytes)
        scale_stride = k // 64          # float16 group scales per row
        for piece in entry.pieces:
            scale = piece.source.removesuffix(".weight") + ".scales"
            yield from source.chunks(scale, piece.begin * scale_stride,
                                     piece.count * scale_stride)
        yield bytes(geometry.sign_plane_offset - (geometry.scale_plane_offset
                                                 + geometry.scale_plane_bytes))
        yield ctx.signs[k]
        return
    stride = (spec.shape[1] if len(spec.shape) == 2 else 1) * 2
    for piece in entry.pieces:
        yield from source.chunks(piece.source, piece.begin * stride, piece.count * stride)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ranking", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists; select a new explicit destination")
    if not args.ranking.is_file():
        parser.error(f"ranking file not found: {args.ranking}")
    source = Source(args.model)
    entries = inventory()
    config = json.loads((args.model / "config.json").read_text())
    preflight(source, entries)
    # One verbatim read of the code/scale planes serves both the complete head and
    # the ranked proposal subset.
    lm_codes = np.frombuffer(source.raw("lm_head.weight"), dtype="<i4").reshape(248320, 320)
    lm_scales = np.frombuffer(source.raw("lm_head.scales"), dtype="<f2").reshape(248320, 40)
    shortlist = draft_shortlist(args.ranking, args.model)
    signs = sign_planes(config)
    ctx = PQ2Context(lm_codes, lm_scales, shortlist, signs)
    resources = []
    tok_cfg = json.loads((args.model / "tokenizer_config.json").read_text())
    for name in RESOURCES:
        p = args.model / name
        if name == "chat_template.jinja" and not p.exists():
            # This checkpoint carries the chat template inline in tokenizer_config.json
            # rather than as a sidecar .jinja file; use the embedded string verbatim.
            data = tok_cfg["chat_template"].encode("utf-8")
        else:
            data = p.read_bytes()
        resources.append((name, data))
    if any(not data for _, data in resources):
        raise ValueError("all six frontend resources must be nonempty")
    specs = [entry.spec for entry in entries] + [
        ResourceSpec("frontend/" + name, "raw-bytes-v1", len(data)) for name, data in resources]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    with ArtifactWriter(args.out, ArtifactIdentity("qwen3.8-27b", "pq2-ternary"), specs) as writer:
        for entry in entries:
            writer.write(entry.spec.name, payload(source, entry, ctx))
            print(entry.spec.name, flush=True)
        for name, data in resources:
            writer.write("frontend/" + name, data)
    report = {"identity": "qwen3.8-27b/pq2-ternary", "source": str(args.model.resolve()),
              "output": str(args.out.resolve()), "bytes": args.out.stat().st_size,
              "seconds": time.monotonic() - begin, "tensors": len(entries),
              "code_and_scale_transform": "verbatim codes/scales; no requantization or re-rotation",
              "draft_head": "ranked 131072-row shortlist from the training ranking",
              "execution": "SM70 TP1/TP2 Text/MTP; no Vision/DFlash"}
    args.out.with_suffix(".ninfer.conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()