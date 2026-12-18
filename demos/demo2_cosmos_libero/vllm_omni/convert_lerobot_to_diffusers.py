#!/usr/bin/env python3
"""CPU-only conversion of LeRobot Cosmos3 (Edge or Nano) LIBERO safetensors.

Bypasses NVIDIA cosmos-framework's convert_model_to_diffusers and directly
remaps LeRobot MoT/action/VAE/vision tensors into the Diffusers layout consumed
by vLLM-Omni (Cosmos3EdgeVFMTransformer for Edge, Cosmos3VFMTransformer for Nano).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import prod
import os
from pathlib import Path
import shutil
import struct
import tempfile
from urllib.request import urlopen

ASSETS = Path(__file__).with_name("assets")
SOURCE_REPO = "lerobot/Cosmos3-Edge-Policy-LIBERO"
REFERENCE_REPO = "nvidia/Cosmos3-Edge-Policy-DROID@acdc72b2dec7057255a43b9a9c35f8e1d5bd69ab"
NANO_SOURCE_REPO = "lerobot/Cosmos3-Nano-Policy-LIBERO"
NANO_REFERENCE_REPO = "nvidia/Cosmos3-Nano-Policy-DROID@c119c87dc4cca33ddb6b904db93c1348d51db31f"
BASE_VAE_REVISION = "09e9b1216e26fbd0e7e3e8472b0b5e5953335c81"
NETWORK = "model.network."
LANGUAGE = "mot_backbone.model.language_model."
SPACE = "frame_wise_relative_rot6d"
POLICY_CONFIG = {
    "image_resolution": [256, 512],
    "n_external_cameras": 1,
    "needs_wrist_camera": True,
    "needs_stereo_camera": False,
    "needs_session_id": False,
    "action_horizon": 16,
    "action_dim": 10,
    "action_space": SPACE,
    "domain_id": 5,
    "normalized_actions": True,
}
COMPONENT_FILES = {
    "transformer": "diffusion_pytorch_model.safetensors",
    "vae": "diffusion_pytorch_model.safetensors",
    "vision_encoder": "model.safetensors",
}
TOKENIZER_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")
STATS_NAME = "libero_native_frame_wise_relative_rot6d.json"
DTYPE_BYTES = {"BF16": 2, "F32": 4, "F16": 2, "F64": 8, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1}

# Embodiment-agnostic MoT/action/VAE mappings shared by Edge and Nano
# (reconciled against huggingface/lerobot PR #5134 modeling_cosmos3.py and
# vLLM-Omni pipeline_cosmos3.py:_remap_ckpt_key).
COMMON_LAYER_RENAMES = {
    "input_layernorm_gen.weight": "input_layernorm_moe_gen.weight",
    "post_attention_layernorm_gen.weight": "post_attention_layernorm_moe_gen.weight",
    "mlp_gen.up_proj.weight": "mlp_moe_gen.up_proj.weight",
    "mlp_gen.down_proj.weight": "mlp_moe_gen.down_proj.weight",
    "self_attn.q_proj.weight": "self_attn.to_q.weight",
    "self_attn.k_proj.weight": "self_attn.to_k.weight",
    "self_attn.v_proj.weight": "self_attn.to_v.weight",
    "self_attn.o_proj.weight": "self_attn.to_out.weight",
    "self_attn.q_proj_gen.weight": "self_attn.add_q_proj.weight",
    "self_attn.k_proj_gen.weight": "self_attn.add_k_proj.weight",
    "self_attn.v_proj_gen.weight": "self_attn.add_v_proj.weight",
    "self_attn.o_proj_gen.weight": "self_attn.to_add_out.weight",
    "self_attn.q_norm_gen.weight": "self_attn.norm_added_q.weight",
    "self_attn.k_norm_gen.weight": "self_attn.norm_added_k.weight",
}
TOP_RENAMES = {
    "action_modality_embed.weight": "action_modality_embed",
    "action2llm.fc.weight": "action_proj_in.fc.weight",
    "action2llm.bias.weight": "action_proj_in.bias.weight",
    "llm2action.fc.weight": "action_proj_out.fc.weight",
    "llm2action.bias.weight": "action_proj_out.bias.weight",
    "vae2llm.weight": "proj_in.weight", "vae2llm.bias": "proj_in.bias",
    "llm2vae.weight": "proj_out.weight", "llm2vae.bias": "proj_out.bias",
    "mot_backbone.lm_head.weight": "lm_head.weight",
    LANGUAGE + "embed_tokens.weight": "embed_tokens.weight",
    LANGUAGE + "norm.weight": "norm.weight",
    LANGUAGE + "norm_gen.weight": "norm_moe_gen.weight",
    **{f"time_embedder.linear_{n}.{p}": f"time_embedder.linear_{n}.{p}"
       for n in (1, 2) for p in ("weight", "bias")},
}


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    lerobot_type: str
    source_repo: str
    reference_repo: str
    num_layers: int
    backbone_type: str | None  # None for Nano so vLLM-Omni selects Cosmos3VFMTransformer
    schema_file: str
    transformer_config_file: str
    model_index_file: str
    vision_encoder_config_file: str | None
    layer_renames: dict[str, str]
    layer_identity: frozenset[str]
    vision_prefixes: tuple[str, ...]
    vision_strip_prefix: str
    expected_params: int

    @property
    def layer_indices(self) -> frozenset[str]:
        return frozenset(map(str, range(self.num_layers)))


BACKBONES: dict[str, BackboneSpec] = {
    "edge": BackboneSpec(
        name="edge",
        lerobot_type="cosmos3_edge",
        source_repo=SOURCE_REPO,
        reference_repo=REFERENCE_REPO,
        num_layers=28,
        backbone_type="cosmos3_edge_nemotron_dense",
        schema_file="droid_tensor_schema.json",
        transformer_config_file="transformer_config.json",
        model_index_file="model_index.json",
        vision_encoder_config_file=None,
        layer_renames=COMMON_LAYER_RENAMES,
        layer_identity=frozenset({
            "input_layernorm.weight", "post_attention_layernorm.weight",
            "mlp.up_proj.weight", "mlp.down_proj.weight",
            "self_attn.k_norm_und_for_gen.weight",
        }),
        vision_prefixes=("mot_backbone.model.visual.", "mot_backbone.model.projector."),
        vision_strip_prefix="mot_backbone.",
        expected_params=4_563_688_396,
    ),
    "nano": BackboneSpec(
        name="nano",
        lerobot_type="cosmos3_nano",
        source_repo=NANO_SOURCE_REPO,
        reference_repo=NANO_REFERENCE_REPO,
        num_layers=36,
        backbone_type=None,
        schema_file="nano_droid_tensor_schema.json",
        transformer_config_file="nano_transformer_config.json",
        model_index_file="nano_model_index.json",
        vision_encoder_config_file="nano_vision_encoder_config.json",
        layer_renames={
            **COMMON_LAYER_RENAMES,
            "mlp_gen.gate_proj.weight": "mlp_moe_gen.gate_proj.weight",
            "self_attn.q_norm.weight": "self_attn.norm_q.weight",
            "self_attn.k_norm.weight": "self_attn.norm_k.weight",
        },
        layer_identity=frozenset({
            "input_layernorm.weight", "post_attention_layernorm.weight",
            "mlp.up_proj.weight", "mlp.down_proj.weight", "mlp.gate_proj.weight",
        }),
        vision_prefixes=("mot_backbone.model.visual.",),
        vision_strip_prefix="mot_backbone.model.visual.",
        expected_params=16_454_213_580,
    ),
}


def get_backbone_spec(backbone: str) -> BackboneSpec:
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown Cosmos3 backbone: {backbone!r}; expected one of {sorted(BACKBONES)}")
    return BACKBONES[backbone]


def detect_backbone(weights: dict[str, TensorSpan], config: dict | None = None) -> str:
    """Infer 'edge' or 'nano' from LeRobot config.json and/or tensor header keys."""
    if config is not None:
        cfg_type = config.get("type")
        for name, spec in BACKBONES.items():
            if cfg_type == spec.lerobot_type:
                return name
    has_edge_marker = any(
        ".k_norm_und_for_gen." in k or k.startswith(NETWORK + "mot_backbone.model.projector.")
        for k in weights
    )
    has_nano_marker = any(
        ".mlp.gate_proj." in k or ".self_attn.q_norm." in k or ".layers.28." in k
        for k in weights
    )
    if has_edge_marker and not has_nano_marker:
        return "edge"
    if has_nano_marker and not has_edge_marker:
        return "nano"
    raise ValueError("Cannot unambiguously infer Cosmos3 backbone (edge vs nano); pass --backbone explicitly")


def remap_key(source: str, *, backbone: str = "edge") -> tuple[str, str] | None:
    """Return (component, tensor name). Plan validation checks exact target schema."""
    spec = get_backbone_spec(backbone)
    if not source.startswith(NETWORK):
        return None
    key = source[len(NETWORK):]
    if key in TOP_RENAMES:
        return "transformer", TOP_RENAMES[key]
    if key.startswith("vae."):
        return "vae", key[len("vae."):]
    if key.startswith(spec.vision_prefixes):
        return "vision_encoder", key[len(spec.vision_strip_prefix):]
    if key.startswith(LANGUAGE + "layers."):
        layer, _, suffix = key[len(LANGUAGE + "layers."):].partition(".")
        if layer in spec.layer_indices:
            mapped = spec.layer_renames.get(suffix, suffix if suffix in spec.layer_identity else None)
            if mapped:
                return "transformer", f"layers.{layer}.{mapped}"
    return None


@dataclass(frozen=True)
class TensorSpan:
    path: Path
    offset: int  # absolute file offset
    nbytes: int
    dtype: str
    shape: tuple[int, ...]


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def read_header(path: Path, *, header_only: bool = False) -> tuple[dict[str, TensorSpan], str]:
    """Read only metadata, preserving BF16/F32 bytes without Torch/NumPy casts."""
    with path.open("rb") as f:
        prefix = f.read(8)
        length = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= length <= 100_000_000:
            raise ValueError(f"Invalid safetensors header length: {path}")
        raw = f.read(length)
        if len(raw) != length:
            raise ValueError(f"Truncated safetensors header: {path}")
    records = json.loads(raw, object_pairs_hook=unique_object)
    records.pop("__metadata__", None)
    result = {}
    cursor = 0
    for key, meta in sorted(records.items(), key=lambda kv: tuple(kv[1]["data_offsets"])):
        start, end = meta["data_offsets"]
        dtype, shape = meta["dtype"], tuple(meta["shape"])
        if any(type(v) is not int or v < 0 for v in (*shape, start, end)):
            raise ValueError(f"Invalid shape or offsets for {path}:{key}")
        if start != cursor or end < start or end - start != prod(shape) * DTYPE_BYTES[dtype]:
            raise ValueError(f"Invalid byte range for {path}:{key}")
        result[key] = TensorSpan(path, 8 + length + start, end - start, dtype, shape)
        cursor = end
    if not header_only and path.stat().st_size != 8 + length + cursor:
        raise ValueError(f"Safetensors file size disagrees with header: {path}")
    return result, hashlib.sha256(prefix + raw).hexdigest()


def load_schema(backbone: str = "edge") -> dict:
    spec = get_backbone_spec(backbone)
    return json.loads((ASSETS / spec.schema_file).read_text())


def plan_conversion(source, schema, allow_missing=(), fallback_vae=None, *, backbone: str = "edge"):
    """Require complete, one-to-one coverage with matching shape/dtype.

    Exceptions are exact source names for extras or component/name for missing
    targets, never globs or shape/dtype overrides. Return a printable audit.
    """
    exceptions = set(allow_missing)
    used = set()
    errors = []
    planned = defaultdict(dict)
    rows = []
    tensors = [(key, span, remap_key(key, backbone=backbone)) for key, span in sorted(source.items())]
    if fallback_vae is not None:
        if any(name.startswith(NETWORK + "vae.") for name in source):
            raise ValueError("Refusing to mix checkpoint and base VAE weights")
        tensors += [(f"base-vae:{name}", span, ("vae", name)) for name, span in sorted(fallback_vae.items())]
    for name, span, dest in tensors:
        target = None
        if dest is not None:
            component, key = dest
            target = f"{component}/{key}"
        row = {"source": name, "shape": list(span.shape), "dtype": span.dtype, "target": target}
        rows.append(row)
        if dest is None or key not in schema.get(component, {}):
            if name in exceptions:
                used.add(name)
                row["status"] = "skipped-allowed"
            else:
                errors.append(f"unmapped/extra source: {name} (candidate {target})")
            continue
        if key in planned[component]:
            errors.append(f"duplicate target: {target} (from {name})")
        expected = schema[component][key]
        actual = [span.dtype, *span.shape]
        if actual != expected:
            errors.append(f"{name} -> {target}: got {actual}; expected {expected}")
        planned[component][key] = span
    for component, spec in schema.items():
        for key in sorted(spec.keys() - planned[component].keys()):
            target = f"{component}/{key}"
            if target in exceptions:
                used.add(target)
                rows.append({"source": None, "target": target, "status": "missing-allowed"})
            else:
                errors.append(f"missing target: {target}")
    if exceptions - used:
        errors.append(f"unused --allow-missing entries: {sorted(exceptions - used)}")
    if errors:
        raise ValueError("Conversion rejected:\n" + "\n".join(errors))
    return planned, rows


def write_safetensors(path: Path, tensors: dict[str, TensorSpan]) -> None:
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    # Retain source file order for sequential I/O while rewriting the header.
    ordered = sorted(tensors.items(), key=lambda item: (item[1].path, item[1].offset))
    for key, span in ordered:
        header[key] = {"dtype": span.dtype, "shape": span.shape, "data_offsets": [offset, offset + span.nbytes]}
        offset += span.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("xb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for _, span in ordered:
            with span.path.open("rb") as src:
                src.seek(span.offset)
                left = span.nbytes
                while left:
                    data = src.read(min(8 * 1024**2, left))
                    if not data:
                        raise IOError(f"Truncated tensor in {span.path}")
                    out.write(data)
                    left -= len(data)


def write_component(root: Path, component: str, tensors: dict[str, TensorSpan], max_bytes: int) -> None:
    root.mkdir()
    filename = COMPONENT_FILES[component]
    if component != "transformer":
        write_safetensors(root / filename, tensors)
        return
    shards = [{}]
    nbytes = 0
    for key, span in sorted(tensors.items(), key=lambda item: item[1].offset):
        if shards[-1] and nbytes + span.nbytes > max_bytes:
            shards.append({})
            nbytes = 0
        shards[-1][key] = span
        nbytes += span.nbytes
    if len(shards) == 1:
        write_safetensors(root / filename, shards[0])
        return
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        shard_name = f"{Path(filename).stem}-{i:05d}-of-{len(shards):05d}.safetensors"
        write_safetensors(root / shard_name, shard)
        weight_map.update(dict.fromkeys(shard, shard_name))
    dump(root / f"{filename}.index.json", {
        "metadata": {"total_size": sum(t.nbytes for t in tensors.values())}, "weight_map": weight_map,
    })


def dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def resolve_source(path: Path, *, backbone: str = "auto") -> Path:
    """File, snapshot/local folder, per-repo HF cache, or HF hub directory."""
    if path.is_file():
        return path
    if (path / "model.safetensors").is_file():
        return path / "model.safetensors"
    repos = [BACKBONES[backbone].source_repo] if backbone in BACKBONES else [s.source_repo for s in BACKBONES.values()]
    for repo in repos:
        cache_name = "models--" + repo.replace("/", "--")
        for cache in (path, path / cache_name, path / "hub" / cache_name):
            ref = cache / "refs" / "main"
            if ref.is_file():
                weights = cache / "snapshots" / ref.read_text().strip() / "model.safetensors"
                if weights.is_file():
                    return weights
    raise FileNotFoundError(f"No model.safetensors at {path}; pass a complete snapshot or model file")


def validate_lerobot_postprocessor(source: Path) -> tuple[str, dict]:
    """Validate LeRobot QUANTILES postprocessor JSON + safetensors without converting format."""
    from safetensors import safe_open

    postprocessor = json.loads((source / "policy_postprocessor.json").read_text())
    step = next((s for s in postprocessor.get("steps", []) if s.get("registry_name") == "unnormalizer_processor"), None)
    if step is None:
        raise ValueError("Missing unnormalizer_processor step in policy_postprocessor.json")
    cfg = step.get("config", {})
    if cfg.get("norm_map", {}).get("ACTION") != "QUANTILES":
        raise ValueError("Expected the released LeRobot QUANTILES postprocessor")
    eps = float(cfg.get("eps", 0.0))
    if eps <= 0:
        raise ValueError(f"Expected positive eps in policy_postprocessor.json, got {eps!r}")
    filename = step.get("state_file", "")
    if not filename or Path(filename).name != filename:
        raise ValueError(f"Invalid stats filename: {filename!r}")
    state_path = source / filename
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot postprocessor safetensors: {state_path}")
    with safe_open(state_path, framework="numpy") as f:
        q01 = f.get_tensor("action.q01").tolist()
        q99 = f.get_tensor("action.q99").tolist()
    if len(q01) != 10 or len(q99) != 10 or any(lo > hi for lo, hi in zip(q01, q99)):
        raise ValueError("Expected ordered 10-D action.q01/q99 in LeRobot postprocessor safetensors")
    return filename, {"norm_mode": "QUANTILES", "state_file": filename, "eps": eps}


def validate_lerobot_preprocessor(source: Path) -> dict:
    """Validate LeRobot policy_preprocessor.json cosmos3_prompt_processor contract."""
    preprocessor = json.loads((source / "policy_preprocessor.json").read_text())
    step = next((s for s in preprocessor.get("steps", []) if s.get("registry_name") == "cosmos3_prompt_processor"), None)
    if step is None:
        raise ValueError("Missing cosmos3_prompt_processor step in policy_preprocessor.json")
    cfg = step.get("config", {})
    if (not isinstance(cfg.get("view_description"), str)
            or float(cfg.get("fps", 0)) != 20.0
            or int(cfg.get("chunk_size", 0)) != 16
            or cfg.get("use_state") is not False):
        raise ValueError(f"Unexpected cosmos3_prompt_processor config for LIBERO: {cfg!r}")
    return cfg


def validate_source_config(config: dict, *, backbone: str = "edge") -> None:
    spec = get_backbone_spec(backbone)
    expected = {
        "type": spec.lerobot_type,
        "chunk_size": 16,
        "max_action_dim": 64,
        "use_state": False,
        "domain_id": 5,
        "fps": 20,
        "sampling_shift": 5.0,
        "sampler": "unipc",
        "guidance_scale": 1.0,
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Expected released {spec.name} LIBERO configuration fields: {expected}")


def _vae_configs_match(candidate: dict, reference: dict) -> bool:
    """Compare Wan2.2 VAE configs ignoring _diffusers_version metadata."""
    c = {k: v for k, v in candidate.items() if k != "_diffusers_version"}
    r = {k: v for k, v in reference.items() if k != "_diffusers_version"}
    return c == r


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="model.safetensors, snapshot/local folder, or HF cache")
    parser.add_argument("output", type=Path, help="new model directory; audit is output.audit.json beside it")
    parser.add_argument("--backbone", choices=("auto", *BACKBONES.keys()), default="auto",
                        help="Cosmos3 backbone variant (auto detects edge vs nano from config/header)")
    parser.add_argument("--assets-dir", type=Path, help="LeRobot config/tokenizer/processor directory (default: beside source)")
    parser.add_argument("--allow-missing", nargs="+", action="extend", default=[], metavar="EXACT_KEY",
                        help="allow exact extra source names or missing component/target names; may be repeated")
    vae_group = parser.add_mutually_exclusive_group()
    vae_group.add_argument("--base-vae", type=Path, help="nvidia/Cosmos3-Edge snapshot or its vae/ directory")
    vae_group.add_argument("--download-base-vae", action="store_true", help="fetch the two Wan2.2 VAE files, only if absent")
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--header-only", action="store_true", help="audit an HTTP Range prefix; write audit, not weights")
    args = parser.parse_args(argv)

    src = resolve_source(args.source, backbone=args.backbone)
    source_assets = args.assets_dir or src.parent
    target = args.output.absolute()
    audit_path = target.with_name(target.name + ".audit.json")
    if target.exists() or audit_path.exists():
        parser.error(f"destination or audit already exists: {target}, {audit_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    weights, header_sha = read_header(src, header_only=args.header_only)
    config = None
    if not args.header_only or (source_assets / "config.json").is_file():
        if (source_assets / "config.json").is_file():
            config = json.loads((source_assets / "config.json").read_text())
    backbone = detect_backbone(weights, config) if args.backbone == "auto" else args.backbone
    spec = get_backbone_spec(backbone)
    schema = load_schema(backbone)
    has_vae = any(k.startswith(NETWORK + "vae.") for k in weights)
    if has_vae and (args.base_vae or args.download_base_vae):
        parser.error("source includes VAE weights; do not supply a base VAE")
    if not has_vae and not (args.base_vae or args.download_base_vae):
        parser.error("source has no VAE; explicitly choose --base-vae or --download-base-vae")

    with tempfile.TemporaryDirectory(prefix=".cosmos-convert-", dir=target.parent) as temp:
        work = Path(temp)
        vae_config = ASSETS / "vae_config.json"
        fallback = None
        fallback_sha = None
        if not has_vae:
            base = args.base_vae
            if args.download_base_vae:
                base = work / "base-vae"
                base.mkdir()
                for name in ("config.json", COMPONENT_FILES["vae"]):
                    url = args.hf_endpoint.rstrip("/") + f"/nvidia/Cosmos3-Edge/resolve/{BASE_VAE_REVISION}/vae/{name}"
                    with urlopen(url, timeout=120) as response, (base / name).open("xb") as f:
                        shutil.copyfileobj(response, f, length=8 * 1024**2)
            if (base / "vae").is_dir():
                base = base / "vae"
            vae_config = base / "config.json"
            if not _vae_configs_match(json.loads(vae_config.read_text()), json.loads((ASSETS / "vae_config.json").read_text())):
                raise ValueError("Base VAE config differs from the verified Wan2.2 component config")
            fallback, fallback_sha = read_header(base / COMPONENT_FILES["vae"])
        planned, rows = plan_conversion(weights, schema, args.allow_missing, fallback, backbone=backbone)
        print("SOURCE\tSHAPE\tDTYPE\tTARGET")
        for row in rows:
            print(f"{row['source']}\t{row.get('shape', '-')}\t{row.get('dtype', '-')}\t"
                  f"{row['target']}" + (f" [{row['status']}]" if "status" in row else ""))
        total_params = sum(prod(span.shape) for span in weights.values())
        report = {
            "backbone": backbone,
            "total_params": total_params,
            "expected_params": spec.expected_params,
            "source_file": str(src),
            "source_header_sha256": header_sha,
            "schema_reference": spec.reference_repo,
            "fallback_vae_header_sha256": fallback_sha,
            "header_only": args.header_only,
            "allowed_exceptions": args.allow_missing,
            "counts": {k: len(v) for k, v in planned.items()},
            "mapping": rows,
        }
        if not args.header_only:
            if config is None:
                raise FileNotFoundError(f"Missing config.json in {source_assets}")
            validate_source_config(config, backbone=backbone)
            state_filename, post_meta = validate_lerobot_postprocessor(source_assets)
            pre_meta = validate_lerobot_preprocessor(source_assets)
            report["lerobot_postprocessor"] = post_meta
            report["lerobot_prompt_processor"] = pre_meta
            for name in TOKENIZER_FILES:
                if not (source_assets / "tokenizer" / name).is_file():
                    raise FileNotFoundError(f"Missing tokenizer/{name} in {source_assets}")
            model = work / "model"
            model.mkdir()
            for component in schema:
                write_component(model / component, component, planned[component], max_bytes=5_000_000_000)
            shutil.copyfile(ASSETS / spec.transformer_config_file, model / "transformer/config.json")
            shutil.copyfile(vae_config, model / "vae/config.json")
            if spec.vision_encoder_config_file is not None:
                shutil.copyfile(ASSETS / spec.vision_encoder_config_file, model / "vision_encoder/config.json")
            (model / "scheduler").mkdir()
            shutil.copyfile(ASSETS / "scheduler_config.json", model / "scheduler/scheduler_config.json")
            (model / "text_tokenizer").mkdir()
            for name in TOKENIZER_FILES:
                shutil.copyfile(source_assets / "tokenizer" / name, model / "text_tokenizer" / name)
            shutil.copyfile(ASSETS / spec.model_index_file, model / "model_index.json")
            lerobot_policy_config = dict(POLICY_CONFIG, policy_variant="lerobot")
            top_config = {
                "model_type": "cosmos3_omni",
                "architectures": ["Cosmos3OmniDiffusersPipeline"],
                "policy_server_config": lerobot_policy_config,
            }
            if spec.backbone_type is not None:
                top_config["backbone_type"] = spec.backbone_type
            dump(model / "config.json", top_config)
            dump(model / "policy_server_config.json", lerobot_policy_config)
            # Preserve LeRobot's native QUANTILES postprocessor and prompt preprocessor
            # verbatim; never emit NVIDIA's official libero_native_frame_wise_relative_rot6d.json.
            shutil.copyfile(source_assets / "policy_postprocessor.json", model / "policy_postprocessor.json")
            shutil.copyfile(source_assets / state_filename, model / state_filename)
            shutil.copyfile(source_assets / "policy_preprocessor.json", model / "policy_preprocessor.json")
            model.rename(target)
        dump(work / "audit.json", report)
        (work / "audit.json").rename(audit_path)


if __name__ == "__main__":
    main()
