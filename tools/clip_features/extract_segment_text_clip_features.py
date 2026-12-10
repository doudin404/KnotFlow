from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from svg_mapper.data.feature_shard_manifest import feature_source_index_metadata  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_iconshop_label(label: str) -> str:
    terms = dict.fromkeys(term.strip() for term in label.split("/") if term.strip())
    return "/".join(terms)


def load_open_clip_text_encoder(model_name: str, pretrained: str, device: torch.device):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()

    @torch.inference_mode()
    def encode(texts: list[str]) -> torch.Tensor:
        tokens = tokenizer(texts).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            features = model.encode_text(tokens)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    return encode


def write_shard(
    shards_dir: Path,
    shard_index: int,
    features: list[np.ndarray],
    source_indices: list[int],
    metadata: list[dict[str, object]],
    *,
    dtype: str,
) -> dict[str, object]:
    path = shards_dir / f"shard_{shard_index:06d}"
    path.mkdir(parents=True, exist_ok=False)
    feature_array = np.asarray(features, dtype=np.float16 if dtype == "float16" else np.float32)
    source_array = np.asarray(source_indices, dtype=np.int64)
    np.save(path / "features.npy", feature_array)
    np.save(path / "source_indices.npy", source_array)
    with (path / "metadata.jsonl").open("w", encoding="utf-8") as file:
        for item in metadata:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {
        "file": f"shards/shard_{shard_index:06d}",
        "storage_format": "npy",
        **feature_source_index_metadata(source_array),
    }


def load_segment_shard(
    segment_root: Path,
    shard: dict[str, object],
) -> tuple[np.ndarray, list[dict[str, object]]]:
    shard_path = segment_root / str(shard["file"])
    if not shard_path.is_dir():
        raise ValueError(f"Expected an npy shard directory, got {shard_path}")
    source_indices = np.load(shard_path / "source_indices.npy")
    metadata = [
        json.loads(line)
        for line in (shard_path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = int(shard["num_samples"])
    if len(source_indices) != expected or len(metadata) != expected:
        raise ValueError(
            f"{shard_path}: expected {expected} records, got "
            f"{len(source_indices)} source indices and {len(metadata)} metadata rows"
        )
    for position, (source_index, item) in enumerate(zip(source_indices, metadata, strict=True)):
        metadata_source = int(item.get("source_index", source_index))
        if metadata_source != int(source_index):
            raise ValueError(
                f"{shard_path}: source index mismatch at row {position}: "
                f"{int(source_index)} != {metadata_source}"
            )
    return source_indices, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract text CLIP features aligned to a processed segment dataset."
    )
    parser.add_argument("--segment-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--model", default="ViT-H-14")
    parser.add_argument("--pretrained", default="laion2b_s32b_b79k")
    parser.add_argument(
        "--model-id",
        help="Stable manifest model identifier when --pretrained is a local weight path.",
    )
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument("--feature-dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()

    segment_root = args.segment_root.resolve()
    segment_manifest = json.loads((segment_root / "manifest.json").read_text(encoding="utf-8"))
    iconshop = segment_manifest["dataset"].startswith("iconshop_")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output_dir}")
    shards_dir = output_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encode = load_open_clip_text_encoder(args.model, args.pretrained, device)
    import open_clip

    pretrained_path = Path(args.pretrained).expanduser()
    pretrained_sha256 = (
        sha256_file(pretrained_path.resolve()) if pretrained_path.is_file() else None
    )
    output_shards: list[dict[str, object]] = []
    shard_features: list[np.ndarray] = []
    shard_sources: list[int] = []
    shard_metadata: list[dict[str, object]] = []
    output_shard_index = 0
    total = 0
    feature_dim: int | None = None

    def flush() -> None:
        nonlocal output_shard_index, shard_features, shard_sources, shard_metadata
        if not shard_sources:
            return
        output_shards.append(
            write_shard(
                shards_dir,
                output_shard_index,
                shard_features,
                shard_sources,
                shard_metadata,
                dtype=args.feature_dtype,
            )
        )
        output_shard_index += 1
        shard_features = []
        shard_sources = []
        shard_metadata = []

    pending_texts: list[str] = []
    pending_rows: list[tuple[int, dict[str, object], str]] = []

    def encode_pending() -> None:
        nonlocal total, feature_dim
        if not pending_texts:
            return
        encoded = encode(pending_texts).detach().cpu().float().numpy()
        feature_dim = int(encoded.shape[-1])
        for feature, (source_index, item, prompt) in zip(encoded, pending_rows, strict=True):
            shard_features.append(feature)
            shard_sources.append(source_index)
            shard_metadata.append(
                {
                    "source_index": source_index,
                    "text": str(item.get(args.text_field, "")),
                    "prompt": prompt,
                }
            )
            total += 1
            if len(shard_sources) >= args.shard_size:
                flush()
        pending_texts.clear()
        pending_rows.clear()

    for shard in tqdm(segment_manifest["shards"], desc=str(segment_manifest["dataset"])):
        source_indices, metadata = load_segment_shard(segment_root, shard)
        for source_index, item in zip(source_indices, metadata, strict=True):
            text = str(item.get(args.text_field, "")).strip()
            if not text:
                raise ValueError(
                    f"Missing {args.text_field!r} for source_index={int(source_index)}"
                )
            prompt = clean_iconshop_label(text) if iconshop else text
            pending_texts.append(prompt)
            pending_rows.append((int(source_index), item, prompt))
            if len(pending_texts) >= args.batch_size:
                encode_pending()
    encode_pending()
    flush()

    expected = int(segment_manifest["num_samples"])
    if total != expected:
        raise RuntimeError(f"Expected {expected} encoded samples, got {total}")
    manifest = {
        "dataset": segment_manifest["dataset"],
        "source_path": segment_manifest.get("source_path"),
        "model": args.model_id or f"open_clip:{args.model}:{args.pretrained}",
        "pretrained_source": args.pretrained,
        "pretrained_sha256": pretrained_sha256,
        "open_clip_version": getattr(open_clip, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "feature_dim": feature_dim,
        "num_samples": total,
        "text_field": args.text_field,
        "text_transform": "iconshop_label_raw_all" if iconshop else "raw",
        "feature_dtype": args.feature_dtype,
        "storage_format": "npy",
        "shard_size": args.shard_size,
        "feature_shard_manifest_version": 2,
        "segment_manifest": str(segment_root / "manifest.json"),
        "shards": output_shards,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(output_dir), "num_samples": total}))


if __name__ == "__main__":
    main()
