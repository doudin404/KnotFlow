"""Encode the raw SVG renderings for the source rows retained by preprocessing."""

import argparse
import hashlib
import io
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segment_tensor"))

from process import DATASETS, iter_dataset_samples  # noqa: E402
from svg_mapper.data.feature_shard_manifest import feature_source_index_metadata  # noqa: E402


def retained_indices(root, manifest):
    indices = set()
    for shard in manifest["shards"]:
        values = np.load(root / shard["file"] / "source_indices.npy", allow_pickle=False)
        indices.update(map(int, values))
    if len(indices) != manifest["num_samples"]:
        raise ValueError("Segment manifest has duplicate or missing source indices.")
    return indices


def render(svg):
    from resvg_py import svg_to_bytes

    with Image.open(io.BytesIO(svg_to_bytes(svg_string=svg))) as image:
        foreground = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, "white")
        canvas.alpha_composite(foreground)
        return canvas.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("Batch size and workers must be positive.")
    import open_clip

    base = args.segment_root
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    name, source = manifest["dataset"], manifest["source_path"]
    expected = retained_indices(base, manifest)
    to_encode = ((index, DATASETS[name]["parser"](sample)["svg"])
                 for index, sample in iter_dataset_samples(name, source) if index in expected)
    model_name = "ViT-H-14"
    device = torch.device(args.device)
    model, _, transform = open_clip.create_model_and_transforms(
        model_name, pretrained=str(args.pretrained), device=device
    )
    model.eval()
    digest = hashlib.sha256()
    with args.pretrained.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    shards, pending, source_indices = [], [], []

    def flush():
        if not pending:
            return
        relative = f"shards/shard_{len(shards):06d}"
        target = root / relative
        target.mkdir(parents=True)
        np.save(target / "features.npy", np.concatenate(pending))
        np.save(target / "source_indices.npy", np.asarray(source_indices, dtype=np.int64))
        shards.append({"file": relative, "storage_format": "npy", **feature_source_index_metadata(source_indices)})
        pending.clear()
        source_indices.clear()

    seen = set()
    with ThreadPoolExecutor(args.workers) as pool, torch.inference_mode():
        while batch := list(itertools.islice(to_encode, args.batch_size)):
            indices, raw_svgs = zip(*batch)
            images = torch.stack([transform(image) for image in pool.map(render, raw_svgs)]).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                features = model.encode_image(images)
            embedding = normalize(features.float(), dim=-1).cpu().numpy().astype(np.float16)
            pending.append(embedding)
            source_indices.extend(indices)
            seen.update(indices)
            if len(source_indices) >= 4096:
                flush()
    flush()
    if not seen or seen != expected:
        raise ValueError(f"Image feature extraction missed {len(expected - seen)} retained source rows.")
    output = {
        "dataset": name, "source_path": source,
        "model": f"open_clip:{model_name}:{args.pretrained}",
        "pretrained_sha256": digest.hexdigest(), "open_clip_version": open_clip.__version__,
        "storage_format": "npy", "feature_dim": int(embedding.shape[1]),
        "num_samples": len(seen), "shards": shards,
    }
    (root / "manifest.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
