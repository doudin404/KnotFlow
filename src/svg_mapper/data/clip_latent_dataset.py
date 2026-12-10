from __future__ import annotations

from pathlib import Path
from typing import Any

import json
from bisect import bisect_right
from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from svg_mapper.data.segment_tensor_dataset import (
    ClipFeatureShardStore,
    _read_jsonl,
    _normalize_manifest_path,
    _shard_path_is_npy,
)

_SHA256_HEX_LENGTH = 64


def _clip_model_family(manifest: dict[str, Any]) -> str | None:
    value = manifest.get("model")
    if not value:
        return None
    return str(value).split("@", 1)[0]


def _clip_basis_sha256(manifest: dict[str, Any]) -> str | None:
    for key in ("pretrained_sha256", "clip_basis_sha256"):
        value = str(manifest.get(key, "")).strip().lower()
        if len(value) == _SHA256_HEX_LENGTH and all(
            char in "0123456789abcdef" for char in value
        ):
            return value
    model = str(manifest.get("model", ""))
    if "@" in model:
        value = model.rsplit("@", 1)[-1].strip().lower()
        if len(value) == _SHA256_HEX_LENGTH and all(
            char in "0123456789abcdef" for char in value
        ):
            return value
    return None


class ClipLatentPairDataset(Dataset):
    """Pairs text CLIP features with image/SVG CLIP features for kept SVG samples.

    The segment tensor dataset defines the actual train/val population. This avoids
    training the latent conditioner on source rows that were filtered out by the SVG
    preprocessing pipeline.
    """

    def __init__(
        self,
        segment_root: str | Path,
        image_clip_root: str | Path,
        text_clip_root: str | Path | Sequence[str | Path],
        *,
        cache_segment_shards: bool = True,
        cache_clip_shards: bool = True,
        max_clip_cache_shards: int | None = None,
        random_text_feature_view: bool = False,
        require_clip_basis_identity: bool = False,
    ):
        self.segment_root = Path(segment_root)
        self.segment_manifest_path = self.segment_root / "manifest.json"
        self.segment_manifest = json.loads(self.segment_manifest_path.read_text(encoding="utf-8"))
        self.segment_shards = self.segment_manifest["shards"]
        self.cache_segment_shards = cache_segment_shards
        self._source_cache: dict[int, np.ndarray | list[dict[str, Any]] | None] = {}
        self._ends = []
        total = 0
        for shard in self.segment_shards:
            total += int(shard["num_samples"])
            self._ends.append(total)
        self.image_features = ClipFeatureShardStore(
            image_clip_root,
            cache_shards=cache_clip_shards,
            max_cache_shards=max_clip_cache_shards,
        )
        text_roots = (
            list(text_clip_root)
            if isinstance(text_clip_root, Sequence)
            and not isinstance(text_clip_root, (str, Path))
            else [text_clip_root]
        )
        if not text_roots:
            raise ValueError("At least one text CLIP feature root is required.")
        self.text_feature_views = [
            ClipFeatureShardStore(
                root,
                cache_shards=cache_clip_shards,
                max_cache_shards=max_clip_cache_shards,
            )
            for root in text_roots
        ]
        self.text_features = self.text_feature_views[0]
        self.random_text_feature_view = bool(random_text_feature_view)
        self.require_clip_basis_identity = bool(require_clip_basis_identity)
        self._validate_text_manifest()

    def __len__(self) -> int:
        return int(self.segment_manifest["num_samples"])

    @property
    def image_feature_dim(self) -> int:
        value = self.image_features.feature_dim
        if value is None:
            raise ValueError("Image CLIP feature manifest is missing feature_dim.")
        return value

    @property
    def text_feature_dim(self) -> int:
        value = self.text_features.feature_dim
        if value is None:
            raise ValueError("Text CLIP feature manifest is missing feature_dim.")
        return value

    @property
    def clip_basis_sha256(self) -> str | None:
        return _clip_basis_sha256(self.text_features.manifest)

    @property
    def clip_model_family(self) -> str | None:
        return _clip_model_family(self.text_features.manifest)

    @property
    def clip_open_clip_version(self) -> str | None:
        value = self.text_features.manifest.get("open_clip_version")
        return str(value) if value else None

    def _validate_text_manifest(self) -> None:
        segment_source = _normalize_manifest_path(self.segment_manifest.get("source_path"))
        image_source = _normalize_manifest_path(self.image_features.manifest.get("source_path"))
        if segment_source and image_source and segment_source != image_source:
            raise ValueError(
                "Image CLIP feature source_path does not match segment tensor source_path: "
                f"{self.image_features.manifest_path} has {image_source!r}, "
                f"but {self.segment_manifest_path} has {segment_source!r}."
            )
        image_model = _clip_model_family(self.image_features.manifest)
        image_basis_sha = _clip_basis_sha256(self.image_features.manifest)
        expected_text_version: str | None = None
        if self.require_clip_basis_identity and image_basis_sha is None:
            raise ValueError(
                "Image CLIP feature manifest is missing a verifiable pretrained SHA256: "
                f"{self.image_features.manifest_path}."
            )
        for text_features in self.text_feature_views:
            text_source = _normalize_manifest_path(text_features.manifest.get("source_path"))
            if segment_source and text_source and segment_source != text_source:
                raise ValueError(
                    "Text CLIP feature source_path does not match segment tensor source_path: "
                    f"{text_features.manifest_path} has {text_source!r}, "
                    f"but {self.segment_manifest_path} has {segment_source!r}."
                )
            if self.image_features.feature_dim != text_features.feature_dim:
                raise ValueError(
                    "Text/image CLIP feature dimensions differ: "
                    f"image={self.image_features.feature_dim}, "
                    f"text={text_features.feature_dim}."
                )
            text_model = _clip_model_family(text_features.manifest)
            if image_model and text_model and image_model != text_model:
                raise ValueError(
                    "Text/image CLIP features were produced by different models: "
                    f"image={image_model!r}, text={text_model!r}."
                )
            if self.require_clip_basis_identity:
                text_basis_sha = _clip_basis_sha256(text_features.manifest)
                if text_basis_sha is None:
                    raise ValueError(
                        "Text CLIP feature manifest is missing a verifiable pretrained "
                        f"SHA256: {text_features.manifest_path}."
                    )
                if text_basis_sha != image_basis_sha:
                    raise ValueError(
                        "Text/image CLIP feature bases differ: "
                        f"image={image_basis_sha}, text={text_basis_sha}, "
                        f"text_manifest={text_features.manifest_path}."
                    )
                text_version = text_features.manifest.get("open_clip_version")
                if text_version is None:
                    raise ValueError(
                        "Text CLIP feature manifest is missing open_clip_version: "
                        f"{text_features.manifest_path}."
                    )
                text_version = str(text_version)
                if expected_text_version is None:
                    expected_text_version = text_version
                elif text_version != expected_text_version:
                    raise ValueError(
                        "Text CLIP feature views use different open_clip versions: "
                        f"{expected_text_version!r} != {text_version!r}, "
                        f"text_manifest={text_features.manifest_path}."
                    )

    def _load_source_data(self, shard_index: int):
        if self.cache_segment_shards and shard_index in self._source_cache:
            return self._source_cache[shard_index]
        shard = self.segment_shards[shard_index]
        shard_path = self.segment_root / shard["file"]
        source_data: np.ndarray | list[dict[str, Any]] | None = None
        if _shard_path_is_npy(shard_path, shard, self.segment_manifest):
            source_indices_path = shard_path / "source_indices.npy"
            if source_indices_path.exists():
                source_data = np.load(source_indices_path)
            else:
                metadata = _read_jsonl(shard_path / "metadata.jsonl")
                source_data = metadata or None
        else:
            with np.load(shard_path, allow_pickle=True) as data:
                metadata = [json.loads(str(item)) for item in data["metadata"]]
            source_data = metadata
        if self.cache_segment_shards:
            self._source_cache[shard_index] = source_data
        return source_data

    def source_index_for_dataset_index(self, index: int) -> int:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = bisect_right(self._ends, index)
        shard_start = 0 if shard_index == 0 else self._ends[shard_index - 1]
        local_index = index - shard_start
        source_data = self._load_source_data(shard_index)
        if isinstance(source_data, np.ndarray):
            return int(source_data[local_index])
        if isinstance(source_data, list):
            metadata = source_data[local_index]
            return int(metadata.get("source_index", metadata.get("index", index)))
        return int(index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        source_index = self.source_index_for_dataset_index(index)
        image_feature = self.image_features.get(source_index)
        text_view_index = (
            int(torch.randint(len(self.text_feature_views), (1,)).item())
            if self.random_text_feature_view and len(self.text_feature_views) > 1
            else 0
        )
        text_feature = self.text_feature_views[text_view_index].get(source_index)
        return {
            "image_clip_feature": image_feature.float()
            if isinstance(image_feature, torch.Tensor)
            else torch.as_tensor(image_feature, dtype=torch.float32),
            "text_clip_feature": text_feature.float()
            if isinstance(text_feature, torch.Tensor)
            else torch.as_tensor(text_feature, dtype=torch.float32),
            "source_index": source_index,
            "dataset_index": index,
            "text_feature_view_index": text_view_index,
        }
