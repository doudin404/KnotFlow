from __future__ import annotations

import json
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from svg_mapper.data.feature_shard_manifest import (
    ROW_MAPPING_CONTIGUOUS,
    ROW_MAPPING_SOURCE_INDICES,
    source_indices_are_contiguous,
)




@dataclass(frozen=True)
class _FeatureShard:
    features: np.ndarray
    index_to_row: dict[int, int] | None = None
    source_start: int | None = None


@dataclass(frozen=True)
class _SegmentShard:
    tensors: np.ndarray
    metadata: list[dict[str, Any]] | None
    source_indices: np.ndarray | None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _decode_json_array(values: np.ndarray) -> list[dict[str, Any]]:
    return [json.loads(str(item)) for item in values]


def _shard_path_is_npy(path: Path, shard: dict[str, Any], manifest: dict[str, Any]) -> bool:
    storage_format = shard.get("storage_format", manifest.get("storage_format"))
    if storage_format is not None:
        return storage_format == "npy"
    return path.is_dir()


def _to_float32_sample(value: np.ndarray):
    array = np.asarray(value, dtype=np.float32)
    if not array.flags.writeable:
        array = array.copy()
    try:
        import torch

        return torch.from_numpy(array)
    except ImportError:
        return array




def _normalize_manifest_path(value: Any) -> str:
    return str(value or "").replace("\\", "/").rstrip("/")


class ClipFeatureShardStore:
    """Map source dataset indices to CLIP features written by extract_svg_clip_features.py."""

    def __init__(
        self,
        root: str | Path,
        cache_shards: bool = True,
        max_cache_shards: int | None = 4,
    ):
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.shards = self.manifest["shards"]
        self.cache_shards = cache_shards
        if max_cache_shards is not None and max_cache_shards < 1:
            raise ValueError("max_cache_shards must be positive or None")
        self.max_cache_shards = int(max_cache_shards) if max_cache_shards is not None else None
        self._cache: OrderedDict[int, _FeatureShard] = OrderedDict()
        self._ranges: list[tuple[int, int, int]] = []
        for shard_index, shard in enumerate(self.shards):
            start = shard.get("source_index_min", shard.get("source_start"))
            end = None
            if shard.get("source_index_max") is not None:
                end = int(shard["source_index_max"]) + 1
            elif shard.get("source_end") is not None:
                end = int(shard["source_end"])
            if start is None or end is None:
                continue
            self._ranges.append((int(start), int(end), shard_index))
        self._ranges.sort()
        self._range_starts = [item[0] for item in self._ranges]

    @property
    def feature_dim(self) -> int | None:
        dim = self.manifest.get("feature_dim")
        return int(dim) if dim is not None else None

    def _find_shard_index(self, source_index: int) -> int:
        pos = bisect_right(self._range_starts, source_index) - 1
        if pos < 0:
            raise KeyError(source_index)
        start, end, shard_index = self._ranges[pos]
        if source_index < start or source_index >= end:
            raise KeyError(source_index)
        return shard_index

    def _load_shard(self, shard_index: int) -> _FeatureShard:
        if self.cache_shards and shard_index in self._cache:
            loaded = self._cache.pop(shard_index)
            self._cache[shard_index] = loaded
            return loaded
        shard = self.shards[shard_index]
        shard_path = self.root / shard["file"]
        if _shard_path_is_npy(shard_path, shard, self.manifest):
            features = np.load(shard_path / "features.npy", mmap_mode="r")
            source_indices = np.load(shard_path / "source_indices.npy")
            source_start = shard.get("source_start", shard.get("source_index_min"))
            source_end = shard.get("source_end")
            if source_end is None and shard.get("source_index_max") is not None:
                source_end = int(shard["source_index_max"]) + 1
            declared_mapping = shard.get("row_mapping")
            has_contiguous_rows = len(source_indices) == int(
                features.shape[0]
            ) and source_indices_are_contiguous(
                source_indices,
                source_start=int(source_start) if source_start is not None else None,
                source_end=int(source_end) if source_end is not None else None,
            )
            if declared_mapping == ROW_MAPPING_CONTIGUOUS and not has_contiguous_rows:
                raise ValueError(
                    f"{self.root / shard['file']} declares row_mapping=contiguous, "
                    "but source_indices.npy is not exactly source_start..source_end."
                )
            if has_contiguous_rows:
                index_to_row = None
                row_source_start = (
                    int(source_start) if source_start is not None else int(source_indices[0])
                )
            else:
                if declared_mapping not in (None, ROW_MAPPING_SOURCE_INDICES):
                    raise ValueError(
                        f"Unsupported CLIP feature row_mapping={declared_mapping!r} "
                        f"for {self.root / shard['file']}"
                    )
                index_to_row = {
                    int(source_index): row for row, source_index in enumerate(source_indices)
                }
                row_source_start = None
        else:
            with np.load(shard_path, allow_pickle=True) as data:
                features = data["features"]
                metadata = _decode_json_array(data["metadata"])
            index_to_row = {int(item["source_index"]): row for row, item in enumerate(metadata)}
            row_source_start = None
        loaded = _FeatureShard(
            features=features,
            index_to_row=index_to_row,
            source_start=row_source_start,
        )
        if self.cache_shards:
            self._cache[shard_index] = loaded
            self._prune_cache()
        return loaded

    def _prune_cache(self) -> None:
        if self.max_cache_shards is None:
            return
        while len(self._cache) > self.max_cache_shards:
            _, loaded = self._cache.popitem(last=False)
            self._close_shard(loaded)

    @staticmethod
    def _close_shard(loaded: _FeatureShard) -> None:
        features = loaded.features
        if isinstance(features, np.memmap):
            mmap_obj = getattr(features, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()

    def get(self, source_index: int):
        shard_index = self._find_shard_index(source_index)
        loaded = self._load_shard(shard_index)
        if loaded.source_start is not None:
            row = source_index - loaded.source_start
            if row < 0 or row >= len(loaded.features):
                raise KeyError(f"Missing CLIP feature for source_index={source_index}")
        else:
            if loaded.index_to_row is None:
                raise KeyError(f"Missing CLIP feature for source_index={source_index}")
            try:
                row = loaded.index_to_row[source_index]
            except KeyError as exc:
                raise KeyError(f"Missing CLIP feature for source_index={source_index}") from exc
        return _to_float32_sample(loaded.features[row])


class SegmentTensorShardDataset:
    """Map-style dataset for segment tensor shards written by process.py."""

    def __init__(
        self,
        root: str | Path,
        cache_shards: bool = True,
        clip_feature_root: str | Path | None = None,
        cache_clip_shards: bool | None = None,
        max_cache_shards: int | None = 8,
        max_clip_cache_shards: int | None = 4,
    ):
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.shards = self.manifest["shards"]
        self.geometry_format = self.manifest.get("geometry_format", "segments")
        self.geometry_encoding = self.manifest.get("geometry_encoding", "control_points")
        self.structure_encoding = self.manifest.get(
            "structure_encoding",
            self.manifest.get("knot_structure_encoding", "flags"),
        )
        self.svg_fill_rule = self.manifest.get("svg_fill_rule") or None
        self.cache_shards = cache_shards
        if max_cache_shards is not None and max_cache_shards < 1:
            raise ValueError("max_cache_shards must be positive or None")
        self.max_cache_shards = int(max_cache_shards) if max_cache_shards is not None else None
        self._cache: OrderedDict[int, _SegmentShard] = OrderedDict()
        self.clip_features = (
            ClipFeatureShardStore(
                clip_feature_root,
                cache_shards=cache_shards if cache_clip_shards is None else cache_clip_shards,
                max_cache_shards=max_clip_cache_shards,
            )
            if clip_feature_root
            else None
        )
        if self.clip_features is not None:
            self._validate_clip_feature_manifest()
        self._ends = []
        total = 0
        for shard in self.shards:
            total += int(shard["num_samples"])
            self._ends.append(total)

    def __len__(self) -> int:
        return int(self.manifest["num_samples"])


    def _load_shard(self, shard_index: int) -> _SegmentShard:
        if self.cache_shards and shard_index in self._cache:
            loaded = self._cache.pop(shard_index)
            self._cache[shard_index] = loaded
            return loaded
        shard = self.shards[shard_index]
        shard_path = self.root / shard["file"]
        source_indices = None
        if _shard_path_is_npy(shard_path, shard, self.manifest):
            tensors = np.load(shard_path / "tensors.npy", mmap_mode="r")
            source_indices_path = shard_path / "source_indices.npy"
            if source_indices_path.exists():
                source_indices = np.load(source_indices_path, mmap_mode="r")
            metadata = _read_jsonl(shard_path / "metadata.jsonl")
            if not metadata:
                metadata = None
        else:
            with np.load(shard_path, allow_pickle=True) as data:
                tensors = data["tensors"]
                metadata = _decode_json_array(data["metadata"])
        loaded = _SegmentShard(tensors=tensors, metadata=metadata, source_indices=source_indices)
        if self.cache_shards:
            self._cache[shard_index] = loaded
            self._prune_cache()
        return loaded

    def _prune_cache(self) -> None:
        if self.max_cache_shards is None:
            return
        while len(self._cache) > self.max_cache_shards:
            _, loaded = self._cache.popitem(last=False)
            self._close_shard(loaded)

    @staticmethod
    def _close_shard(loaded: _SegmentShard) -> None:
        for array in (loaded.tensors, loaded.source_indices):
            if isinstance(array, np.memmap):
                mmap_obj = getattr(array, "_mmap", None)
                if mmap_obj is not None:
                    mmap_obj.close()

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = bisect_right(self._ends, index)
        shard_start = 0 if shard_index == 0 else self._ends[shard_index - 1]
        local_index = index - shard_start
        loaded = self._load_shard(shard_index)
        tensor = _to_float32_sample(loaded.tensors[local_index])
        if loaded.metadata is not None:
            item_metadata = loaded.metadata[local_index]
        else:
            source_index = (
                int(loaded.source_indices[local_index])
                if loaded.source_indices is not None
                else index
            )
            item_metadata = {"index": source_index}
        if loaded.source_indices is not None:
            source_index = int(loaded.source_indices[local_index])
        else:
            source_index = int(item_metadata.get("source_index", item_metadata.get("index", index)))
        text = item_metadata.get("text") or item_metadata.get("title") or item_metadata.get("caption") or ""
        item = {
            "x": tensor,
            "segments": tensor,
            "svg": tensor,
            "text": text,
            "metadata": item_metadata,
            "source_index": source_index,
        }
        if self.clip_features is not None:
            feature = self.clip_features.get(source_index)
            item["clip_feature"] = feature
        return item

    def _validate_clip_feature_manifest(self) -> None:
        assert self.clip_features is not None
        segment_source = _normalize_manifest_path(self.manifest.get("source_path"))
        clip_source = _normalize_manifest_path(self.clip_features.manifest.get("source_path"))
        if segment_source and clip_source and segment_source != clip_source:
            raise ValueError(
                "CLIP feature source_path does not match segment tensor source_path: "
                f"{self.clip_features.manifest_path} has {clip_source!r}, "
                f"but {self.manifest_path} has {segment_source!r}."
            )
