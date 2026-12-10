from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from svg_mapper.data.feature_shard_manifest import (  # noqa: E402
    ROW_MAPPING_CONTIGUOUS,
    feature_source_index_metadata,
)


@dataclass(frozen=True)
class ValidationReport:
    root: Path
    shards: int
    errors: list[str]
    warnings: list[str]
    manifest_changed: bool

    @property
    def ok(self) -> bool:
        return not self.errors and not self.warnings


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_source_indices(shard_path: Path, shard: dict[str, Any]) -> np.ndarray:
    if shard_path.is_dir():
        return np.load(shard_path / "source_indices.npy")
    with np.load(shard_path, allow_pickle=True) as data:
        if "metadata" not in data:
            raise ValueError(f"{shard_path} has no metadata/source_indices")
        metadata = [json.loads(str(item)) for item in data["metadata"]]
    return np.asarray([int(item["source_index"]) for item in metadata], dtype=np.int64)


def _read_feature_count(shard_path: Path) -> int:
    if shard_path.is_dir():
        return int(np.load(shard_path / "features.npy", mmap_mode="r").shape[0])
    with np.load(shard_path, allow_pickle=True) as data:
        return int(data["features"].shape[0])


def _normalized_shard_entry(
    root: Path,
    shard: dict[str, Any],
    *,
    default_storage_format: str | None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    warnings: list[str] = []
    errors: list[str] = []
    shard_path = root / shard["file"]
    if not shard_path.exists():
        return dict(shard), [], [f"missing shard path: {shard_path}"]

    source_range_start = shard.get("source_range_start", shard.get("source_start"))
    source_range_end = shard.get("source_range_end", shard.get("source_end"))
    try:
        source_indices = _read_source_indices(shard_path, shard)
        feature_count = _read_feature_count(shard_path)
    except Exception as exc:  # noqa: BLE001 - report all shard problems.
        return dict(shard), [], [f"{shard['file']}: failed to read shard arrays: {exc!r}"]

    if feature_count != int(source_indices.size):
        errors.append(
            f"{shard['file']}: features rows={feature_count} but source_indices={source_indices.size}"
        )
    if len(np.unique(source_indices)) != int(source_indices.size):
        errors.append(f"{shard['file']}: duplicate source indices inside shard")

    actual = feature_source_index_metadata(source_indices)
    normalized = {
        "file": shard["file"],
        "storage_format": shard.get("storage_format", default_storage_format),
        **actual,
    }
    if source_range_start is not None and source_range_end is not None:
        normalized["source_range_start"] = int(source_range_start)
        normalized["source_range_end"] = int(source_range_end)

    for key in (
        "num_samples",
        "source_index_min",
        "source_index_max",
        "row_mapping",
        "source_index_order",
        "source_start",
        "source_end",
    ):
        if shard.get(key) != normalized.get(key):
            warnings.append(
                f"{shard['file']}: manifest {key}={shard.get(key)!r} "
                f"but actual is {normalized.get(key)!r}"
            )

    if (
        actual["row_mapping"] != ROW_MAPPING_CONTIGUOUS
        and "source_start" in shard
        and "source_end" in shard
    ):
        warnings.append(
            f"{shard['file']}: source_start/source_end describe a range, not row order; "
            "use source_range_start/source_range_end for provenance."
        )

    return normalized, warnings, errors


def validate_root(root: str | Path, *, fix_manifest: bool = False, backup: bool = True) -> ValidationReport:
    root_path = Path(root)
    manifest_path = root_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    warnings: list[str] = []
    errors: list[str] = []
    normalized_shards: list[dict[str, Any]] = []

    seen_sources: set[int] = set()
    duplicate_sources: set[int] = set()
    for shard in manifest.get("shards", []):
        normalized, shard_warnings, shard_errors = _normalized_shard_entry(
            root_path,
            shard,
            default_storage_format=manifest.get("storage_format"),
        )
        normalized_shards.append(normalized)
        warnings.extend(shard_warnings)
        errors.extend(shard_errors)
        if not shard_errors:
            source_indices = _read_source_indices(root_path / shard["file"], shard)
            for source_index in source_indices:
                source_int = int(source_index)
                if source_int in seen_sources:
                    duplicate_sources.add(source_int)
                seen_sources.add(source_int)

    if duplicate_sources:
        first = sorted(duplicate_sources)[:10]
        errors.append(f"duplicate source indices across shards, first={first}")

    manifest_changed = normalized_shards != manifest.get("shards", [])
    if fix_manifest and manifest_changed:
        fixed = dict(manifest)
        fixed["shards"] = normalized_shards
        fixed["num_samples"] = int(sum(int(item["num_samples"]) for item in normalized_shards))
        fixed["feature_shard_manifest_version"] = 2
        if backup:
            backup_path = manifest_path.with_suffix(".json.bak")
            shutil.copy2(manifest_path, backup_path)
        manifest_path.write_text(json.dumps(fixed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return ValidationReport(
        root=root_path,
        shards=len(normalized_shards),
        errors=errors,
        warnings=warnings,
        manifest_changed=manifest_changed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CLIP feature shard source-index mapping.")
    parser.add_argument("roots", nargs="+", help="Feature split roots containing manifest.json.")
    parser.add_argument("--fix-manifest", action="store_true", help="Rewrite manifest row mapping fields.")
    parser.add_argument("--no-backup", action="store_true", help="Do not create manifest.json.bak.")
    args = parser.parse_args()

    failed = False
    for root in args.roots:
        report = validate_root(root, fix_manifest=args.fix_manifest, backup=not args.no_backup)
        print(
            json.dumps(
                {
                    "root": str(report.root),
                    "shards": report.shards,
                    "errors": report.errors,
                    "warnings": report.warnings,
                    "manifest_changed": report.manifest_changed,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        failed = failed or bool(report.errors) or (bool(report.warnings) and not args.fix_manifest)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
