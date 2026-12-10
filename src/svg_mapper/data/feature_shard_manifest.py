from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

ROW_MAPPING_CONTIGUOUS = "contiguous"
ROW_MAPPING_SOURCE_INDICES = "source_indices"


def source_indices_are_contiguous(
    source_indices: Sequence[int] | np.ndarray,
    *,
    source_start: int | None = None,
    source_end: int | None = None,
) -> bool:
    indices = np.asarray(source_indices, dtype=np.int64)
    if indices.size == 0:
        return False
    start = int(indices[0]) if source_start is None else int(source_start)
    end = start + int(indices.size) if source_end is None else int(source_end)
    if end - start != int(indices.size):
        return False
    return bool(np.array_equal(indices, np.arange(start, end, dtype=np.int64)))


def feature_source_index_metadata(source_indices: Sequence[int] | np.ndarray) -> dict[str, Any]:
    indices = np.asarray(source_indices, dtype=np.int64)
    metadata: dict[str, Any] = {
        "num_samples": int(indices.size),
        "source_index_min": int(indices.min()) if indices.size else None,
        "source_index_max": int(indices.max()) if indices.size else None,
    }
    if source_indices_are_contiguous(indices):
        start = int(indices[0])
        metadata.update(
            {
                "row_mapping": ROW_MAPPING_CONTIGUOUS,
                "source_index_order": ROW_MAPPING_CONTIGUOUS,
                "source_start": start,
                "source_end": start + int(indices.size),
            }
        )
    else:
        metadata.update(
            {
                "row_mapping": ROW_MAPPING_SOURCE_INDICES,
                "source_index_order": ROW_MAPPING_SOURCE_INDICES,
            }
        )
    return metadata
