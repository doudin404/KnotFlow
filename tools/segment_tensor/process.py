from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIS_TOOLS = ROOT / "tools" / "visualization"
if str(VIS_TOOLS) not in sys.path:
    sys.path.insert(0, str(VIS_TOOLS))

from adapters import parse_colorsvg, parse_iconshop_svg  # noqa: E402

try:
    from tools.segment_tensor import normalize_paint
except ImportError:
    import normalize_paint


DATA_ROOT = Path(os.environ.get("SVG_MAPPER_DATA_ROOT", "data")).expanduser()
COLOR_ROOT = DATA_ROOT / "ColorSVG" / "ColorSVG-100K"
ICONSHOP_ROOT = DATA_ROOT / "iconshop"

DATASETS = {
    f"colorsvg_{split}": {"path": str(COLOR_ROOT / f"{split}.json"), "parser": parse_colorsvg}
    for split in ("train", "val")
}
DATASETS.update({
    f"iconshop_{split}": {
        "path": str(ICONSHOP_ROOT), "parser": parse_iconshop_svg, "format": "iconshop", "split": split,
    }
    for split in ("train", "val")
})
PAD_CYCLE = 7
KNOT_PAD_GEOMETRY_SCALE = 0.02
DEFAULT_MAX_VISIBLE_BBOX_EXTENT = 1.25

COMMAND_RE = re.compile(
    r"[MmZzLlHhVvCcSsQqTtAa]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
)
FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
COLOR_NAMES = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
    "none": None,
    "transparent": (0, 0, 0, 0),
}
INHERITED_ATTRS = (
    "fill",
    "fill-opacity",
    "opacity",
    "fill-rule",
    "stroke",
    "stroke-opacity",
    "stroke-width",
    "style",
)




@dataclass
class Knot:
    position: tuple[float, float]
    h_out: tuple[float, float]
    h_in: tuple[float, float]
    contour_end: float
    element_end: float
    contour_id_scaled: float
    element_id_scaled: float
    fill: tuple[float, float, float, float]




@dataclass
class ElementRecord:
    contours: list[list[tuple]]
    fill: tuple[float, float, float, float]
    max_abs_coord: float
    bbox: tuple[float, float, float, float] | None
    segment_count: int
    order: int
    dropped_background: bool = False
    repaired_coord_outlier: bool = False






def rainbow_vec(k: int, cycle: int = PAD_CYCLE) -> list[float]:
    k = k % cycle
    t = 2 * (k + 0.5) / cycle - 1
    return [
        math.sin(2 * math.pi * k / cycle),
        math.cos(2 * math.pi * k / cycle),
        math.sin(4 * math.pi * k / cycle),
        math.cos(4 * math.pi * k / cycle),
        math.sin(6 * math.pi * k / cycle),
        math.cos(6 * math.pi * k / cycle),
        t,
        -t,
        float(k % 2),
        float((k // 2) % 2),
        (k + 1) / (cycle + 1),
        (((2 * k + 1) % cycle) + 1) / (cycle + 1),
        (((3 * k + 1) % cycle) + 1) / (cycle + 1),
        0.0,
    ]




def knot_pad_row(k: int) -> list[float]:
    v = rainbow_vec(k)
    geometry = [KNOT_PAD_GEOMETRY_SCALE * value for value in v[:6]]
    return [
        geometry[0],
        geometry[1],
        geometry[2],
        geometry[3],
        geometry[4],
        geometry[5],
        0.0,
        v[8],
        v[9],
        v[10],
        v[11],
        v[12],
        v[13],
    ]




def presence_index_for_format(geometry_format: str) -> int:
    if geometry_format != "knots":
        raise ValueError("KnotFlow only uses knots.")
    return 6




def metadata_text(parsed: dict) -> str:
    for key in (
        "text",
        "caption",
        "description",
        "prompt",
        "input",
        "category",
        "qwen_caption",
        "blip_caption",
        "name",
        "title",
    ):
        text = parsed.get(key)
        if text:
            return str(text)
    return ""


def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return str(value)


def dataset_sample_metadata(sample: dict, parsed: dict | None = None) -> dict:
    metadata: dict[str, object] = {}
    parsed = parsed or {}
    for key in (
        "uuid",
        "source",
        "svg_path",
        "category",
        "category_name",
        "artist",
        "license",
        "heisenvec_id",
        "svg_len",
    ):
        value = sample.get(key, parsed.get(key))
        if value not in (None, ""):
            metadata[key] = _json_safe(value)
    for key in ("source_dataset", "original_source_index"):
        value = sample.get(key)
        if value not in (None, ""):
            metadata[key] = _json_safe(value)
    augmentation = sample.get("augmentation")
    if isinstance(augmentation, dict):
        metadata["augmentation"] = _json_safe(augmentation)
        for source_key, target_key in (
            ("type", "augmentation_type"),
            ("drop_count", "augmentation_drop_count"),
            ("paint_elements", "augmentation_paint_elements"),
            ("drop_orders", "augmentation_drop_orders"),
            ("token_ratio", "augmentation_token_ratio"),
            ("bbox_area_ratio", "augmentation_bbox_area_ratio"),
            ("raster_cosine", "augmentation_raster_cosine"),
            ("raster_changed_pixel_ratio", "augmentation_raster_changed_pixel_ratio"),
        ):
            value = augmentation.get(source_key)
            if value not in (None, ""):
                metadata[target_key] = _json_safe(value)
    return metadata




def tensor_max_abs_coord(tensor: np.ndarray, geometry_format: str = "knots") -> float:
    real = tensor[:, presence_index_for_format(geometry_format)] >= 0.5
    return float(np.max(np.abs(tensor[real, :6]))) if np.any(real) else 0.0


def info_result(**kwargs):
    info = {
        "dropped_background_elements": 0,
        "dropped_background_segments": 0,
        "dropped_unsupported_paint_elements": 0,
        "dropped_image_elements": 0,
        "capacity_pruned_elements": 0,
        "capacity_pruned_contours": 0,
        "capacity_pruned_segments": 0,
        "capacity_pruned_area": 0.0,
        "capacity_refit_contours": 0,
        "capacity_refit_segments_removed": 0,
        "capacity_refit_max_error": 0.0,
        "repaired_coord_outlier": False,
        "repaired_outside_canvas": False,
        "outside_canvas_detected": False,
        "visible_bbox_outlier": False,
        "visible_bbox": None,
        "skip_reason": None,
        "max_abs_coord": 0.0,
        "num_segments": 0,
        "long_segment_split_segments": 0,
        "knot_split_segments": 0,
        "knot_single_segment_contours_split": 0,
        "knot_effective_spacing": 0.0,
        "knot_id_overlimit": False,
        "knot_id_contour_denominator": 0,
        "knot_id_element_denominator": 0,
        "active_stroke_elements": 0,
        "multi_contour_policy": "preserve",
        "multi_contour_split_elements": 0,
        "multi_contour_white_holes": 0,
        "multi_contour_rewound_holes": 0,
        "multi_contour_nonzero_elements": 0,
        "multi_contour_evenodd_uniform_elements": 0,
        "multi_contour_direction_rewound": 0,
        "primitive_start_normalization": "top_left",
        "primitive_start_normalized_contours": 0,
    }
    info.update(kwargs)
    return info












PRE_NORMALIZE_RE = re.compile(
    r"<\s*(clipPath|mask|filter|use|switch)\b|\b(clip-path|mask|filter)\s*=",
    re.IGNORECASE,
)
UNSUPPORTED_EVENODD_FILL_RULE_RE = re.compile(
    r"\bfill-rule\s*=\s*[\"']evenodd[\"']",
    re.IGNORECASE,
)
UNSUPPORTED_EVENODD_CLIP_RULE_RE = re.compile(
    r"\bclip-rule\s*=\s*[\"']evenodd[\"']",
    re.IGNORECASE,
)

MULTI_CONTOUR_POLICIES = {
    "preserve",
    "nonzero",
    "evenodd_uniform",
    "split_white_holes",
    "split_white_holes_cw",
}




def needs_svg_pre_normalization(svg: str) -> bool:
    return bool(PRE_NORMALIZE_RE.search(svg))


def has_non_square_viewbox(svg: str, tolerance: float = 0.05) -> bool:
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return False
    preserve = (root.get("preserveAspectRatio") or "").strip().lower()
    if preserve.startswith("none"):
        return False
    _x0, _y0, width, height = parse_viewbox(root)
    if width <= 0 or height <= 0:
        return False
    return abs(width / height - 1.0) > tolerance


def unsupported_svg_feature_reason(svg: str, *, allow_evenodd_fill: bool = False) -> str | None:
    if needs_svg_pre_normalization(svg):
        return "unsupported_svg_feature"
    if UNSUPPORTED_EVENODD_CLIP_RULE_RE.search(svg):
        return "unsupported_evenodd"
    if UNSUPPORTED_EVENODD_FILL_RULE_RE.search(svg) and not allow_evenodd_fill:
        return "unsupported_evenodd"
    if has_non_square_viewbox(svg):
        return "non_square_viewbox"
    return None






def process_sample_job(job):
    name, source_index, sample, capacity = job
    parsed = DATASETS[name]["parser"](sample)
    svg = parsed.get("svg", "")
    if not svg:
        return None, {"source_index": source_index, "reason": "missing_svg"}

    def normalize(svg):
        return normalize_paint.normalize_svg(svg, backend="picosvg", clip_to_viewbox=False).svg

    def convert(svg):
        return svg_to_segments(
            svg, capacity, simplify_tolerance=0.008, drop_overlength=True,
            max_abs_coord=5.0, geometry_format="knots", multi_contour_policy="nonzero",
            return_info=True,
        )

    try:
        if needs_svg_pre_normalization(svg):
            svg = normalize(svg)
        unsupported = unsupported_svg_feature_reason(svg, allow_evenodd_fill=True)
        if unsupported is not None:
            return None, {"source_index": source_index, "reason": unsupported}
        rows, info = convert(svg)
        if rows is None and info.get("skip_reason") == "unsupported_stroke":
            rows, info = convert(normalize(svg))
    except (ET.ParseError, ValueError, normalize_paint.ConversionError) as exc:
        return None, {"source_index": source_index, "reason": type(exc).__name__, "detail": str(exc)}
    if rows is None or info["num_segments"] < 3:
        return None, {"source_index": source_index, "reason": info.get("skip_reason") or "too_few_knots"}
    return rows, {
        "index": source_index, "source_index": source_index,
        "text": metadata_text(parsed), "num_segments": info["num_segments"],
        **dataset_sample_metadata(sample, parsed),
    }


def resolve_dataset_path(path: str) -> Path:
    return Path(path).expanduser()


def stream_json_array(path: str) -> Iterable[dict]:
    source = resolve_dataset_path(path)
    if source.is_dir() or source.suffix == ".arrow":
        yield from stream_arrow_dataset(source)
        return

    try:
        import ijson
    except ImportError:
        with source.open("r", encoding="utf-8") as f:
            yield from json.load(f)
        return

    with source.open("r", encoding="utf-8") as f:
        yield from ijson.items(f, "item")




def _iconshop_csv_and_data_root(path: str, split: str | None) -> tuple[Path, Path]:
    source = resolve_dataset_path(path)
    if source.is_file():
        csv_path = source
        root = source.parent
    else:
        root = source
        split_name = "valid" if split == "val" else (split or "train")
        csv_path = root / f"FIGR-SVG-{split_name}.csv"
    data_root = root / "FIGR-SVG-svgo"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing IconShop CSV file: {csv_path}")
    if not data_root.exists():
        raise FileNotFoundError(f"Missing IconShop SVG directory: {data_root}")
    return csv_path, data_root


def stream_iconshop_dataset(path: str, split: str | None) -> Iterable[dict]:
    csv_path, data_root = _iconshop_csv_and_data_root(path, split)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            icon_id = str(row.get("id") or "").strip()
            if not icon_id:
                continue
            svg_rel_path = f"{icon_id}.svg"
            svg_path = data_root / svg_rel_path
            if not svg_path.exists():
                continue
            svg = svg_path.read_text(encoding="utf-8", errors="replace")
            label = str(row.get("label") or "").strip()
            desc = str(row.get("desc") or "").strip()
            yield {
                "svg": svg,
                "label": label,
                "category": label,
                "caption": desc or label,
                "desc": desc,
                "len_pix": row.get("len_pix", ""),
                "svg_path": svg_rel_path,
                "icon_id": icon_id,
                "uuid": f"iconshop:{icon_id}",
            }




def iter_dataset_samples(dataset_name: str, path: str | None = None) -> Iterable[tuple[int, dict]]:
    spec = DATASETS[dataset_name]
    source_path = path or spec["path"]
    if spec.get("format") == "iconshop":
        yield from enumerate(stream_iconshop_dataset(source_path, spec["split"]))
    else:
        yield from enumerate(stream_json_array(source_path))




def stream_arrow_dataset(path: Path) -> Iterable[dict]:
    try:
        import pyarrow.ipc as pa_ipc
    except ImportError as exc:
        raise RuntimeError(
            "Reading SVGX-Core-250k requires pyarrow. Install it with "
            "`python -m pip install pyarrow` or `conda install -c conda-forge pyarrow`."
        ) from exc

    arrow_files = [path] if path.is_file() else sorted(path.glob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No Arrow files found under {path}")

    wanted_columns = (
        "svg_code",
        "svg",
        "qwen_caption",
        "blip_caption",
        "name",
        "source",
        "svg_path",
        "img_analysis",
        "uuid",
    )
    for arrow_file in arrow_files:
        with arrow_file.open("rb") as file:
            reader = pa_ipc.open_stream(file)
            for batch in reader:
                name_to_index = {
                    name: batch.schema.get_field_index(name)
                    for name in wanted_columns
                }
                columns = {
                    name: batch.column(index)
                    for name in wanted_columns
                    if (index := name_to_index[name]) >= 0
                }
                for row in range(batch.num_rows):
                    yield {name: column[row].as_py() for name, column in columns.items()}


def strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def parse_style(style: str | None) -> dict[str, str]:
    result = {}
    if not style:
        return result
    for item in style.split(";"):
        if ":" in item:
            key, value = item.split(":", 1)
            result[key.strip()] = value.strip()
    return result


def parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    match = FLOAT_RE.search(str(value))
    return float(match.group(0)) if match else default


def parse_points(value: str | None) -> list[tuple[float, float]]:
    if not value:
        return []
    nums = [float(x) for x in FLOAT_RE.findall(value)]
    return list(zip(nums[::2], nums[1::2]))


def mat_mul(a, b):
    return (
        a[0] * b[0] + a[2] * b[1],
        a[1] * b[0] + a[3] * b[1],
        a[0] * b[2] + a[2] * b[3],
        a[1] * b[2] + a[3] * b[3],
        a[0] * b[4] + a[2] * b[5] + a[4],
        a[1] * b[4] + a[3] * b[5] + a[5],
    )


def apply_mat(m, p):
    x, y = p
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def parse_transform(value: str | None):
    matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not value:
        return matrix
    for name, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", value):
        nums = [float(x) for x in FLOAT_RE.findall(args)]
        local = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        if name == "matrix" and len(nums) >= 6:
            local = tuple(nums[:6])
        elif name == "translate":
            tx = nums[0] if nums else 0.0
            ty = nums[1] if len(nums) > 1 else 0.0
            local = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif name == "scale":
            sx = nums[0] if nums else 1.0
            sy = nums[1] if len(nums) > 1 else sx
            local = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif name == "rotate" and nums:
            angle = math.radians(nums[0])
            c, s = math.cos(angle), math.sin(angle)
            rot = (c, s, -s, c, 0.0, 0.0)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                local = mat_mul(mat_mul((1, 0, 0, 1, cx, cy), rot), (1, 0, 0, 1, -cx, -cy))
            else:
                local = rot
        matrix = mat_mul(matrix, local)
    return matrix


def parse_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    view_box = root.get("viewBox") or root.get("viewbox")
    if view_box:
        nums = [float(x) for x in FLOAT_RE.findall(view_box)]
        if len(nums) >= 4:
            return (nums[0], nums[1], nums[2], nums[3])
    width = parse_float(root.get("width"), 1.0)
    height = parse_float(root.get("height"), 1.0)
    return (0.0, 0.0, width or 1.0, height or 1.0)


def color_to_rgba(value: str | None, opacity: float = 1.0):
    def clamp01(component: float) -> float:
        return max(0.0, min(1.0, float(component)))

    if value is None or value == "":
        return (0.0, 0.0, 0.0, clamp01(opacity))
    value = value.strip().lower()
    named = COLOR_NAMES.get(value)
    if named is None and value in COLOR_NAMES:
        return None
    if named:
        if len(named) == 4:
            r, g, b, a = named
            return (r / 255, g / 255, b / 255, a / 255 * opacity)
        r, g, b = named
        return (r / 255, g / 255, b / 255, opacity)
    if value.startswith("#"):
        hex_value = value[1:]
        if len(hex_value) == 3:
            r, g, b = [int(ch * 2, 16) for ch in hex_value]
        elif len(hex_value) >= 6:
            r, g, b = [int(hex_value[i : i + 2], 16) for i in (0, 2, 4)]
        else:
            return (0.0, 0.0, 0.0, opacity)
        return (r / 255, g / 255, b / 255, opacity)
    if value.startswith("rgb"):
        # Parse only the CSS function body. Some source SVGs contain garbage
        # after the closing parenthesis; treating it as alpha creates extreme
        # out-of-range tensor values.
        match = re.match(r"rgba?\(([^)]*)\)", value)
        body = match.group(1) if match else ""
        nums = [float(x) for x in FLOAT_RE.findall(body)]
        if len(nums) >= 3:
            scale = 100.0 if "%" in body else 255.0
            alpha = nums[3] if len(nums) >= 4 else 1.0
            return (
                clamp01(nums[0] / scale),
                clamp01(nums[1] / scale),
                clamp01(nums[2] / scale),
                clamp01(alpha * opacity),
            )
    return (0.0, 0.0, 0.0, clamp01(opacity))


def collect_gradients(root: ET.Element) -> dict[str, tuple[float, float, float, float]]:
    gradients = {}
    for elem in root.iter():
        tag = strip_ns(elem.tag)
        if tag not in {"linearGradient", "radialGradient"}:
            continue
        gid = elem.get("id")
        if not gid:
            continue
        stops = []
        for stop in elem:
            if strip_ns(stop.tag) != "stop":
                continue
            style = parse_style(stop.get("style"))
            color = stop.get("stop-color") or style.get("stop-color")
            opacity = parse_float(stop.get("stop-opacity") or style.get("stop-opacity"), 1.0)
            rgba = color_to_rgba(color or "#000", opacity)
            if rgba is not None:
                stops.append(rgba)
        if stops:
            gradients[gid] = tuple(sum(stop[i] for stop in stops) / len(stops) for i in range(4))
    return gradients


def resolve_fill(attrs: dict[str, str], gradients: dict[str, tuple[float, float, float, float]]):
    style = parse_style(attrs.get("style"))
    fill = style.get("fill", attrs.get("fill", "#000"))
    opacity = parse_float(style.get("opacity", attrs.get("opacity")), 1.0)
    fill_opacity = parse_float(style.get("fill-opacity", attrs.get("fill-opacity")), 1.0)
    match = re.match(r"url\(#([^)]+)\)", fill.strip()) if fill else None
    if match:
        return gradients.get(match.group(1))
    rgba = color_to_rgba(fill, opacity * fill_opacity)
    return rgba


def fill_uses_paint_server(attrs: dict[str, str]) -> bool:
    style = parse_style(attrs.get("style"))
    fill = style.get("fill", attrs.get("fill", "#000"))
    return bool(fill and re.match(r"url\(#([^)]+)\)", fill.strip()))


def paint_is_active(value: str | None, default: str) -> bool:
    if value is None or value == "":
        value = default
    value = value.strip().lower()
    return value not in {"none", "transparent"}


def has_active_stroke(attrs: dict[str, str]) -> bool:
    style = parse_style(attrs.get("style"))
    stroke = style.get("stroke", attrs.get("stroke"))
    if not paint_is_active(stroke, "none"):
        return False
    opacity = parse_float(style.get("opacity", attrs.get("opacity")), 1.0)
    stroke_opacity = parse_float(style.get("stroke-opacity", attrs.get("stroke-opacity")), 1.0)
    stroke_width = parse_float(style.get("stroke-width", attrs.get("stroke-width")), 1.0)
    return opacity > 0.0 and stroke_opacity > 0.0 and stroke_width > 0.0


def line_to_cubic(p0, p3):
    return (p0, lerp(p0, p3, 1 / 3), lerp(p0, p3, 2 / 3), p3)


def quad_to_cubic(p0, q, p3):
    return (p0, lerp(p0, q, 2 / 3), lerp(p3, q, 2 / 3), p3)


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def vector_angle(u, v):
    sign = 1.0 if u[0] * v[1] - u[1] * v[0] >= 0 else -1.0
    dot = u[0] * v[0] + u[1] * v[1]
    nu = math.hypot(*u)
    nv = math.hypot(*v)
    if nu == 0 or nv == 0:
        return 0.0
    return sign * math.acos(max(-1.0, min(1.0, dot / (nu * nv))))


def arc_to_cubics(p0, rx, ry, x_axis_rotation, large_arc, sweep, p3):
    if rx == 0 or ry == 0 or p0 == p3:
        return [line_to_cubic(p0, p3)]
    phi = math.radians(x_axis_rotation % 360)
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    dx = (p0[0] - p3[0]) / 2
    dy = (p0[1] - p3[1]) / 2
    x1p = cos_phi * dx + sin_phi * dy
    y1p = -sin_phi * dx + cos_phi * dy
    rx, ry = abs(rx), abs(ry)
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale
    sign = -1 if large_arc == sweep else 1
    denom = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = 0.0 if denom == 0 else sign * math.sqrt(max(0.0, (
        rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    ) / denom))
    cxp = coef * rx * y1p / ry
    cyp = -coef * ry * x1p / rx
    cx = cos_phi * cxp - sin_phi * cyp + (p0[0] + p3[0]) / 2
    cy = sin_phi * cxp + cos_phi * cyp + (p0[1] + p3[1]) / 2
    theta1 = vector_angle((1, 0), ((x1p - cxp) / rx, (y1p - cyp) / ry))
    delta = vector_angle(
        ((x1p - cxp) / rx, (y1p - cyp) / ry),
        ((-x1p - cxp) / rx, (-y1p - cyp) / ry),
    )
    if not sweep and delta > 0:
        delta -= 2 * math.pi
    elif sweep and delta < 0:
        delta += 2 * math.pi
    segments = max(1, int(math.ceil(abs(delta) / (math.pi / 2))))
    step = delta / segments
    cubics = []
    for i in range(segments):
        t1 = theta1 + i * step
        t2 = t1 + step
        cubics.append(arc_unit_to_cubic(cx, cy, rx, ry, phi, t1, t2))
    return cubics


def arc_unit_to_cubic(cx, cy, rx, ry, phi, t1, t2):
    alpha = 4 / 3 * math.tan((t2 - t1) / 4)

    def point(t):
        x = rx * math.cos(t)
        y = ry * math.sin(t)
        return (
            math.cos(phi) * x - math.sin(phi) * y + cx,
            math.sin(phi) * x + math.cos(phi) * y + cy,
        )

    def deriv(t):
        x = -rx * math.sin(t)
        y = ry * math.cos(t)
        return (math.cos(phi) * x - math.sin(phi) * y, math.sin(phi) * x + math.cos(phi) * y)

    p0 = point(t1)
    p3 = point(t2)
    d1 = deriv(t1)
    d2 = deriv(t2)
    p1 = (p0[0] + alpha * d1[0], p0[1] + alpha * d1[1])
    p2 = (p3[0] - alpha * d2[0], p3[1] - alpha * d2[1])
    return (p0, p1, p2, p3)


def tokenize_path(d: str) -> list[str]:
    return COMMAND_RE.findall(d or "")


def is_command(token: str) -> bool:
    return len(token) == 1 and token.isalpha()


def parse_path_cubics(d: str) -> list[list[tuple]]:
    tokens = tokenize_path(d)
    contours = []
    contour = []
    i = 0
    cmd = None
    current = (0.0, 0.0)
    start = (0.0, 0.0)
    last_cubic_ctrl = None
    last_quad_ctrl = None

    def read_float():
        nonlocal i
        value = float(tokens[i])
        i += 1
        return value

    def has_number():
        return i < len(tokens) and not is_command(tokens[i])

    while i < len(tokens):
        if is_command(tokens[i]):
            cmd = tokens[i]
            i += 1
        if cmd is None:
            break
        absolute = cmd.isupper()
        op = cmd.upper()
        if op == "M":
            first = True
            while has_number():
                x, y = read_float(), read_float()
                pt = (x, y) if absolute else (current[0] + x, current[1] + y)
                if first:
                    if contour:
                        contours.append(contour)
                    contour = []
                    current = start = pt
                    first = False
                else:
                    cubic = line_to_cubic(current, pt)
                    contour.append(cubic)
                    current = pt
                last_cubic_ctrl = last_quad_ctrl = None
            cmd = "L" if absolute else "l"
        elif op == "Z":
            if current != start:
                contour.append(line_to_cubic(current, start))
            if contour:
                contours.append(contour)
            contour = []
            current = start
            last_cubic_ctrl = last_quad_ctrl = None
        elif op in {"L", "H", "V"}:
            while has_number():
                if op == "L":
                    x, y = read_float(), read_float()
                    pt = (x, y) if absolute else (current[0] + x, current[1] + y)
                elif op == "H":
                    x = read_float()
                    pt = (x, current[1]) if absolute else (current[0] + x, current[1])
                else:
                    y = read_float()
                    pt = (current[0], y) if absolute else (current[0], current[1] + y)
                contour.append(line_to_cubic(current, pt))
                current = pt
                last_cubic_ctrl = last_quad_ctrl = None
        elif op == "C":
            while has_number():
                p1 = (read_float(), read_float())
                p2 = (read_float(), read_float())
                p3 = (read_float(), read_float())
                if not absolute:
                    p1 = (current[0] + p1[0], current[1] + p1[1])
                    p2 = (current[0] + p2[0], current[1] + p2[1])
                    p3 = (current[0] + p3[0], current[1] + p3[1])
                contour.append((current, p1, p2, p3))
                current = p3
                last_cubic_ctrl = p2
                last_quad_ctrl = None
        elif op == "S":
            while has_number():
                p1 = current if last_cubic_ctrl is None else (
                    2 * current[0] - last_cubic_ctrl[0],
                    2 * current[1] - last_cubic_ctrl[1],
                )
                p2 = (read_float(), read_float())
                p3 = (read_float(), read_float())
                if not absolute:
                    p2 = (current[0] + p2[0], current[1] + p2[1])
                    p3 = (current[0] + p3[0], current[1] + p3[1])
                contour.append((current, p1, p2, p3))
                current = p3
                last_cubic_ctrl = p2
                last_quad_ctrl = None
        elif op == "Q":
            while has_number():
                q = (read_float(), read_float())
                p3 = (read_float(), read_float())
                if not absolute:
                    q = (current[0] + q[0], current[1] + q[1])
                    p3 = (current[0] + p3[0], current[1] + p3[1])
                contour.append(quad_to_cubic(current, q, p3))
                current = p3
                last_quad_ctrl = q
                last_cubic_ctrl = None
        elif op == "T":
            while has_number():
                q = current if last_quad_ctrl is None else (
                    2 * current[0] - last_quad_ctrl[0],
                    2 * current[1] - last_quad_ctrl[1],
                )
                p3 = (read_float(), read_float())
                if not absolute:
                    p3 = (current[0] + p3[0], current[1] + p3[1])
                contour.append(quad_to_cubic(current, q, p3))
                current = p3
                last_quad_ctrl = q
                last_cubic_ctrl = None
        elif op == "A":
            while has_number():
                rx, ry = read_float(), read_float()
                angle = read_float()
                large_arc = bool(read_float())
                sweep = bool(read_float())
                p3 = (read_float(), read_float())
                if not absolute:
                    p3 = (current[0] + p3[0], current[1] + p3[1])
                cubics = arc_to_cubics(current, rx, ry, angle, large_arc, sweep, p3)
                contour.extend(cubics)
                current = p3
                last_cubic_ctrl = last_quad_ctrl = None
        else:
            break
    if contour:
        contours.append(contour)
    return contours


def circle_path(cx, cy, rx, ry) -> list[list[tuple]]:
    k = 0.5522847498307936
    return [[
        ((cx + rx, cy), (cx + rx, cy + k * ry), (cx + k * rx, cy + ry), (cx, cy + ry)),
        ((cx, cy + ry), (cx - k * rx, cy + ry), (cx - rx, cy + k * ry), (cx - rx, cy)),
        ((cx - rx, cy), (cx - rx, cy - k * ry), (cx - k * rx, cy - ry), (cx, cy - ry)),
        ((cx, cy - ry), (cx + k * rx, cy - ry), (cx + rx, cy - k * ry), (cx + rx, cy)),
    ]]


def element_to_contours(elem: ET.Element) -> list[list[tuple]]:
    tag = strip_ns(elem.tag)
    if tag == "path":
        return parse_path_cubics(elem.get("d", ""))
    if tag == "rect":
        x, y = parse_float(elem.get("x")), parse_float(elem.get("y"))
        w, h = parse_float(elem.get("width")), parse_float(elem.get("height"))
        if w <= 0 or h <= 0:
            return []
        rx_attr = elem.get("rx")
        ry_attr = elem.get("ry")
        rx = parse_float(rx_attr, 0.0)
        ry = parse_float(ry_attr, rx if rx_attr is not None else 0.0)
        if ry_attr is None and rx_attr is not None:
            ry = rx
        if rx > 0 and ry > 0:
            rx = min(rx, w / 2)
            ry = min(ry, h / 2)
            return rounded_rect_path(x, y, w, h, rx, ry)
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
        return [[line_to_cubic(pts[i], pts[i + 1]) for i in range(4)]]
    if tag == "circle":
        cx, cy = parse_float(elem.get("cx")), parse_float(elem.get("cy"))
        r = parse_float(elem.get("r"))
        return circle_path(cx, cy, r, r) if r > 0 else []
    if tag == "ellipse":
        cx, cy = parse_float(elem.get("cx")), parse_float(elem.get("cy"))
        rx, ry = parse_float(elem.get("rx")), parse_float(elem.get("ry"))
        return circle_path(cx, cy, rx, ry) if rx > 0 and ry > 0 else []
    if tag == "line":
        p0 = (parse_float(elem.get("x1")), parse_float(elem.get("y1")))
        p3 = (parse_float(elem.get("x2")), parse_float(elem.get("y2")))
        return [[line_to_cubic(p0, p3)]]
    if tag in {"polyline", "polygon"}:
        pts = parse_points(elem.get("points"))
        if len(pts) < 2:
            return []
        if tag == "polygon" and pts[0] != pts[-1]:
            pts.append(pts[0])
        return [[line_to_cubic(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]]
    return []


def rounded_rect_path(x, y, w, h, rx, ry) -> list[list[tuple]]:
    right = x + w
    bottom = y + h
    contour = []
    start = (x + rx, y)
    top_right = (right - rx, y)
    if start != top_right:
        contour.append(line_to_cubic(start, top_right))
    contour.append(arc_unit_to_cubic(right - rx, y + ry, rx, ry, 0.0, -math.pi / 2, 0.0))
    right_bottom = (right, bottom - ry)
    if contour[-1][3] != right_bottom:
        contour.append(line_to_cubic(contour[-1][3], right_bottom))
    contour.append(arc_unit_to_cubic(right - rx, bottom - ry, rx, ry, 0.0, 0.0, math.pi / 2))
    bottom_left = (x + rx, bottom)
    if contour[-1][3] != bottom_left:
        contour.append(line_to_cubic(contour[-1][3], bottom_left))
    contour.append(arc_unit_to_cubic(x + rx, bottom - ry, rx, ry, 0.0, math.pi / 2, math.pi))
    left_top = (x, y + ry)
    if contour[-1][3] != left_top:
        contour.append(line_to_cubic(contour[-1][3], left_top))
    contour.append(arc_unit_to_cubic(x + rx, y + ry, rx, ry, 0.0, math.pi, math.pi * 3 / 2))
    return [contour]


def inherited_attrs(parent: dict[str, str], elem: ET.Element) -> dict[str, str]:
    attrs = dict(parent)
    for key in INHERITED_ATTRS:
        if elem.get(key) is not None:
            attrs[key] = elem.get(key)
    style = parse_style(elem.get("style"))
    attrs.update(style)
    return attrs


def normalize_point(p, viewbox):
    x0, y0, w, h = viewbox
    return ((p[0] - x0) / w * 2 - 1, (p[1] - y0) / h * 2 - 1)


def point_distance(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def cubic_eval(cubic, t: float):
    p0, p1, p2, p3 = cubic
    mt = 1.0 - t
    return (
        mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
        mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1],
    )


def cubic_flatness(cubic) -> float:
    p0, p1, p2, p3 = cubic
    base = point_distance(p0, p3)
    if base == 0:
        return max(point_distance(p0, p1), point_distance(p0, p2))

    def line_distance(p):
        return abs(
            (p3[0] - p0[0]) * (p0[1] - p[1]) - (p0[0] - p[0]) * (p3[1] - p0[1])
        ) / base

    return max(line_distance(p1), line_distance(p2))


def sample_cubic(cubic, tolerance: float) -> list[tuple[float, float]]:
    if cubic_flatness(cubic) <= tolerance:
        return [cubic[0], cubic[3]]
    left, right = split_cubic(cubic, 0.5)
    return sample_cubic(left, tolerance)[:-1] + sample_cubic(right, tolerance)


def split_cubic(cubic, t: float):
    p0, p1, p2, p3 = cubic
    p01 = lerp(p0, p1, t)
    p12 = lerp(p1, p2, t)
    p23 = lerp(p2, p3, t)
    p012 = lerp(p01, p12, t)
    p123 = lerp(p12, p23, t)
    p0123 = lerp(p012, p123, t)
    return (p0, p01, p012, p0123), (p0123, p123, p23, p3)


def vector_between(a, b):
    return (b[0] - a[0], b[1] - a[1])


def unit(v):
    n = math.hypot(v[0], v[1])
    if n == 0:
        return (0.0, 0.0)
    return (v[0] / n, v[1] / n)


def chord_length_parameters(points):
    distances = [0.0]
    for i in range(1, len(points)):
        distances.append(distances[-1] + point_distance(points[i - 1], points[i]))
    total = distances[-1]
    if total == 0:
        return [0.0 for _ in points]
    return [d / total for d in distances]


def bezier_basis(t: float):
    mt = 1.0 - t
    return mt**3, 3 * mt**2 * t, 3 * mt * t**2, t**3


def fit_cubic_to_points(points):
    if len(points) == 2:
        return line_to_cubic(points[0], points[1])
    p0, p3 = points[0], points[-1]
    params = chord_length_parameters(points)
    tan1 = unit(vector_between(points[0], points[1]))
    tan2 = unit(vector_between(points[-1], points[-2]))
    c00 = c01 = c11 = x0 = x1 = 0.0
    for point, t in zip(points, params):
        b0, b1, b2, b3 = bezier_basis(t)
        a1 = (tan1[0] * b1, tan1[1] * b1)
        a2 = (tan2[0] * b2, tan2[1] * b2)
        tmp = (
            point[0] - (p0[0] * (b0 + b1) + p3[0] * (b2 + b3)),
            point[1] - (p0[1] * (b0 + b1) + p3[1] * (b2 + b3)),
        )
        c00 += a1[0] * a1[0] + a1[1] * a1[1]
        c01 += a1[0] * a2[0] + a1[1] * a2[1]
        c11 += a2[0] * a2[0] + a2[1] * a2[1]
        x0 += a1[0] * tmp[0] + a1[1] * tmp[1]
        x1 += a2[0] * tmp[0] + a2[1] * tmp[1]
    det = c00 * c11 - c01 * c01
    seg_len = point_distance(p0, p3)
    if abs(det) > 1e-12:
        alpha1 = (x0 * c11 - x1 * c01) / det
        alpha2 = (c00 * x1 - c01 * x0) / det
    else:
        alpha1 = alpha2 = seg_len / 3
    if alpha1 <= 1e-6 or alpha2 <= 1e-6:
        alpha1 = alpha2 = seg_len / 3
    p1 = (p0[0] + tan1[0] * alpha1, p0[1] + tan1[1] * alpha1)
    p2 = (p3[0] + tan2[0] * alpha2, p3[1] + tan2[1] * alpha2)
    return (p0, p1, p2, p3)


def max_fit_error(points, cubic):
    params = chord_length_parameters(points)
    max_error = -1.0
    split_index = len(points) // 2
    for i, (point, t) in enumerate(zip(points, params)):
        error = point_distance(point, cubic_eval(cubic, t))
        if error > max_error:
            max_error = error
            split_index = i
    if len(points) >= 8:
        margin = max(2, int(len(points) * 0.08))
        lo = min(margin, len(points) - 2)
        hi = max(lo + 1, len(points) - margin)
        if not (lo <= split_index < hi):
            interior = []
            for i, (point, t) in enumerate(zip(points[lo:hi], params[lo:hi]), start=lo):
                interior.append((point_distance(point, cubic_eval(cubic, t)), i))
            if interior:
                split_index = max(interior)[1]
    return max_error, max(1, min(len(points) - 2, split_index))


def fit_points_recursive(points, tolerance: float) -> list[tuple]:
    if len(points) < 2:
        return []
    if len(points) == 2:
        return [line_to_cubic(points[0], points[1])]
    cubic = fit_cubic_to_points(points)
    error, split_index = max_fit_error(points, cubic)
    if error <= tolerance:
        return [cubic]
    left = fit_points_recursive(points[: split_index + 1], tolerance)
    right = fit_points_recursive(points[split_index:], tolerance)
    return left + right


def corner_indices(points, corner_angle_degrees: float) -> list[int]:
    if len(points) < 3:
        return []
    threshold = math.radians(corner_angle_degrees)
    result = []
    for i in range(1, len(points) - 1):
        a = unit(vector_between(points[i], points[i - 1]))
        b = unit(vector_between(points[i], points[i + 1]))
        if a == (0.0, 0.0) or b == (0.0, 0.0):
            continue
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
        angle = math.acos(dot)
        if angle < math.pi - threshold:
            result.append(i)
    return result


def simplify_contour(
    contour,
    tolerance: float,
    sample_tolerance: float = 0.0005,
    corner_angle_degrees: float = 30.0,
):
    if tolerance <= 0 or len(contour) <= 1:
        return contour
    result = simplify_contour_once(contour, tolerance, sample_tolerance, corner_angle_degrees)
    if not result or has_smaller_min_segment(result, contour, sample_tolerance):
        return contour
    return result


def simplify_contour_once(
    contour,
    tolerance: float,
    sample_tolerance: float,
    corner_angle_degrees: float = 30.0,
):
    result: list[tuple] = []
    run: list[tuple] = []
    run_is_line = None

    def flush_run() -> None:
        nonlocal run, run_is_line, result
        if not run:
            return
        if run_is_line:
            result.extend(simplify_line_run(run, tolerance, sample_tolerance))
        else:
            result.extend(simplify_curve_run(run, tolerance, sample_tolerance, corner_angle_degrees))
        run = []
        run_is_line = None

    for cubic in contour:
        is_line = is_line_cubic(cubic, tolerance)
        if run and is_line != run_is_line:
            flush_run()
        run.append(cubic)
        run_is_line = is_line
    flush_run()
    return result


def tangent_turn_degrees(cubic) -> float:
    p0, p1, p2, p3 = cubic
    start = unit(vector_between(p0, p1))
    end = unit(vector_between(p2, p3))
    if start == (0.0, 0.0) or end == (0.0, 0.0):
        return 0.0
    dot = max(-1.0, min(1.0, start[0] * end[0] + start[1] * end[1]))
    return math.degrees(math.acos(dot))


def is_line_cubic(cubic, tolerance: float) -> bool:
    return cubic_flatness(cubic) <= max(tolerance * 0.25, 1e-6) and tangent_turn_degrees(cubic) <= 3.0


def simplify_line_run(run, tolerance: float, sample_tolerance: float):
    points = [run[0][0]] + [cubic[3] for cubic in run]
    if len(points) <= 2:
        return run
    simplified = [points[0]]
    angle_threshold = math.radians(3.0)
    for i in range(1, len(points) - 1):
        prev_pt = simplified[-1]
        point = points[i]
        next_pt = points[i + 1]
        v1 = unit(vector_between(prev_pt, point))
        v2 = unit(vector_between(point, next_pt))
        if v1 == (0.0, 0.0) or v2 == (0.0, 0.0):
            continue
        dot = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1]))
        angle = math.acos(dot)
        if angle > angle_threshold:
            simplified.append(point)
    simplified.append(points[-1])
    simplified_run = [line_to_cubic(simplified[i], simplified[i + 1]) for i in range(len(simplified) - 1)]
    if has_smaller_min_segment(simplified_run, run, sample_tolerance):
        return run
    return simplified_run


def simplify_curve_run(
    run,
    tolerance: float,
    sample_tolerance: float,
    corner_angle_degrees: float = 30.0,
):
    points: list[tuple[float, float]] = []
    sample_tol = max(sample_tolerance, 1e-6)
    for cubic in run:
        sampled = sample_cubic(cubic, sample_tol)
        if points:
            points.extend(sampled[1:])
        else:
            points.extend(sampled)
    if len(points) < 3:
        return run
    closed = False
    if len(points) < 3:
        return run

    breaks = [0] + corner_indices(points, corner_angle_degrees) + [len(points) - 1]
    breaks = sorted(set(breaks))
    fitted: list[tuple] = []
    for start, end in zip(breaks, breaks[1:]):
        if end > start:
            fitted.extend(fit_points_recursive(points[start : end + 1], tolerance))
    if closed:
        wrap_points = points[breaks[-1] :] + [points[0]]
        if len(wrap_points) >= 2:
            fitted.extend(fit_points_recursive(wrap_points, tolerance))
    if not fitted or has_smaller_min_segment(fitted, run, sample_tolerance):
        return run
    return fitted


def cubic_length(cubic, sample_tolerance: float = 0.0005) -> float:
    points = sample_cubic(cubic, max(sample_tolerance, 1e-6))
    return sum(point_distance(a, b) for a, b in zip(points, points[1:]))


def min_cubic_length(cubics, sample_tolerance: float) -> float:
    lengths = [cubic_length(cubic, sample_tolerance) for cubic in cubics]
    return min(lengths, default=0.0)


def has_smaller_min_segment(candidate, original, sample_tolerance: float) -> bool:
    original_min = min_cubic_length(original, sample_tolerance)
    candidate_min = min_cubic_length(candidate, sample_tolerance)
    epsilon = max(1e-9, sample_tolerance * 1e-3)
    return candidate_min + epsilon < original_min


def is_degenerate_cubic(cubic, epsilon: float) -> bool:
    p0, p1, p2, p3 = cubic
    return max(point_distance(p0, p1), point_distance(p0, p2), point_distance(p0, p3)) <= epsilon


def remove_degenerate_segments(contour, epsilon: float):
    return [cubic for cubic in contour if not is_degenerate_cubic(cubic, epsilon)]


def fit_one_cubic_to_cubics(cubics, tolerance: float, sample_tolerance: float):
    points: list[tuple[float, float]] = []
    for cubic in cubics:
        sampled = sample_cubic(cubic, max(sample_tolerance, 1e-6))
        if points:
            points.extend(sampled[1:])
        else:
            points.extend(sampled)
    if len(points) < 2:
        return None, float("inf")
    fitted = fit_cubic_to_points(points)
    error, _split = max_fit_error(points, fitted)
    return fitted, error


def max_distance_to_line(points, p0, p1) -> float:
    base = point_distance(p0, p1)
    if base == 0:
        return max((point_distance(point, p0) for point in points), default=0.0)
    return max(
        abs((p1[0] - p0[0]) * (p0[1] - point[1]) - (p0[0] - point[0]) * (p1[1] - p0[1])) / base
        for point in points
    )


def sampled_cubic_points(cubics, sample_tolerance: float):
    points: list[tuple[float, float]] = []
    for cubic in cubics:
        sampled = sample_cubic(cubic, max(sample_tolerance, 1e-6))
        if points:
            points.extend(sampled[1:])
        else:
            points.extend(sampled)
    return points


def merge_candidate(cubics, tolerance: float, sample_tolerance: float, min_length: float):
    line_flags = [is_line_cubic(cubic, tolerance) for cubic in cubics]
    if any(line_flags):
        line_lengths = [
            cubic_length(cubic, sample_tolerance)
            for cubic, is_line in zip(cubics, line_flags)
            if is_line
        ]
        points = sampled_cubic_points(cubics, sample_tolerance)
        linear = line_to_cubic(cubics[0][0], cubics[-1][3])
        line_error = max_distance_to_line(points, linear[0], linear[3])
        if all(line_flags):
            if line_error <= max(tolerance * 0.05, 1e-6):
                return linear, line_error
            return None, float("inf")
        if max(line_lengths, default=0.0) > min_length * 1.5:
            return None, float("inf")

    merged, error = fit_one_cubic_to_cubics(cubics, tolerance, sample_tolerance)
    return merged, error


def merge_short_segments(contour, tolerance: float, sample_tolerance: float, min_length: float):
    if len(contour) < 2 or min_length <= 0:
        return contour
    result = list(contour)
    max_iterations = len(result) * 3
    iterations = 0
    while len(result) >= 2 and iterations < max_iterations:
        iterations += 1
        lengths = [cubic_length(cubic, sample_tolerance) for cubic in result]
        candidates = [(length, index) for index, length in enumerate(lengths) if 0 < length < min_length]
        if not candidates:
            break
        _length, index = min(candidates)
        options = []
        if index > 0:
            merged, error = merge_candidate(
                result[index - 1 : index + 1],
                tolerance,
                sample_tolerance,
                min_length,
            )
            if merged is not None and error <= tolerance:
                options.append((error, index - 1, index, merged))
        if index + 1 < len(result):
            merged, error = merge_candidate(
                result[index : index + 2],
                tolerance,
                sample_tolerance,
                min_length,
            )
            if merged is not None and error <= tolerance:
                options.append((error, index, index + 1, merged))
        if not options:
            break
        _error, start, end, merged = min(options, key=lambda item: item[0])
        result[start : end + 1] = [merged]
    return result


def contour_signature(contour, precision: float = 1e-4):
    if not contour:
        return ()

    def quantize(point):
        return (round(point[0] / precision), round(point[1] / precision))

    items = tuple(tuple(quantize(point) for point in cubic) for cubic in contour)
    if len(items) <= 1:
        return items
    rotations = [items[i:] + items[:i] for i in range(len(items))]
    return min(rotations)


def dedupe_contours(contours):
    seen = set()
    result = []
    for contour in contours:
        signature = contour_signature(contour)
        if signature in seen:
            continue
        seen.add(signature)
        result.append(contour)
    return result


def cleanup_contour(contour, tolerance: float, sample_tolerance: float):
    if not contour:
        return contour
    epsilon = max(1e-7, tolerance * 1e-3)
    min_length = max(1e-6, tolerance * 5.0)
    result = remove_degenerate_segments(contour, epsilon)
    result = merge_short_segments(result, tolerance, sample_tolerance, min_length)
    result = remove_degenerate_segments(result, epsilon)
    return result


def sample_cubic_with_t(
    cubic,
    tolerance: float,
    t0: float = 0.0,
    t1: float = 1.0,
) -> list[tuple[float, tuple[float, float]]]:
    if cubic_flatness(cubic) <= tolerance:
        return [(t0, cubic[0]), (t1, cubic[3])]
    left, right = split_cubic(cubic, 0.5)
    tm = (t0 + t1) * 0.5
    return sample_cubic_with_t(left, tolerance, t0, tm)[:-1] + sample_cubic_with_t(right, tolerance, tm, t1)


def equal_arclength_split_parameters(cubic, parts: int, sample_tolerance: float) -> list[float]:
    if parts <= 1:
        return []
    samples = sample_cubic_with_t(cubic, max(sample_tolerance, 1e-6))
    cumulative = [0.0]
    for (_, a), (_, b) in zip(samples, samples[1:]):
        cumulative.append(cumulative[-1] + point_distance(a, b))
    total_length = cumulative[-1]
    if total_length <= 0:
        return []

    parameters = []
    cursor = 0
    for part_index in range(1, parts):
        target = total_length * part_index / parts
        while cursor + 1 < len(cumulative) and cumulative[cursor + 1] < target:
            cursor += 1
        if cursor + 1 >= len(cumulative):
            break
        left_len = cumulative[cursor]
        right_len = cumulative[cursor + 1]
        left_t = samples[cursor][0]
        right_t = samples[cursor + 1][0]
        if right_len <= left_len:
            t = left_t
        else:
            alpha = (target - left_len) / (right_len - left_len)
            t = left_t + alpha * (right_t - left_t)
        t = min(max(t, 1e-9), 1.0 - 1e-9)
        if not parameters or t > parameters[-1] + 1e-9:
            parameters.append(t)
    return parameters


def split_cubic_at_parameters(cubic, parameters: list[float]):
    pieces = []
    remainder = cubic
    previous_t = 0.0
    for t in parameters:
        if t <= previous_t or t >= 1.0:
            continue
        local_t = (t - previous_t) / (1.0 - previous_t)
        if local_t <= 1e-9 or local_t >= 1.0 - 1e-9:
            continue
        left, remainder = split_cubic(remainder, local_t)
        pieces.append(left)
        previous_t = t
    pieces.append(remainder)
    return pieces


def split_long_segments_by_max_length(
    records: list[ElementRecord],
    max_segment_length: float,
    sample_tolerance: float,
):
    if max_segment_length <= 0:
        return records, 0

    result = []
    added_segments = 0
    for record in records:
        contours = []
        for contour in record.contours:
            split_contour = []
            for cubic in contour:
                length = cubic_length(cubic, sample_tolerance)
                parts = int(math.ceil(length / max_segment_length)) if length > max_segment_length else 1
                if parts <= 1:
                    split_contour.append(cubic)
                    continue
                parameters = equal_arclength_split_parameters(cubic, parts, sample_tolerance)
                pieces = split_cubic_at_parameters(cubic, parameters)
                split_contour.extend(pieces)
                added_segments += max(0, len(pieces) - 1)
            contours.append(split_contour)
        result.append(
            ElementRecord(
                contours=contours,
                fill=record.fill,
                max_abs_coord=contours_max_abs(contours),
                bbox=contours_bbox(contours),
                segment_count=sum(len(contour) for contour in contours),
                order=record.order,
                dropped_background=record.dropped_background,
                repaired_coord_outlier=record.repaired_coord_outlier,
            )
        )
    return result, added_segments


def close_contour_with_line(contour, epsilon: float = 1e-6):
    if not contour or is_closed_contour(contour, epsilon):
        return contour
    return list(contour) + [line_to_cubic(contour[-1][3], contour[0][0])]






def _scaled_id(index: int, max_id: int) -> float:
    if max_id <= 0:
        return 0.0
    return float(index / max_id)


def _fixed_scaled_id(index: int, denominator: int) -> float:
    if denominator <= 0:
        raise ValueError("Fixed knot id denominator must be positive.")
    return float(index / denominator)


def contours_to_knot_rows(
    records: list[ElementRecord],
    *,
    structure_encoding: str = "flags",
    contour_denominator: int = 0,
    element_denominator: int = 0,
) -> tuple[list[Knot] | None, dict[str, int]]:
    rows: list[Knot] = []
    single_segment_contours_split = 0
    closed_records = []
    for record in records:
        contours = []
        for contour in record.contours:
            if not contour:
                continue
            closed = close_contour_with_line(contour)
            if len(closed) == 1:
                closed = list(split_cubic(closed[0], 0.5))
                single_segment_contours_split += 1
            contours.append(closed)
        closed_records.append((record, contours))
    closed_records = [(record, contours) for record, contours in closed_records if contours]
    total_elements = len(closed_records)
    total_contours = sum(len(contours) for _record, contours in closed_records)
    max_element_id = max(0, total_elements - 1)
    max_contour_id = max(0, total_contours - 1)
    info = {
        "knot_max_contour_id": max_contour_id,
        "knot_max_element_id": max_element_id,
        "knot_id_contour_denominator": int(contour_denominator or 0),
        "knot_id_element_denominator": int(element_denominator or 0),
        "knot_single_segment_contours_split": single_segment_contours_split,
    }
    if structure_encoding == "ids_fixed":
        if contour_denominator <= 0 or element_denominator <= 0:
            raise ValueError("ids_fixed requires positive contour and element denominators.")
        if max_contour_id > contour_denominator or max_element_id > element_denominator:
            info["knot_id_overlimit"] = True
            return None, info
    contour_id = 0
    for element_id, (record, closed_contours) in enumerate(closed_records):
        element_knot_count = sum(len(contour) for contour in closed_contours)
        element_knot_index = 0
        for contour in closed_contours:
            if not contour:
                continue
            for contour_index, cubic in enumerate(contour):
                previous = contour[contour_index - 1]
                p0, p1, _p2, _p3 = cubic
                h_out = (p1[0] - p0[0], p1[1] - p0[1])
                h_in = (previous[2][0] - p0[0], previous[2][1] - p0[1])
                rows.append(
                    Knot(
                        position=p0,
                        h_out=h_out,
                        h_in=h_in,
                        contour_end=float(contour_index == len(contour) - 1),
                        element_end=float(element_knot_index == element_knot_count - 1),
                        contour_id_scaled=(
                            _fixed_scaled_id(contour_id, contour_denominator)
                            if structure_encoding == "ids_fixed"
                            else _scaled_id(contour_id, max_contour_id)
                        ),
                        element_id_scaled=(
                            _fixed_scaled_id(element_id, element_denominator)
                            if structure_encoding == "ids_fixed"
                            else _scaled_id(element_id, max_element_id)
                        ),
                        fill=record.fill,
                    )
                )
                element_knot_index += 1
            contour_id += 1
    return rows, info








def contours_bbox(contours) -> tuple[float, float, float, float] | None:
    xs = []
    ys = []
    for contour in contours:
        for cubic in contour:
            for x, y in cubic:
                xs.append(float(x))
                ys.append(float(y))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def contours_sampled_bbox(contours, sample_tolerance: float) -> tuple[float, float, float, float] | None:
    xs = []
    ys = []
    sample_tol = max(sample_tolerance, 1e-6)
    for contour in contours:
        for cubic in contour:
            for x, y in sample_cubic(cubic, sample_tol):
                xs.append(float(x))
                ys.append(float(y))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def contours_max_abs(contours) -> float:
    bbox = contours_bbox(contours)
    if bbox is None:
        return 0.0
    return max(abs(value) for value in bbox)


def transform_point(point, scale: float, tx: float, ty: float):
    return (point[0] * scale + tx, point[1] * scale + ty)


def transform_contour(contour, scale: float, tx: float, ty: float):
    return [tuple(transform_point(point, scale, tx, ty) for point in cubic) for cubic in contour]


def transform_record(record: ElementRecord, scale: float, tx: float, ty: float) -> ElementRecord:
    contours = [transform_contour(contour, scale, tx, ty) for contour in record.contours]
    return ElementRecord(
        contours=contours,
        fill=record.fill,
        max_abs_coord=contours_max_abs(contours),
        bbox=contours_bbox(contours),
        segment_count=sum(len(contour) for contour in contours),
        order=record.order,
        repaired_coord_outlier=True,
    )


def bbox_exceeds_canvas(bbox: tuple[float, float, float, float], limit: float = 1.05) -> bool:
    min_x, min_y, max_x, max_y = bbox
    return min_x < -limit or min_y < -limit or max_x > limit or max_y > limit


def bbox_size(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    min_x, min_y, max_x, max_y = bbox
    return max_x - min_x, max_y - min_y


def is_background_record(record: ElementRecord) -> bool:
    if record.bbox is None:
        return False
    min_x, min_y, max_x, max_y = record.bbox
    width = max_x - min_x
    height = max_y - min_y
    covers_canvas = min_x <= -0.98 and min_y <= -0.98 and max_x >= 0.98 and max_y >= 0.98
    huge_canvas_cover = width >= 2.0 and height >= 2.0 and min_x <= -1.0 and min_y <= -1.0
    simple_shape = record.segment_count <= 8
    if not simple_shape or not (covers_canvas or huge_canvas_cover):
        return False
    return record.fill[3] <= 0.05


def repair_outside_canvas_records(records: list[ElementRecord], sample_tolerance: float):
    if not records:
        return records, False
    contours = [contour for record in records for contour in record.contours]
    sampled_bbox = contours_sampled_bbox(contours, sample_tolerance)
    if sampled_bbox is None or not bbox_exceeds_canvas(sampled_bbox):
        return records, False

    width, height = bbox_size(sampled_bbox)
    max_abs = max(abs(value) for value in sampled_bbox)
    comparable_to_canvas = 0.35 <= width <= 2.4 and 0.35 <= height <= 2.4
    if not comparable_to_canvas or max_abs > 5.0:
        return records, False

    target = 1.9
    scale = target / max(width, height)
    min_x, min_y, max_x, max_y = sampled_bbox
    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5
    tx = -center_x * scale
    ty = -center_y * scale
    repaired = [transform_record(record, scale, tx, ty) for record in records]
    repaired_bbox = contours_sampled_bbox(
        [contour for record in repaired for contour in record.contours],
        sample_tolerance,
    )
    if repaired_bbox is None or bbox_exceeds_canvas(repaired_bbox):
        return records, False
    return repaired, True


def normalize_outside_canvas_records(
    records: list[ElementRecord],
    sample_tolerance: float,
):
    """Uniformly fit finite outside-canvas geometry into the canonical canvas."""
    if not records:
        return records, False
    contours = [contour for record in records for contour in record.contours]
    sampled_bbox = contours_sampled_bbox(contours, sample_tolerance)
    if sampled_bbox is None or not bbox_exceeds_canvas(sampled_bbox):
        return records, False
    if not all(math.isfinite(value) for value in sampled_bbox):
        return records, False

    width, height = bbox_size(sampled_bbox)
    extent = max(width, height)
    if not math.isfinite(extent) or extent <= 1e-8:
        return records, False
    target = 1.9
    scale = target / extent
    min_x, min_y, max_x, max_y = sampled_bbox
    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5
    repaired = [
        transform_record(record, scale, -center_x * scale, -center_y * scale)
        for record in records
    ]
    repaired_bbox = contours_sampled_bbox(
        [contour for record in repaired for contour in record.contours],
        sample_tolerance,
    )
    if repaired_bbox is None or bbox_exceeds_canvas(repaired_bbox):
        return records, False
    return repaired, True


def visible_bbox_outlier(
    records: list[ElementRecord],
    sample_tolerance: float,
    max_visible_bbox_extent: float,
) -> tuple[bool, tuple[float, float, float, float] | None]:
    if max_visible_bbox_extent <= 0 or not records:
        return False, None
    contours = [contour for record in records for contour in record.contours]
    sampled_bbox = contours_sampled_bbox(contours, sample_tolerance)
    if sampled_bbox is None or not bbox_exceeds_canvas(sampled_bbox, max_visible_bbox_extent):
        return False, sampled_bbox

    width, height = bbox_size(sampled_bbox)
    max_abs = max(abs(value) for value in sampled_bbox)
    large_span = width > 2.4 or height > 2.4
    far_outside = max_abs > max(max_visible_bbox_extent, 1.75)
    return bool(large_span or far_outside), sampled_bbox


def resolved_outside_canvas_policy(
    repair_outside_canvas: bool | None,
    outside_canvas_policy: str,
) -> str:
    if repair_outside_canvas is not None:
        return "repair" if repair_outside_canvas else "ignore"
    if outside_canvas_policy not in {"skip", "repair", "normalize", "ignore"}:
        raise ValueError(f"Unsupported outside_canvas_policy: {outside_canvas_policy}")
    return outside_canvas_policy


def repair_coord_outlier_records(records: list[ElementRecord], max_abs_coord: float):
    if max_abs_coord <= 0:
        return records, False, None
    bad = [record for record in records if record.max_abs_coord > max_abs_coord]
    if not bad:
        return records, False, None

    good = [record for record in records if record.max_abs_coord <= max_abs_coord]
    bad_bbox = contours_bbox([contour for record in bad for contour in record.contours])
    if bad_bbox is None:
        return records, False, "coord_outlier"

    min_x, min_y, max_x, max_y = bad_bbox
    width = max_x - min_x
    height = max_y - min_y
    bad_segments = sum(record.segment_count for record in bad)
    good_segments = sum(record.segment_count for record in good)
    comparable_to_canvas = 0.35 <= width <= 2.4 and 0.35 <= height <= 2.4
    dominant_bad_group = bad_segments >= max(16, good_segments * 1.5)
    if not comparable_to_canvas or not dominant_bad_group:
        return records, False, "coord_outlier"

    target = 1.9
    scale = target / max(width, height)
    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5
    tx = -center_x * scale
    ty = -center_y * scale
    repaired = [transform_record(record, scale, tx, ty) for record in bad]
    if max((record.max_abs_coord for record in repaired), default=0.0) > 1.05:
        return records, False, "coord_outlier"
    return sorted(good + repaired, key=lambda record: record.order), True, None


def reverse_contour(contour):
    return [(cubic[3], cubic[2], cubic[1], cubic[0]) for cubic in reversed(contour)]


def is_closed_contour(contour, epsilon: float = 1e-5) -> bool:
    return bool(contour) and point_distance(contour[0][0], contour[-1][3]) <= epsilon


def normalize_closed_contour_start(contour, mode: str) -> tuple[list[tuple], bool]:
    if mode in {"", "preserve"} or len(contour) <= 1 or not is_closed_contour(contour):
        return contour, False
    if mode not in {"top_left", "top_left_f32"}:
        raise ValueError(f"Unsupported primitive_start_normalization={mode!r}.")
    bbox = contours_bbox([contour])
    if bbox is None:
        return contour, False
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    if mode == "top_left" and (width <= 1e-12 or height <= 1e-12):
        return contour, False

    def start_key(item):
        index, cubic = item
        x, y = cubic[0]
        if mode == "top_left_f32":
            return (float(np.float32(y)), float(np.float32(x)), index)
        nx = (x - x0) / width
        ny = (y - y0) / height
        return (ny, nx, index)

    start_index = min(enumerate(contour), key=start_key)[0]
    if start_index == 0:
        return contour, False
    return list(contour[start_index:]) + list(contour[:start_index]), True




def contour_polygon(contour, sample_tolerance: float) -> list[tuple[float, float]]:
    points = sampled_cubic_points(contour, sample_tolerance)
    if len(points) > 1 and point_distance(points[0], points[-1]) <= 1e-7:
        points = points[:-1]
    return points


def polygon_signed_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for a, b in zip(points, points[1:] + points[:1]):
        total += a[0] * b[1] - b[0] * a[1]
    return total * 0.5








def polygon_centroid(points: list[tuple[float, float]], area: float) -> tuple[float, float]:
    if len(points) < 3 or abs(area) <= 1e-12:
        x = sum(point[0] for point in points) / max(1, len(points))
        y = sum(point[1] for point in points) / max(1, len(points))
        return (x, y)
    cx = 0.0
    cy = 0.0
    factor = 0.0
    for a, b in zip(points, points[1:] + points[:1]):
        factor = a[0] * b[1] - b[0] * a[1]
        cx += (a[0] + b[0]) * factor
        cy += (a[1] + b[1]) * factor
    scale = 1.0 / (6.0 * area)
    return (cx * scale, cy * scale)


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    prev = polygon[-1]
    for curr in polygon:
        if ((curr[1] > y) != (prev[1] > y)):
            x_intersection = (prev[0] - curr[0]) * (y - curr[1]) / (prev[1] - curr[1]) + curr[0]
            if x < x_intersection:
                inside = not inside
        prev = curr
    return inside


def polygon_mostly_inside_polygon(
    inner: list[tuple[float, float]],
    outer: list[tuple[float, float]],
    *,
    threshold: float = 0.6,
    max_points: int = 64,
) -> bool:
    if len(inner) < 3 or len(outer) < 3:
        return False
    step = max(1, len(inner) // max_points)
    sample = inner[::step]
    if not sample:
        return False
    inside = sum(1 for point in sample if point_in_polygon(point, outer))
    return inside / len(sample) >= threshold


def normalize_depth_winding_contours(
    contours,
    sample_tolerance: float,
    *,
    return_rewound: bool = False,
):
    # Filled SVG subpaths are implicitly closed even when the source omits Z.
    # Knot encoding closes them later as well, so winding must be computed from
    # that same final geometry instead of silently skipping open subpaths.
    normalized = [close_contour_with_line(contour) for contour in contours]
    infos = []
    for index, contour in enumerate(normalized):
        polygon = contour_polygon(contour, sample_tolerance)
        area = polygon_signed_area(polygon)
        if len(polygon) < 3 or abs(area) <= 1e-12:
            continue
        infos.append(
            {
                "index": index,
                "polygon": polygon,
                "area": area,
                "abs_area": abs(area),
                "point": polygon_centroid(polygon, area),
            }
        )
    if not infos:
        return (normalized, 0) if return_rewound else normalized

    rewound = 0
    for info in infos:
        depth = 0
        for other in infos:
            if other["index"] == info["index"] or other["abs_area"] <= info["abs_area"]:
                continue
            if polygon_mostly_inside_polygon(
                info["polygon"],
                other["polygon"],
            ):
                depth += 1
        target_clockwise = depth % 2 == 0
        current_clockwise = info["area"] > 0.0
        if current_clockwise != target_clockwise:
            normalized[info["index"]] = reverse_contour(normalized[info["index"]])
            rewound += 1
    return (normalized, rewound) if return_rewound else normalized




def normalize_uniform_direction_contours(
    contours,
    sample_tolerance: float,
    *,
    clockwise: bool = True,
    return_rewound: bool = False,
):
    normalized = [close_contour_with_line(contour) for contour in contours]
    rewound = 0
    for index, contour in enumerate(normalized):
        polygon = contour_polygon(contour, sample_tolerance)
        area = polygon_signed_area(polygon)
        if len(polygon) < 3 or abs(area) <= 1e-12:
            continue
        current_clockwise = area > 0.0
        if current_clockwise != clockwise:
            normalized[index] = reverse_contour(normalized[index])
            rewound += 1
    return (normalized, rewound) if return_rewound else normalized


WHITE_FILL = (1.0, 1.0, 1.0, 1.0)


def contour_nesting_depths(
    contours,
    sample_tolerance: float,
) -> tuple[list[int], list[float | None], list[list[int]]]:
    infos = []
    areas: list[float | None] = [None for _ in contours]
    for index, contour in enumerate(contours):
        contour = close_contour_with_line(contour)
        polygon = contour_polygon(contour, sample_tolerance)
        area = polygon_signed_area(polygon)
        areas[index] = area
        if len(polygon) < 3 or abs(area) <= 1e-12:
            continue
        infos.append(
            {
                "index": index,
                "polygon": polygon,
                "abs_area": abs(area),
                "point": polygon_centroid(polygon, area),
            }
        )
    depths = [0 for _ in contours]
    ancestors: list[list[int]] = [[] for _ in contours]
    for info in infos:
        containing: list[tuple[float, int]] = []
        for other in infos:
            if other["index"] == info["index"] or other["abs_area"] <= info["abs_area"]:
                continue
            if polygon_mostly_inside_polygon(
                info["polygon"],
                other["polygon"],
            ):
                containing.append((other["abs_area"], other["index"]))
        depths[info["index"]] = len(containing)
        ancestors[info["index"]] = [index for _abs_area, index in sorted(containing)]
    return depths, areas, ancestors


def contour_area_sign(area: float | None) -> int:
    if area is None or abs(area) <= 1e-12:
        return 0
    return 1 if area > 0.0 else -1


def contour_is_white_hole(
    contour_index: int,
    fill_rule: str,
    depths: list[int],
    areas: list[float | None],
    ancestors: list[list[int]],
) -> bool:
    if fill_rule == "evenodd":
        return depths[contour_index] % 2 == 1
    winding = contour_area_sign(areas[contour_index])
    for ancestor_index in ancestors[contour_index]:
        winding += contour_area_sign(areas[ancestor_index])
    return winding == 0


def single_contour_record(
    contour,
    fill: tuple[float, float, float, float],
    order: int,
    *,
    dropped_background: bool = False,
    repaired_coord_outlier: bool = False,
) -> ElementRecord:
    return ElementRecord(
        contours=[contour],
        fill=fill,
        max_abs_coord=contours_max_abs([contour]),
        bbox=contours_bbox([contour]),
        segment_count=len(contour),
        order=order,
        dropped_background=dropped_background,
        repaired_coord_outlier=repaired_coord_outlier,
    )


def split_multi_contour_element_records(
    contours,
    fill: tuple[float, float, float, float],
    order_start: int,
    sample_tolerance: float,
    policy: str,
    fill_rule: str,
) -> tuple[list[ElementRecord], dict[str, int]]:
    depths, areas, ancestors = contour_nesting_depths(contours, sample_tolerance)
    fill_rule = "evenodd" if fill_rule == "evenodd" else "nonzero"
    records: list[ElementRecord] = []
    stats = {
        "split_elements": int(len(contours) > 1),
        "white_holes": 0,
        "rewound_holes": 0,
    }
    for contour_index, contour in enumerate(contours):
        if not contour:
            continue
        is_hole = contour_is_white_hole(contour_index, fill_rule, depths, areas, ancestors)
        contour_fill = WHITE_FILL if is_hole else fill
        output_contour = contour
        if is_hole:
            stats["white_holes"] += 1
            if policy == "split_white_holes_cw":
                area = areas[contour_index]
                current_clockwise = bool(area is not None and area > 0.0)
                if not current_clockwise:
                    output_contour = reverse_contour(output_contour)
                    stats["rewound_holes"] += 1
        records.append(single_contour_record(output_contour, contour_fill, order_start + len(records)))
    return records, stats


def preserves_primitive_shape(elem: ET.Element) -> bool:
    tag = strip_ns(elem.tag)
    if tag in {"circle", "ellipse"}:
        return True
    if tag == "rect":
        return True
    return False


def svg_to_segments(
    svg: str,
    max_segments: int,
    simplify_tolerance: float = 0.0,
    simplify_sample_tolerance: float = 0.0005,
    drop_overlength: bool = False,
    max_abs_coord: float = 0.0,
    drop_background: bool = True,
    reject_stroke: bool = True,
    geometry_format: str = "segments",
    geometry_encoding: str = "control_points",
    knot_structure_encoding: str = "flags",
    knot_sampling: str = "original",
    knot_spacing: float = 0.05,
    max_segment_length: float = 0.0,
    repair_outside_canvas: bool | None = None,
    outside_canvas_policy: str = "skip",
    max_visible_bbox_extent: float = DEFAULT_MAX_VISIBLE_BBOX_EXTENT,
    multi_contour_policy: str = "preserve",
    primitive_start_normalization: str = "top_left",
    knot_id_contour_denominator: int = 0,
    knot_id_element_denominator: int = 0,
    prune_overlength_small_elements: bool = False,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray | None, dict] | None:
    outside_canvas_policy = resolved_outside_canvas_policy(
        repair_outside_canvas,
        outside_canvas_policy,
    )
    root = ET.fromstring(svg)
    viewbox = parse_viewbox(root)
    gradients = collect_gradients(root)
    records: list[ElementRecord] = []
    info = info_result()
    if multi_contour_policy not in MULTI_CONTOUR_POLICIES:
        raise ValueError(f"Unsupported multi_contour_policy={multi_contour_policy!r}.")
    if primitive_start_normalization not in {"preserve", "top_left", "all_top_left"}:
        raise ValueError(
            f"Unsupported primitive_start_normalization={primitive_start_normalization!r}."
        )
    info["multi_contour_policy"] = multi_contour_policy
    info["primitive_start_normalization"] = primitive_start_normalization
    element_order = 0

    def walk(elem: ET.Element, transform, attrs):
        nonlocal element_order
        tag = strip_ns(elem.tag)
        current_transform = mat_mul(transform, parse_transform(elem.get("transform")))
        current_attrs = inherited_attrs(attrs, elem)
        if tag == "image":
            info["dropped_image_elements"] += 1
        if tag in {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}:
            element_attrs = current_attrs | dict(elem.attrib)
            if has_active_stroke(element_attrs):
                info["active_stroke_elements"] += 1
            fill = resolve_fill(element_attrs, gradients)
            if fill is None and fill_uses_paint_server(element_attrs):
                info["dropped_unsupported_paint_elements"] += 1
            if fill is not None:
                contours = element_to_contours(elem)
                simplified_contours = []
                preserve_shape = preserves_primitive_shape(elem)
                for contour in contours:
                    normalized_contour = [
                        tuple(normalize_point(apply_mat(current_transform, p), viewbox) for p in cubic)
                        for cubic in contour
                    ]
                    if preserve_shape:
                        simplified = normalized_contour
                    else:
                        simplified = simplify_contour(
                            normalized_contour,
                            simplify_tolerance,
                            simplify_sample_tolerance,
                        )
                    simplified_contours.append(
                        cleanup_contour(
                            simplified,
                            simplify_tolerance,
                            simplify_sample_tolerance,
                        )
                    )
                if primitive_start_normalization == "top_left" and tag != "path":
                    normalized_starts = []
                    for contour in simplified_contours:
                        contour, changed = normalize_closed_contour_start(
                            contour,
                            "top_left",
                        )
                        if changed:
                            info["primitive_start_normalized_contours"] += 1
                        normalized_starts.append(contour)
                    simplified_contours = normalized_starts
                simplified_contours = dedupe_contours([contour for contour in simplified_contours if contour])
                fill_rule = element_attrs.get("fill-rule", "").strip().lower()
                if multi_contour_policy == "evenodd_uniform":
                    simplified_contours, rewound = normalize_uniform_direction_contours(
                        simplified_contours,
                        simplify_sample_tolerance,
                        clockwise=True,
                        return_rewound=True,
                    )
                    if len(simplified_contours) > 1:
                        info["multi_contour_evenodd_uniform_elements"] += 1
                    info["multi_contour_direction_rewound"] += rewound
                elif multi_contour_policy == "nonzero" or (
                    multi_contour_policy == "preserve" and fill_rule == "evenodd"
                ):
                    simplified_contours, rewound = normalize_depth_winding_contours(
                        simplified_contours,
                        simplify_sample_tolerance,
                        return_rewound=True,
                    )
                    if len(simplified_contours) > 1:
                        info["multi_contour_nonzero_elements"] += 1
                    info["multi_contour_direction_rewound"] += rewound
                element_segment_count = sum(len(contour) for contour in simplified_contours)
                if element_segment_count:
                    if (
                        multi_contour_policy in {"preserve", "nonzero", "evenodd_uniform"}
                        or len(simplified_contours) <= 1
                    ):
                        records.append(
                            ElementRecord(
                                contours=simplified_contours,
                                fill=fill,
                                max_abs_coord=contours_max_abs(simplified_contours),
                                bbox=contours_bbox(simplified_contours),
                                segment_count=element_segment_count,
                                order=element_order,
                            )
                        )
                        element_order += 1
                    else:
                        split_records, split_stats = split_multi_contour_element_records(
                            simplified_contours,
                            fill,
                            element_order,
                            simplify_sample_tolerance,
                            multi_contour_policy,
                            fill_rule,
                        )
                        info["multi_contour_split_elements"] += split_stats["split_elements"]
                        info["multi_contour_white_holes"] += split_stats["white_holes"]
                        info["multi_contour_rewound_holes"] += split_stats["rewound_holes"]
                        records.extend(split_records)
                        element_order += len(split_records)
        for child in elem:
            walk(child, current_transform, current_attrs)

    walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), {})
    if reject_stroke and info["active_stroke_elements"]:
        info["skip_reason"] = "unsupported_stroke"
        return (None, info) if return_info else None

    if drop_background:
        filtered_records = []
        for record in records:
            if is_background_record(record):
                info["dropped_background_elements"] += 1
                info["dropped_background_segments"] += record.segment_count
                continue
            filtered_records.append(record)
        records = filtered_records

    if outside_canvas_policy in {"skip", "repair", "normalize"}:
        repair_function = (
            normalize_outside_canvas_records
            if outside_canvas_policy == "normalize"
            else repair_outside_canvas_records
        )
        candidate_records, outside_canvas_detected = repair_function(
            records, simplify_sample_tolerance
        )
        info["outside_canvas_detected"] = outside_canvas_detected
        if outside_canvas_detected:
            if outside_canvas_policy == "skip":
                info["skip_reason"] = "outside_canvas"
                return (None, info) if return_info else None
            records = candidate_records
            info["repaired_outside_canvas"] = True

    is_visible_outlier, visible_bbox = visible_bbox_outlier(
        records,
        simplify_sample_tolerance,
        max_visible_bbox_extent,
    )
    if visible_bbox is not None:
        info["visible_bbox"] = [float(value) for value in visible_bbox]
    if is_visible_outlier:
        info["visible_bbox_outlier"] = True
        info["skip_reason"] = "visible_bbox_outlier"
        info["max_abs_coord"] = max((record.max_abs_coord for record in records), default=0.0)
        return (None, info) if return_info else None

    info["max_abs_coord"] = max((record.max_abs_coord for record in records), default=0.0)
    records, repaired, skip_reason = repair_coord_outlier_records(records, max_abs_coord)
    info["repaired_coord_outlier"] = repaired
    if skip_reason is not None:
        info["skip_reason"] = skip_reason
        return (None, info) if return_info else None

    records, splits = split_long_segments_by_max_length(
        records,
        max_segment_length,
        simplify_sample_tolerance,
    )
    info["long_segment_split_segments"] = splits

    if (geometry_format, geometry_encoding, knot_structure_encoding, knot_sampling) != (
        "knots", "control_points", "flags", "original",
    ):
        raise ValueError("KnotFlow expects relative controls and binary knot flags.")
    rows, knot_info = contours_to_knot_rows(records)
    info.update(knot_info)
    if drop_overlength and len(rows) > max_segments:
        info["skip_reason"] = "overlength"
        return (None, info) if return_info else None
    tensor = np.empty((max_segments, 13), dtype=np.float32)
    valid_count = min(len(rows), max_segments)
    for i in range(valid_count, max_segments):
        tensor[i] = knot_pad_row(i - valid_count)
    for i, knot in enumerate(rows[:max_segments]):
        tensor[i] = (*knot.position, *knot.h_out, *knot.h_in, 1.0, knot.contour_end, knot.element_end, *knot.fill)
    info["max_abs_coord"] = tensor_max_abs_coord(tensor, "knots")
    info["num_segments"] = valid_count
    return (tensor, info) if return_info else tensor




def write_metadata_jsonl(path: Path, metadata: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for item in metadata:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_segment_shard(
    shards_dir: Path,
    shard_index: int,
    tensors: list[np.ndarray],
    metadata: list[dict],
    storage_format: str,
) -> dict:
    if storage_format == "npz":
        shard_name = f"shard_{shard_index:06d}.npz"
        shard_path = shards_dir / shard_name
        np.savez_compressed(
            shard_path,
            tensors=np.stack(tensors, axis=0),
            metadata=np.asarray(
                [json.dumps(item, ensure_ascii=False) for item in metadata],
                dtype=object,
            ),
        )
        return {
            "file": f"shards/{shard_name}",
            "num_samples": len(tensors),
            "storage_format": "npz",
        }

    if storage_format != "npy":
        raise ValueError(f"Unsupported storage format: {storage_format}")

    shard_name = f"shard_{shard_index:06d}"
    shard_dir = shards_dir / shard_name
    tmp_dir = shards_dir / f".{shard_name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    np.save(tmp_dir / "tensors.npy", np.stack(tensors, axis=0).astype(np.float32, copy=False))
    np.save(tmp_dir / "source_indices.npy", np.asarray([item["source_index"] for item in metadata], dtype=np.int64))
    write_metadata_jsonl(tmp_dir / "metadata.jsonl", metadata)
    if shard_dir.exists():
        if shard_dir.is_dir():
            shutil.rmtree(shard_dir)
        else:
            shard_dir.unlink()
    os.replace(tmp_dir, shard_dir)
    return {
        "file": f"shards/{shard_name}",
        "num_samples": len(tensors),
        "storage_format": "npy",
    }


def process_dataset(name, source, output_dir, max_samples, capacity, workers):
    if capacity < 1 or workers < 1 or (max_samples is not None and max_samples < 1):
        raise ValueError("Max segments, max samples and number of workers must be positive.")
    output = output_dir / name
    output.mkdir(parents=True, exist_ok=False)
    shards_dir = output / "shards"
    shards_dir.mkdir()
    jobs = ((name, index, sample, capacity) for index, sample in iter_dataset_samples(name, source))
    if max_samples is not None:
        jobs = itertools.islice(jobs, max_samples)
    tensors, metadata, shards = [], [], []
    total = 0

    def flush():
        if tensors:
            shards.append(write_segment_shard(shards_dir, len(shards), tensors, metadata, "npy"))
            tensors.clear()
            metadata.clear()

    with (concurrent.futures.ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        with (output / "metadata.jsonl").open("w", encoding="utf-8") as kept, \
             (output / "skipped.jsonl").open("w", encoding="utf-8") as skipped:
            while batch := list(itertools.islice(jobs, 128)):
                results = pool.map(process_sample_job, batch, chunksize=4) if pool else map(process_sample_job, batch)
                for rows, entry in results:
                    record_file = kept if rows is not None else skipped
                    record_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    if rows is not None:
                        tensors.append(rows)
                        metadata.append(entry)
                        total += 1
                        if len(tensors) == 1024:
                            flush()
    flush()
    if not total:
        raise ValueError(f"No SVGs met the knot constraints. See {output / 'skipped.jsonl'}")
    manifest = {
        "dataset": name, "source_path": source, "num_samples": total,
        "max_segments": capacity, "feature_dim": 13, "storage_format": "npy",
        "geometry_format": "knots", "geometry_encoding": "control_points",
        "structure_encoding": "flags", "svg_fill_rule": "nonzero",
        "simplify_tolerance": 0.008, "shards": shards,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonicalize training SVGs into 13-channel knots.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--json-path", help="ColorSVG JSON file or IconShop CSV file/dataset root.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-segments", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = parser.parse_args()
    spec = DATASETS[args.dataset]
    count = process_dataset(args.dataset, args.json_path or spec["path"], args.output_dir,
                            args.max_samples, args.max_segments, args.num_workers)
    print(f"{args.dataset}: wrote {count} knot tensors")


if __name__ == "__main__":
    main()
