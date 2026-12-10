from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any


DEFAULT_FRAGMENT_VIEWBOX = "0 0 1024 1024"
SVG_FIELDS = ("svg_code", "svg")
SHAPE_TAGS = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
PAINT_ATTRS = (
    "fill",
    "fill-opacity",
    "fill-rule",
    "opacity",
    "stroke",
    "stroke-opacity",
    "stroke-width",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-miterlimit",
    "stroke-dasharray",
    "stroke-dashoffset",
    "style",
)
STYLE_RE = re.compile(r"\s*([^:]+)\s*:\s*([^;]+)")
FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
SVG_ROOT_RE = re.compile(
    r"^\s*(?:<\?xml[^>]*>\s*)?(?:<!--.*?-->\s*)*<svg(?:\s|>)",
    re.IGNORECASE | re.DOTALL,
)
SVG_OPEN_TAG_RE = re.compile(r"<svg\b([^>]*)(/?>)", re.IGNORECASE | re.DOTALL)
SVG_XMLNS_RE = re.compile(r"\sxmlns\s*=", re.IGNORECASE)
FENCED_SVG_RE = re.compile(r"```(?:xml|svg)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


class ConversionError(RuntimeError):
    pass


@dataclass
class SvgConversion:
    svg: str
    active_stroke_before: int
    active_stroke_after: int
    wrapped_fragment: bool


def extract_svg(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    match = FENCED_SVG_RE.search(text)
    return match.group(1).strip() if match else text


def ensure_svg_root(svg: str) -> tuple[str, bool]:
    svg = svg.strip()
    if not svg:
        return svg, False
    if SVG_ROOT_RE.match(svg):
        match = SVG_OPEN_TAG_RE.search(svg)
        if match and not SVG_XMLNS_RE.search(match.group(1)):
            svg = (
                svg[: match.start()]
                + '<svg xmlns="http://www.w3.org/2000/svg"'
                + match.group(1)
                + match.group(2)
                + svg[match.end() :]
            )
        return svg, False
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{DEFAULT_FRAGMENT_VIEWBOX}">{svg}</svg>',
        True,
    )


def parse_style(style: str | None) -> dict[str, str]:
    if not style:
        return {}
    parsed = {}
    for match in STYLE_RE.finditer(style):
        parsed[match.group(1).strip().lower()] = match.group(2).strip()
    return parsed


def parse_float(value: str | None, default: float, *, percent_scale: float = 1.0) -> float:
    if value is None:
        return default
    value = str(value).strip()
    if not value:
        return default
    match = FLOAT_RE.search(value)
    if not match:
        return default
    number = float(match.group(0))
    return number * percent_scale if value.endswith("%") else number


def strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def inherited_attrs(parent: dict[str, str], elem: ET.Element) -> dict[str, str]:
    attrs = dict(parent)
    for key in PAINT_ATTRS:
        if elem.get(key) is not None:
            attrs[key] = elem.get(key, "")
    attrs.update(parse_style(elem.get("style")))
    return attrs


def paint_is_active(value: str | None, default: str) -> bool:
    if value is None or value == "":
        value = default
    return value.strip().lower() not in {"none", "transparent"}


def has_active_stroke(attrs: dict[str, str]) -> bool:
    stroke = attrs.get("stroke")
    if not paint_is_active(stroke, "none"):
        return False
    opacity = parse_float(attrs.get("opacity"), 1.0, percent_scale=0.01)
    stroke_opacity = parse_float(attrs.get("stroke-opacity"), 1.0, percent_scale=0.01)
    stroke_width = parse_float(attrs.get("stroke-width"), 1.0)
    return opacity > 0.0 and stroke_opacity > 0.0 and stroke_width > 0.0


def count_active_stroke_elements(svg: str) -> int:
    if not svg.strip():
        return 0
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        raise ConversionError(f"invalid SVG XML: {exc}") from exc

    count = 0

    def walk(elem: ET.Element, attrs: dict[str, str]) -> None:
        nonlocal count
        current = inherited_attrs(attrs, elem)
        if strip_ns(elem.tag) in SHAPE_TAGS and has_active_stroke(current):
            count += 1
        for child in elem:
            walk(child, current)

    walk(root, {})
    return count


def convert_with_picosvg(svg: str, *, clip_to_viewbox: bool) -> str:
    try:
        from picosvg.svg import SVG
    except ImportError as exc:
        raise ConversionError(
            "picosvg backend is not installed. Install it with `pip install picosvg`."
        ) from exc

    try:
        converted = SVG.fromstring(svg).topicosvg(drop_unsupported=False, allow_text=False)
        if clip_to_viewbox:
            converted.clip_to_viewbox(inplace=True)
        return converted.tostring(pretty_print=False)
    except Exception as exc:  # picosvg raises ValueError for unsupported SVG features.
        raise ConversionError(f"picosvg conversion failed: {exc}") from exc


def normalize_svg(svg_text: Any, *, backend: str, clip_to_viewbox: bool) -> SvgConversion:
    svg = extract_svg(svg_text)
    if not svg:
        raise ConversionError("missing SVG content")
    svg, wrapped = ensure_svg_root(svg)
    active_before = count_active_stroke_elements(svg)
    if backend == "picosvg":
        converted = convert_with_picosvg(svg, clip_to_viewbox=clip_to_viewbox)
    else:
        raise ValueError(f"unsupported backend: {backend}")

    active_after = count_active_stroke_elements(converted)
    if active_after:
        raise ConversionError(f"normalized SVG still has {active_after} active stroke element(s)")
    return SvgConversion(converted, active_before, active_after, wrapped)
