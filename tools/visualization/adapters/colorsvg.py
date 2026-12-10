from __future__ import annotations

import re


FILLING_ATTR_RE = re.compile(r"\bfilling\s*=\s*([\"'])([01])\1", re.IGNORECASE)
PATH_TAG_RE = re.compile(r"<path\b[^>]*>", re.IGNORECASE)


def normalize_colorsvg_filling(svg: str) -> str:
    """Convert ColorSVG's custom filling attr to standard SVG fill-rule."""

    def normalize_path_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        if re.search(r"\bfill-rule\s*=", tag, flags=re.IGNORECASE):
            return tag
        filling_match = FILLING_ATTR_RE.search(tag)
        if filling_match is None:
            return tag
        fill_rule = "evenodd" if filling_match.group(2) == "0" else "nonzero"
        insert_at = -2 if tag.endswith("/>") else -1
        return f'{tag[:insert_at]} fill-rule="{fill_rule}"{tag[insert_at:]}'

    return PATH_TAG_RE.sub(normalize_path_tag, svg)


def parse_colorsvg(sample: dict) -> dict:
    """
    Parses ColorSVG format.
    Keys: svg, category
    """
    svg_content = sample.get('svg', '')
    category = sample.get('category', '')
    
    if svg_content:
        svg_content = normalize_colorsvg_filling(svg_content)

    if svg_content and not svg_content.strip().startswith("<svg"):
        svg_content = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">{svg_content}</svg>'
    
    return {
        "svg": svg_content,
        "title": category,
        "caption": ""
    }
