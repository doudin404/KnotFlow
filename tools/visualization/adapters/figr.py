def parse_figr8_svg(sample: dict) -> dict:
    """
    Parses FIGR-8-SVG rows streamed from data_svg.csv + Data/*.svg.
    """
    svg_content = sample.get("svg") or sample.get("svg_code") or ""
    category = sample.get("category") or sample.get("category_name") or sample.get("name") or ""

    return {
        "svg": svg_content,
        "title": category,
        "caption": category,
        "category": category,
        "source": "FIGR-8-SVG",
        "svg_path": sample.get("svg_path", ""),
        "uuid": sample.get("uuid", ""),
    }


def parse_iconshop_svg(sample: dict) -> dict:
    """
    Parses IconShop/FIGR-SVG rows streamed from FIGR-SVG-*.csv + FIGR-SVG-svgo/*.svg.
    """
    svg_content = sample.get("svg") or sample.get("svg_code") or ""
    desc = sample.get("desc") or sample.get("caption") or ""
    label = sample.get("label") or sample.get("category") or sample.get("name") or ""
    text = desc or label

    return {
        "svg": svg_content,
        "title": text,
        "caption": text,
        "description": desc,
        "category": label,
        "source": "IconShop",
        "svg_path": sample.get("svg_path", ""),
        "uuid": sample.get("uuid", ""),
    }
