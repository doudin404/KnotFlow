import numpy as np


def knots_to_svg(rows: np.ndarray, size: int = 256) -> str:
    """Export the contiguous active prefix with relative handles and nonzero fill."""
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != 13 or not np.isfinite(rows).all() or size < 1:
        raise ValueError("Expected finite [knots, 13] rows and a positive canvas size.")
    absent = np.flatnonzero(rows[:, 6] < 0.5)
    rows = rows[:int(absent[0]) if absent.size else len(rows)].copy()
    start = 0
    for end in [*(np.flatnonzero(rows[:, 8] >= 0.5) + 1), len(rows)]:
        if end > start:
            rows[start:end, 9:] = rows[start:end, 9:].mean(axis=0)
        start = end

    def point(xy) -> str:
        x, y = ((float(v) + 1) * size / 2 for v in xy)
        return f"{x:.4f} {y:.4f}"

    paths, commands = [], []
    color = None

    def emit():
        nonlocal color
        if commands and color is not None:
            r, g, b, a = (float(v) for v in color)
            fill = f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"
            opacity = "" if a >= 0.999 else f' fill-opacity="{a:.6g}"'
            paths.append(f'<path fill="{fill}" fill-rule="nonzero"{opacity} d="{" ".join(commands)}"/>')
        commands.clear()
        color = None

    start = 0
    for end in [*(np.flatnonzero(rows[:, 7] >= 0.5) + 1), len(rows)]:
        if end <= start:
            continue
        contour = rows[start:end]
        start = end
        if len(contour) >= 2:
            rgba = contour[0, 9:].clip(0, 1)
            if color is not None and any(abs(float(a) - float(b)) > 0.25 for a, b in zip(color, rgba)):
                emit()
            if color is None:
                color = rgba
            commands.append(f"M {point(contour[0, :2])}")
            for index, row in enumerate(contour):
                nxt = contour[(index + 1) % len(contour)]
                commands.append(f"C {point(row[:2] + row[2:4])} {point(nxt[:2] + nxt[4:6])} {point(nxt[:2])}")
            commands.append("Z")
        if contour[-1, 7] >= 0.5 and contour[-1, 8] >= 0.5:
            emit()
    emit()
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">' + "".join(paths) + "</svg>"
