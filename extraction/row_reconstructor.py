"""Reconstruct OCR text regions into stable visual rows.

The clustering deliberately compares each incoming region with a row's
fixed median baseline/height instead of the expanding bounding box of all
members. This prevents chained merges where adjacent invoice lines collapse
into one large row.
"""

from pathlib import Path
import json
import statistics


def get_box_metrics(item):
    """Return normalized geometry for a RapidOCR polygon/box."""
    box = item.get("box")
    if not box:
        return None

    try:
        points = [(float(point[0]), float(point[1])) for point in box]
    except (TypeError, ValueError, IndexError):
        return None

    if len(points) < 4:
        return None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    width = max(x_max - x_min, 1.0)
    height = max(y_max - y_min, 1.0)

    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "x_center": (x_min + x_max) / 2,
        "y_center": (y_min + y_max) / 2,
        "width": width,
        "height": height,
        "text": str(item.get("text", "")).strip(),
        "confidence": item.get("confidence"),
    }


def _row_center(row):
    return statistics.median(item["y_center"] for item in row["items"])


def _row_height(row):
    return statistics.median(item["height"] for item in row["items"])


def _same_visual_row(item, row, tolerance_factor=0.55):
    """Match by baseline proximity with a limited overlap fallback."""
    center_distance = abs(item["y_center"] - _row_center(row))
    typical_height = _row_height(row)
    tolerance = max(3.0, min(12.0, tolerance_factor * (item["height"] + typical_height) / 2))

    if center_distance <= tolerance:
        return True

    # Overlap is useful for OCR boxes with slightly different heights, but
    # must be substantial and cannot grow the row's matching envelope.
    row_centers = [x["y_center"] for x in row["items"]]
    row_heights = [x["height"] for x in row["items"]]
    row_top = statistics.median([c - h / 2 for c, h in zip(row_centers, row_heights)])
    row_bottom = statistics.median([c + h / 2 for c, h in zip(row_centers, row_heights)])
    overlap = max(0.0, min(item["y_max"], row_bottom) - max(item["y_min"], row_top))
    smaller_height = max(1.0, min(item["height"], row_bottom - row_top))
    return overlap / smaller_height >= 0.60 and center_distance <= max(12.0, typical_height * 0.75)


def reconstruct_rows(page_words, tolerance_factor=0.55):
    """Group OCR regions into rows and preserve their original coordinates.

    Args:
        page_words: iterable of {text, box, confidence} OCR records.
        tolerance_factor: controls baseline tolerance; default works in
            pixels and scales with detected text height.

    Returns:
        List of row dictionaries compatible with the existing pipeline.
    """
    items = []
    for word in page_words or []:
        metrics = get_box_metrics(word)
        if metrics and metrics["text"]:
            items.append(metrics)

    # Stable top-to-bottom ordering; x is a deterministic tie-breaker.
    items.sort(key=lambda item: (item["y_center"], item["x_min"]))
    rows = []

    for item in items:
        candidates = [
            row for row in rows
            if _same_visual_row(item, row, tolerance_factor)
        ]
        if not candidates:
            rows.append({"items": [item]})
            continue

        # A region belongs to the closest row baseline, not the first match.
        best = min(candidates, key=lambda row: abs(item["y_center"] - _row_center(row)))
        best["items"].append(item)

    rows.sort(key=_row_center)
    result = []

    for row_number, row in enumerate(rows, start=1):
        row_items = sorted(row["items"], key=lambda item: (item["x_min"], item["y_center"]))
        result.append({
            "row_number": row_number,
            "y_center": round(_row_center(row), 2),
            "text": " | ".join(item["text"] for item in row_items),
            "items": [
                {
                    "text": item["text"],
                    "x_min": round(item["x_min"], 2),
                    "x_max": round(item["x_max"], 2),
                    "y_min": round(item["y_min"], 2),
                    "y_max": round(item["y_max"], 2),
                    "x_center": round(item["x_center"], 2),
                    "y_center": round(item["y_center"], 2),
                    "height": round(item["height"], 2),
                    "confidence": item["confidence"],
                }
                for item in row_items
            ],
        })

    return result


if __name__ == "__main__":
    input_file = Path("output/rapidocr_output.json")
    output_file = Path("output/reconstructed_rows.json")
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    data = json.loads(input_file.read_text(encoding="utf-8"))
    all_results = []
    for page in data.get("pages", []):
        all_results.append({
            "page_number": page.get("page_number"),
            "rows": reconstruct_rows(page.get("words", [])),
        })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(all_results, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Row reconstruction completed: {output_file}")
    for page in all_results:
        print(f"\nPage {page['page_number']}")
        for row in page["rows"]:
            print(f"Row {row['row_number']}: {row['text']}")


