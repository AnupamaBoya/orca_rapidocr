"""
CPU-friendly invoice line-item extractor.

Input:
    output/reconstructed_rows.json

Output:
    output/sample3_line_items.json

This module uses the OCR text and original bounding-box coordinates already
stored by row_reconstructor.py. It does not run OCR or modify OCR files.
"""
from __future__ import annotations
import math
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

DATE_RE = re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$")
NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
AMOUNT_RE = re.compile(r"^\(?-?\$?\s*-?\d[\d,]*\.\d{2}\)?(?:\s*\+?\s*(?:tx|tax))?$", re.I)

HEADER_DESC = {"description", "service description", "item", "product", "product service"}
HEADER_QTY = {"qty", "quantity"}
HEADER_TOTAL = {"total", "line total", "amount"}

SUMMARY_MARKERS = (
    "subtotal",
    "total discounted",
    "invoice total",
    "invoice balance due",
    "payment terms",
    "paid:",
)

# Fragments that are known to continue the immediately preceding description.
TEXT_CONTINUATIONS = {"option", "request", "(pvps)"}


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(value).lower())).strip()


def _money(value: str) -> Decimal | None:
    value = str(value).strip()
    if not AMOUNT_RE.fullmatch(value):
        return None
    # Some OCR outputs retain a printed tax suffix (for example, 39.00+tx).
    # Strip only that known suffix; do not extract arbitrary numbers from text.
    value = re.sub(r"\s*\+?\s*(?:tx|tax)$", "", value, flags=re.I).strip()
    cleaned = (
        value.replace("$", "")
        .replace(",", "")
        .replace("(", "-")
        .replace(")", "")
        .strip()
    )
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None

def _round_quantity_up(value):
    """Round positive quantities up to the next whole number."""
    if value is None:
        return None

    try:
        return str(math.ceil(float(value)))
    except (ValueError, TypeError):
        return None
def _flatten(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten reconstructed rows without losing original OCR coordinates."""
    result: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        for item_index, item in enumerate(row.get("items", [])):
            text = str(item.get("text", "")).strip()
            if not text:
                continue

            x_min = float(item.get("x_min", item.get("x_center", 0.0)))
            x_max = float(item.get("x_max", item.get("x_center", 0.0)))
            y_min = float(item.get("y_min", item.get("y_center", 0.0)))
            y_max = float(item.get("y_max", item.get("y_center", 0.0)))

            result.append({
                **item,
                "text": text,
                "x": float(item.get("x_center", (x_min + x_max) / 2)),
                "y": float(item.get("y_center", (y_min + y_max) / 2)),
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
                "row_number": row.get("row_number", row_index + 1),
                "row_index": row_index,
                "item_index": item_index,
            })
    return result


def _find_header(items: list[dict[str, Any]]):
    """Find DESCRIPTION, QTY and TOTAL headers by their text and x order."""
    descriptions = [x for x in items if _norm(x["text"]) in HEADER_DESC]
    quantities = [x for x in items if _norm(x["text"]) in HEADER_QTY]
    totals = [x for x in items if _norm(x["text"]) in HEADER_TOTAL]
    # Some invoices label the billable amount column Price rather than Total.
    # Use Price only when no explicit Total/Amount header exists.
    if not totals:
        totals = [x for x in items if _norm(x["text"]) in {"price", "price exc", "price excluding tax"}]
    discounts = [
        x for x in items
        if "disc" in _norm(x["text"]) or "discount" in _norm(x["text"])
    ]

    candidates = []
    for desc in descriptions:
        for qty in quantities:
            for total in totals:
                spread = max(desc["y"], qty["y"], total["y"]) - min(
                    desc["y"], qty["y"], total["y"]
                )
                if desc["x"] < qty["x"] < total["x"] and spread <= 100:
                    discount = (
                        min(discounts, key=lambda z: abs(z["y"] - total["y"]))
                        if discounts else None
                    )
                    candidates.append((spread, desc, qty, total, discount))

    if not candidates:
        return None

    _, desc, qty, total, discount = min(candidates, key=lambda x: x[0])
    return desc, qty, total, discount

def _find_net_price_header(items):
    """Detect invoices with Qty Description and Net Price columns."""
    qty_desc_headers = [
        x for x in items
        if _norm(x["text"]) == "qty description"
    ]

    net_price_headers = [
        x for x in items
        if _norm(x["text"]) == "net price"
    ]

    discounts = [
        x for x in items
        if "discount" in _norm(x["text"])
    ]

    candidates = []

    for desc in qty_desc_headers:
        for net in net_price_headers:
            spread = abs(desc["y"] - net["y"])

            if desc["x"] < net["x"] and spread <= 100:
                discount = (
                    min(discounts, key=lambda z: abs(z["y"] - net["y"]))
                    if discounts else None
                )
                candidates.append((spread, desc, net, discount))

    if not candidates:
        return None

    _, desc, net, discount = min(candidates, key=lambda x: x[0])
    return desc, net, discount

def _extract_net_price_layout(
    flat,
    header,
    max_vertical_distance=55.0
):
    """Extract invoices using Qty Description and Net Price columns."""

    desc_header, net_header, discount_header = header

    header_bottom = max(
        desc_header["y"],
        net_header["y"],
        discount_header["y"] if discount_header else 0.0
    )

    summary_y = min(
        (
            token["y"] for token in flat
            if any(
                marker in _norm(token["text"])
                for marker in SUMMARY_MARKERS
            )
        ),
        default=float("inf")
    )

    # Net Price column starts after the Discount column.
    amount_boundary = (
        (discount_header["x"] + net_header["x"]) / 2
        if discount_header
        else (desc_header["x"] + net_header["x"]) / 2
    )

    # Description column: exclude Date and For columns.
    description_boundary = (
        desc_header["x"] + net_header["x"]
    ) / 2

    body = [
        token for token in flat
        if token["y"] > header_bottom + 8
        and token["y"] < summary_y
        and token["x_min"] >= desc_header["x_min"] - 150
        and token["x"] < description_boundary
        and not DATE_RE.fullmatch(token["text"])
    ]

    # Exclude payment rows, not ordinary negative adjustments.
    descriptions = [
        token for token in body
        if "payment" not in _norm(token["text"])
        and not _money(token["text"])
    ]

    # Read amounts only from Net Price, never Price or Discount.
    amount_tokens = [
        token for token in flat
        if token["y"] > header_bottom - 55
        and token["y"] < summary_y
        and token["x"] >= amount_boundary
        and _money(token["text"]) is not None
    ]

    # Remove payment amounts using their vertical position.
    payment_rows = [
        token for token in body
        if "payment" in _norm(token["text"])
    ]

    payment_ys = [token["y"] for token in payment_rows]

    amount_tokens = [
        token for token in amount_tokens
        if not any(abs(token["y"] - y) <= 80 for y in payment_ys)
    ]

    descriptions = sorted(descriptions, key=lambda x: (x["y"], x["x"]))
    amount_tokens = _dedupe_numeric_tokens(amount_tokens)

    # Match rows in reading order.
    output = []

    for index, description in enumerate(descriptions):
        amount_token = (
            amount_tokens[index]
            if index < len(amount_tokens)
            else None
        )

        amount_value = (
            _money(amount_token["text"])
            if amount_token else None
        )

        # Remove only explicitly detected zero Net Price.
        if amount_value is not None and amount_value == Decimal("0.00"):
            continue

        # Quantity is embedded at the start of the description.
        match = re.match(
            r"^\s*(\d+(?:\.\d+)?)\s+(.+?)\s*$",
            description["text"]
        )

        quantity = (
            _round_quantity_up(match.group(1))
            if match else None
        )
        item_description = (
            match.group(2).strip()
            if match else description["text"].strip()
        )

        output.append({
            "service_date": None,
            "description": item_description,
            "quantity": quantity,
            "amount": (
                f"{amount_value:.2f}"
                if amount_value is not None else None
            ),
            "pet": None,
            "review_required": (
                quantity is None or amount_token is None
            ),
            "debug": {
                "description_row": description["row_number"],
                "amount_row": (
                    amount_token["row_number"]
                    if amount_token else None
                ),
                "amount_same_row": bool(
                    amount_token
                    and amount_token["row_index"]
                    == description["row_index"]
                )
            }
        })

    return output


def _dedupe_numeric_tokens(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate OCR detections at virtually identical coordinates only."""
    kept = []
    seen = set()
    for token in sorted(tokens, key=lambda x: (x["y"], x["x"])):
        key = (
            token["text"].casefold(),
            round(token["x"] / 3),
            round(token["y"] / 3),
        )
        if key not in seen:
            seen.add(key)
            kept.append(token)
    return kept


def _merge_description_fragments(
    descriptions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Merge only recognizable wrapped fragments:
    - Shift-Level + 2
    - Histopathology Additional Site + (PVPS)
    - GIA ... Single Use + Reloadable Stapler
    - CT Radiology Review + Option
    - CT Standard Review + Request
    """
    merged: list[dict[str, Any]] = []

    for token in sorted(descriptions, key=lambda x: (x["y"], x["x"])):
        text = token["text"].strip()
        if not merged:
            item = dict(token)
            item["merged_rows"] = []
            merged.append(item)
            continue

        previous = merged[-1]
        previous_text = previous["text"].strip().lower()
        current_text = text.lower()
        y_gap = token["y"] - previous["y"]

        numeric_level_fragment = (
            text == "2"
            and previous_text.rstrip().endswith("level")
        )
        known_text_fragment = current_text in TEXT_CONTINUATIONS
        stapler_fragment = (
            "single use" in previous_text
            and "reloadable stapler" in current_text
        )

        should_merge = (
            0 < y_gap <= 50
            and (
                numeric_level_fragment
                or known_text_fragment
                or stapler_fragment
            )
        )

        if should_merge:
            previous["text"] = (
                previous["text"].rstrip() + " " + text.lstrip()
            ).strip()
            previous["merged_rows"].extend([
                previous["row_number"], token["row_number"]
            ])
            previous["y_min"] = min(previous["y_min"], token["y_min"])
            previous["y_max"] = max(previous["y_max"], token["y_max"])
            previous["y"] = (previous["y_min"] + previous["y_max"]) / 2
        else:
            item = dict(token)
            item["merged_rows"] = []
            merged.append(item)

    # Keep each item anchored by its original first description token.
    # The expanded y-box is retained for overlap calculations.
    return merged


def _vertical_overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    return max(
        0.0,
        min(float(a["y_max"]), float(b["y_max"]))
        - max(float(a["y_min"]), float(b["y_min"])),
    )


def _ordered_match(
    items: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
    *,
    field: str,
    max_distance: float,
    skip_item_cost: float,
    skip_token_cost: float,
) -> dict[int, tuple[dict[str, Any], float]]:
    """
    One-to-one, order-preserving matching.

    The dynamic-programming alignment prevents an OCR value from being reused
    and prevents a later line item from stealing an earlier line's value.
    """
    items = sorted(items, key=lambda x: (x.get("anchor", x["y"]), x["x"]))
    tokens = sorted(tokens, key=lambda x: (x["y"], x["x"]))

    n, m = len(items), len(tokens)
    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    action: list[list[tuple[str, int, int] | None]] = [
        [None] * (m + 1) for _ in range(n + 1)
    ]
    dp[0][0] = 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            current = dp[i][j]
            if current == inf:
                continue

            if i < n and current + skip_item_cost < dp[i + 1][j]:
                dp[i + 1][j] = current + skip_item_cost
                action[i + 1][j] = ("skip_item", i, j)

            if j < m and current + skip_token_cost < dp[i][j + 1]:
                dp[i][j + 1] = current + skip_token_cost
                action[i][j + 1] = ("skip_token", i, j)

            if i >= n or j >= m:
                continue

            item = items[i]
            token = tokens[j]
            anchor = item.get("anchor", item["y"]) if field == "amount" else item["y"]
            distance = abs(float(anchor) - float(token["y"]))

            if distance > max_distance:
                continue

            cost = distance

            if field == "amount":
                # If the amount box begins before the next description and the
                # preceding item is almost equally aligned, prefer the earlier
                # item. This resolves overlapping OCR boxes at row boundaries.
                if i > 0 and token["y_min"] < item["y_min"]:
                    previous = items[i - 1]
                    previous_distance = abs(
                        float(previous.get("anchor", previous["y"])) - token["y"]
                    )
                    previous_overlap = (
                        _vertical_overlap(previous, token)
                    )
                    current_overlap = _vertical_overlap(item, token)

                    if (
                        previous_distance <= max_distance
                        and previous_overlap >= current_overlap - 3
                        and previous_distance <= distance + 5
                    ):
                        cost += 3.0

            if current + cost < dp[i + 1][j + 1]:
                dp[i + 1][j + 1] = current + cost
                action[i + 1][j + 1] = ("pair", i, j)

    assignments: dict[int, tuple[dict[str, Any], float]] = {}
    i, j = n, m
    while i > 0 or j > 0:
        step = action[i][j]
        if step is None:
            break
        kind, previous_i, previous_j = step
        if kind == "pair":
            token = tokens[previous_j]
            item = items[previous_i]
            anchor = item.get("anchor", item["y"]) if field == "amount" else item["y"]
            assignments[previous_i] = (token, abs(float(anchor) - token["y"]))
        i, j = previous_i, previous_j

    # Re-map indexes to the caller's item order (which is already sorted).
    return assignments



def _extract_explicit_patient_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """
    Extract row-oriented tables when a Patient/Pet column is explicitly present.
    Uses header labels and OCR row geometry; no vendor names or fixed coordinates.
    Returns None when this table layout is not detected.
    """
    flat = _flatten(rows)
    if not flat:
        return None

    header_tokens = []
    for token in flat:
        label = _norm(token["text"])
        if label in {
            "patient", "pet", "animal", "description", "service",
            "qty", "quantity", "total", "line total", "amount",
            "subtotal", "tax", "date", "provider", "staff member",
            "price", "price exc"
        }:
            header_tokens.append(token)

    # Find the row containing Patient/Pet + Description + Quantity + final amount header.
    by_row = {}
    for token in header_tokens:
        by_row.setdefault(token["row_index"], []).append(token)

    chosen = None
    for row_index, tokens in by_row.items():
        labels = {_norm(t["text"]) for t in tokens}
        has_patient = bool(labels & {"patient", "pet", "animal"})
        has_desc = bool(labels & {"description", "service"})
        has_qty = bool(labels & {"qty", "quantity"})
        has_amount = bool(labels & {"total", "line total", "amount"})
        if has_patient and has_desc and has_qty and has_amount:
            chosen = sorted(tokens, key=lambda t: t["x"])
            break

    if not chosen:
        return None

    # Choose the rightmost Total/Line Total/Amount as the billable amount.
    amount_headers = [
        t for t in chosen
        if _norm(t["text"]) in {"total", "line total", "amount"}
    ]
    amount_header = max(amount_headers, key=lambda t: t["x"])
    desc_header = next(t for t in chosen if _norm(t["text"]) in {"description", "service"})
    qty_header = next(t for t in chosen if _norm(t["text"]) in {"qty", "quantity"})
    patient_header = next(t for t in chosen if _norm(t["text"]) in {"patient", "pet", "animal"})

    # Column boundaries are midpoints between adjacent header centers.
    ordered_headers = sorted(chosen, key=lambda t: t["x"])
    centers = [t["x"] for t in ordered_headers]

    def bounds(header):
        pos = centers.index(header["x"])
        left = (centers[pos - 1] + centers[pos]) / 2 if pos else float("-inf")
        right = (centers[pos] + centers[pos + 1]) / 2 if pos + 1 < len(centers) else float("inf")
        return left, right

    patient_left, patient_right = bounds(patient_header)
    desc_left, desc_right = bounds(desc_header)
    qty_left, qty_right = bounds(qty_header)
    amount_left, amount_right = bounds(amount_header)

    header_y = max(t["y"] for t in chosen)
    output = []

    for row in rows:
        row_index = rows.index(row)
        row_tokens = [
            t for t in flat
            if t["row_index"] == row_index and t["y"] > header_y
        ]
        if not row_tokens:
            continue

        # Ignore totals/summary rows and rows without a description cell.
        row_text = " ".join(t["text"] for t in row_tokens)
        norm_row = _norm(row_text)
        if any(marker in norm_row for marker in (
            "subtotal", "invoice total", "total paid", "amount due",
            "amount remaining", "balance due", "paid in transaction"
        )):
            continue

        def in_col(token, left, right):
            return left <= token["x"] < right

        desc_parts = [
            t for t in row_tokens
            if in_col(t, desc_left, desc_right)
            and not DATE_RE.fullmatch(t["text"])
            and _money(t["text"]) is None
        ]
        if not desc_parts:
            continue

        description = " ".join(t["text"].strip() for t in sorted(desc_parts, key=lambda t: t["x"])).strip()
        if not description or _norm(description) in {
            "description", "service", "patient", "pet", "animal", "provider"
        }:
            continue

        amount_tokens = [
            t for t in row_tokens
            if in_col(t, amount_left, amount_right) and _money(t["text"]) is not None
        ]
        amount_token = max(amount_tokens, key=lambda t: t["x"]) if amount_tokens else None
        amount_value = _money(amount_token["text"]) if amount_token else None

        # Explicit zero final totals are removed; absent totals remain reviewable.
        if amount_value == Decimal("0.00"):
            continue

        qty_tokens = [
            t for t in row_tokens
            if in_col(t, qty_left, qty_right)
            and NUMBER_RE.fullmatch(t["text"].replace(",", ""))
        ]
        qty_token = qty_tokens[0] if qty_tokens else None
        qty = _round_quantity_up(qty_token["text"]) if qty_token else None

        patient_tokens = [
            t for t in row_tokens
            if in_col(t, patient_left, patient_right)
        ]
        pet = " ".join(t["text"] for t in sorted(patient_tokens, key=lambda t: t["x"])).strip() or None

        date_token = next((t for t in row_tokens if DATE_RE.fullmatch(t["text"])), None)

        output.append({
            "service_date": date_token["text"] if date_token else None,
            "description": description,
            "quantity": qty,
            "amount": f"{amount_value:.2f}" if amount_value is not None else None,
            "pet": pet,
            "review_required": qty is None or amount_token is None,
            "debug": {
                "description_row": row.get("row_number", row_index + 1),
                "quantity_row": qty_token.get("row_number") if qty_token else None,
                "amount_row": amount_token.get("row_number") if amount_token else None,
                "patient_row": row.get("row_number", row_index + 1),
                "layout": "explicit_patient_column"
            }
        })

    return output



def _extract_row_anchored_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """
    Layout-independent row-first extraction for tables with recognizable headers.
    A billable row is anchored by its description plus a quantity and/or final
    amount cell on the same visual row. Wrapped detail rows are attached to that
    item; explicit "Ordered for" rows attach a patient without becoming items.
    Returns None when the page does not expose a sufficiently clear table.
    """
    flat = _flatten(rows)
    if not flat:
        return None

    by_row: dict[int, list[dict[str, Any]]] = {}
    for token in flat:
        by_row.setdefault(token["row_index"], []).append(token)

    # Detect one coherent header row using semantic labels, not page coordinates.
    header_candidates = []
    desc_labels = {
        "description", "item", "product", "service", "item description",
        "product description", "procedure", "product service",
        "code description", "code desc", "product or service",
        "product service description", "service item"
    }
    qty_labels = {"qty", "quantity", "units"}
    amount_priority = [
        {"net price", "net amount", "line total", "extended price", "extended amount",
         "ext price", "total price", "total amount", "line amount", "total"},
        {"amount", "price", "unit price", "unit cost", "charge", "fee"}
    ]
    for row_idx, tokens in by_row.items():
        labels = {_norm(t["text"]) for t in tokens}
        desc = [t for t in tokens if _norm(t["text"]) in desc_labels]
        qty = [t for t in tokens if _norm(t["text"]) in qty_labels]
        amount = [t for t in tokens if _norm(t["text"]) in set().union(*amount_priority)]
        if desc and (qty or amount):
            score = 3 * bool(desc) + 2 * bool(qty) + bool(amount)
            header_candidates.append((score, row_idx, desc, qty, amount, tokens))
    if not header_candidates:
        return None
    _, header_idx, descs, qtys, amounts, header_tokens = max(
        header_candidates, key=lambda x: (x[0], len(x[5]))
    )
    desc_header = min(descs, key=lambda t: t["x"])
    qty_header = min(qtys, key=lambda t: t["x"]) if qtys else None

    # Prefer the rightmost semantically final amount column. Never use Discount.
    final_amounts = [
        t for t in amounts
        if _norm(t["text"]) not in {"price", "unit price", "unit cost", "charge", "fee"}
    ]
    if final_amounts:
        amount_header = max(final_amounts, key=lambda t: t["x"])
    elif amounts:
        amount_header = max(amounts, key=lambda t: t["x"])
    else:
        return None

    # Build column boundaries from header centers. This adapts to page scaling.
    headers = sorted(
        {id(t): t for t in [desc_header, *([qty_header] if qty_header else []), amount_header]}.values(),
        key=lambda t: t["x"]
    )
    centers = [t["x"] for t in headers]
    def column_bounds(header):
        pos = next(i for i, t in enumerate(headers) if t is header)
        left = (centers[pos-1] + centers[pos]) / 2 if pos else float("-inf")
        right = (centers[pos] + centers[pos+1]) / 2 if pos+1 < len(centers) else float("inf")
        return left, right
    desc_left, desc_right = column_bounds(desc_header)
    qty_bounds = column_bounds(qty_header) if qty_header else (float("-inf"), float("inf"))
    amount_bounds = column_bounds(amount_header)

    # Find the table's ending summary region.
    summary_re = re.compile(
        r"\b(?:sub\s*total|invoice\s*total|total\s*paid|amount\s*due|balance\s*due|"
        r"amount\s*remaining|payment\s*method|thank\s*you|total\s+for|"
        r"total\s+products|sales\s+tax|previous\s+balance)\b", re.I
    )
    summary_idx = next(
        (idx for idx in sorted(by_row) if idx > header_idx and
         summary_re.search(" ".join(t["text"] for t in by_row[idx]))),
        max(by_row) + 1
    )

    def inside(token, bounds):
        return bounds[0] <= token["x"] < bounds[1]

    anchors = []
    for row_idx in sorted(by_row):
        if row_idx <= header_idx or row_idx >= summary_idx:
            continue
        tokens = by_row[row_idx]
        desc_parts = [
            t for t in tokens if inside(t, (desc_left, desc_right))
            and _money(t["text"]) is None
            and not DATE_RE.fullmatch(t["text"])
            and _norm(t["text"]) not in {"item", "description", "product", "service"}
        ]
        if not desc_parts:
            continue
        desc_text = " ".join(t["text"] for t in sorted(desc_parts, key=lambda z:z["x"])).strip()
        if not desc_text or re.match(r"^(?:ordered\s+for|pet\s*:|patient\s*:)", desc_text, re.I):
            continue

        qty_tokens = [
            t for t in tokens if qty_header and inside(t, qty_bounds)
            and re.match(r"^\s*\d+(?:\.\d+)?(?:\s*[A-Za-z]+)?\s*$", t["text"].replace(",", ""))
        ]
        amount_tokens = [
            t for t in tokens if inside(t, amount_bounds) and _money(t["text"]) is not None
        ]
        # A row with a product description and either a quantity or a money value
        # is a billable-row candidate. Description-only rows are continuations.
        if qty_tokens or amount_tokens:
            anchors.append({
                "row_idx": row_idx,
                "row_number": tokens[0]["row_number"],
                "description": desc_text,
                "qty_token": qty_tokens[0] if qty_tokens else None,
                "amount_token": max(amount_tokens, key=lambda z:z["x"]) if amount_tokens else None,
                "date_token": next((t for t in tokens if DATE_RE.fullmatch(t["text"])), None),
                "pet": None,
                "details": [],
                "source_tokens": tokens
            })

    if not anchors:
        # A table was found, but no confidently identifiable billable rows.
        return []

    # Associate intervening description-only rows with the preceding item.
    for row_idx in sorted(by_row):
        if row_idx <= header_idx or row_idx >= summary_idx:
            continue
        if any(a["row_idx"] == row_idx for a in anchors):
            continue
        tokens = by_row[row_idx]
        row_text = " ".join(t["text"] for t in tokens).strip()
        if not row_text:
            continue
        ordered_match = re.search(
            r"\bordered\s+for\s+(.+?)(?:\s*[·•-]\s*(?:complete|fulfilled|pending))?$",
            row_text, re.I
        )
        preceding = [a for a in anchors if a["row_idx"] < row_idx]
        if not preceding:
            continue
        target = preceding[-1]
        next_anchor = next((a for a in anchors if a["row_idx"] > row_idx), None)
        if ordered_match:
            pet = ordered_match.group(1).strip(" :#-·•")
            if _is_reasonable_pet_label(pet):
                target["pet"] = pet
        elif row_idx - target["row_idx"] <= 4:
            detail = " ".join(
                t["text"] for t in sorted(tokens, key=lambda z:z["x"])
                if _money(t["text"]) is None
            ).strip()
            if detail and not summary_re.search(detail):
                # A wrapped product name may be split so that the first line
                # has no amount and the next line carries qty/amount. If the
                # next billable description begins with a parenthetical/code
                # continuation, prepend this fragment to that next item.
                if (
                    next_anchor
                    and next_anchor["row_idx"] - row_idx <= 2
                    and re.match(r"^[\[(]", next_anchor["description"].strip())
                ):
                    next_anchor["description"] = detail + " " + next_anchor["description"]
                else:
                    target["details"].append(detail)

    output = []
    for anchor in anchors:
        amount_token = anchor["amount_token"]
        amount_value = _money(amount_token["text"]) if amount_token else None
        # Remove only an explicitly present zero in the selected final amount column.
        if amount_value == Decimal("0.00"):
            continue
        qty_token = anchor["qty_token"]
        description = anchor["description"]
        if anchor["details"]:
            description += " " + " ".join(anchor["details"])
        output.append({
            "service_date": anchor["date_token"]["text"] if anchor["date_token"] else None,
            "description": description,
            "quantity": (
                _round_quantity_up(re.match(r"^\s*(\d+(?:\.\d+)?)", qty_token["text"].replace(",", "")).group(1))
                if qty_token and re.match(r"^\s*(\d+(?:\.\d+)?)", qty_token["text"].replace(",", ""))
                else None
            ),
            "amount": f"{amount_value:.2f}" if amount_value is not None else None,
            "pet": anchor["pet"],
            "review_required": qty_token is None or amount_token is None,
            "debug": {
                "description_row": anchor["row_number"],
                "quantity_row": qty_token.get("row_number") if qty_token else None,
                "amount_row": amount_token.get("row_number") if amount_token else None,
                "merged_detail_rows": True if anchor["details"] else [],
                "pet_source": "ordered_for_row" if anchor["pet"] else None,
                "layout": "row_anchored_semantic_columns"
            }
        })
    return output


def _is_reasonable_pet_label(value: str) -> bool:
    value = re.sub(r"\s+", " ", str(value or "")).strip(" .,:;#-")
    if not value or len(value) > 50:
        return False
    if re.search(r"\b(?:complete|fulfilled|pending|subtotal|total|invoice|payment)\b", value, re.I):
        return False
    return bool(re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ .'-]*", value))


def extract_line_items(
    rows: list[dict[str, Any]],
    max_vertical_distance: float = 55.0,
) -> list[dict[str, Any]]:
    """
    Extract line items from one page's reconstructed OCR rows.

    Returns [] for pages without an invoice table (for example, claim forms).
    """
    flat = _flatten(rows)
    if not flat:
        return []

    # Prefer explicit row-level patient mapping when the table exposes a Patient/Pet column.
    # This must run before generic column inference so Patient/Provider columns
    # are not accidentally folded into the description column.
    patient_table = _extract_explicit_patient_table(rows)
    if patient_table is not None:
        return patient_table

    # Prefer same-row evidence: it prevents continuation/detail rows from
    # becoming fake line items and keeps quantity/amount tied to their product.
    row_anchored = _extract_row_anchored_table(rows)
    if row_anchored is not None:
        return row_anchored

    # First check for the combined Qty Description / Net Price layout.
    net_price_header = _find_net_price_header(flat)

    if net_price_header:
        return _extract_net_price_layout(
            flat,
            net_price_header,
            max_vertical_distance
        )

    # Otherwise, use the existing extraction logic.
    header = _find_header(flat)

    if not header:
        return []

    desc_header, qty_header, total_header, discount_header = header

    desc_qty_boundary = (desc_header["x"] + qty_header["x"]) / 2
    qty_discount_boundary = (
        (qty_header["x"] + discount_header["x"]) / 2
        if discount_header else (qty_header["x"] + total_header["x"]) / 2
    )
    discount_total_boundary = (
        (discount_header["x"] + total_header["x"]) / 2
        if discount_header else (qty_header["x"] + total_header["x"]) / 2
    )

    # Description and quantity candidates begin below the table header.
    # Amounts are collected separately with an upper allowance because OCR
    # can place the first total above the description/header baseline.
    header_bottom = max(
        desc_header["y"], qty_header["y"], total_header["y"],
        discount_header["y"] if discount_header else 0.0,
    )
    summary_y = min(
        (
            token["y"] for token in flat
            if any(marker in _norm(token["text"]) for marker in SUMMARY_MARKERS)
        ),
        default=float("inf"),
    )

    body = [
        token for token in flat
        if token["y"] > header_bottom + 8
        and token["y"] < summary_y
        and not DATE_RE.fullmatch(token["text"])
    ]

    descriptions = [
        token for token in body
        if token["x"] < desc_qty_boundary
        and _norm(token["text"]) not in HEADER_DESC
        and _norm(token["text"]) not in {"bill to", "patient", "pet", "animal", "clinical", "provider", "staff member"}
    ]
    quantities = [
        token for token in body
        if desc_qty_boundary <= token["x"] < qty_discount_boundary
        and NUMBER_RE.fullmatch(token["text"])
    ]
    # Deliberately use only the TOTAL column. Discount tokens are never
    # considered as line-item amounts.
    # Total-column OCR boxes can be vertically offset from description boxes.
    # Include a narrow band above the detected header baseline because the
    # first total on some invoices may be aligned with the QTY header.
    amount_tokens = [
        token for token in flat
        if token["y"] > header_bottom - 55
        and token["y"] < summary_y
        and token["x"] >= discount_total_boundary
        and _money(token["text"]) is not None
    ]

    descriptions = _merge_description_fragments(descriptions)
    quantities = _dedupe_numeric_tokens(quantities)
    amount_tokens = _dedupe_numeric_tokens(amount_tokens)

    if not descriptions:
        return []

    quantity_matches = _ordered_match(
        descriptions,
        quantities,
        field="quantity",
        max_distance=max_vertical_distance,
        skip_item_cost=28.0,
        skip_token_cost=14.0,
    )

    # Use both description and quantity positions as the amount-line anchor.
    for index, description in enumerate(descriptions):
        q_match = quantity_matches.get(index)
        if q_match:
            quantity = q_match[0]
            description["anchor"] = (description["y"] + quantity["y"]) / 2
        else:
            description["anchor"] = description["y"]

    # Amounts are read in the TOTAL column from top to bottom. The first total
    # can appear above the first description due to OCR box placement. When
    # there is one total token per reconstructed description, preserve the
    # invoice's reading order instead of using nearest-Y matching. This also
    # keeps explicit $0.00 rows as alignment anchors until after pairing.
    amount_matches: dict[int, tuple[dict[str, Any], float]] = {}
    ordered_descriptions = sorted(
        descriptions, key=lambda x: (x.get("anchor", x["y"]), x["x"])
    )
    ordered_amounts = sorted(amount_tokens, key=lambda x: (x["y"], x["x"]))
    if len(ordered_descriptions) == len(ordered_amounts):
        for index, (description, token) in enumerate(
            zip(ordered_descriptions, ordered_amounts)
        ):
            anchor = float(description.get("anchor", description["y"]))
            amount_matches[index] = (token, abs(anchor - float(token["y"])))
    else:
        amount_matches = _ordered_match(
            descriptions,
            amount_tokens,
            field="amount",
            max_distance=max_vertical_distance,
            skip_item_cost=27.0,
            skip_token_cost=14.0,
        )

    output: list[dict[str, Any]] = []
    for index, description in enumerate(descriptions):
        quantity_match = quantity_matches.get(index)
        amount_match = amount_matches.get(index)

        quantity_token = quantity_match[0] if quantity_match else None
        amount_token = amount_match[0] if amount_match else None
        amount_value = _money(amount_token["text"]) if amount_token else None

        # Remove only an explicitly detected TOTAL equal to exactly 0.00.
        # A missing amount remains null and is never treated as zero.
        if amount_value is not None and amount_value == Decimal("0.00"):
            continue

        quantity_distance = quantity_match[1] if quantity_match else None
        amount_distance = amount_match[1] if amount_match else None

        output.append({
            "service_date": None,
            "description": description["text"],
            "quantity": (
                _round_quantity_up(quantity_token["text"])
                if quantity_token else None
            ),
            "amount": f"{amount_value:.2f}" if amount_value is not None else None,
            "pet": None,
            "review_required": (
                quantity_token is None
                or amount_token is None
                or (quantity_distance is not None and quantity_distance > 40)
                or (amount_distance is not None and amount_distance > max_vertical_distance)
            ),
            "debug": {
                "description_row": description.get("row_number"),
                "merged_rows": description.get("merged_rows") or None,
                "quantity_row": quantity_token.get("row_number") if quantity_token else None,
                "amount_row": amount_token.get("row_number") if amount_token else None,
                "quantity_y_distance": (
                    round(quantity_distance, 2) if quantity_distance is not None else None
                ),
                "amount_y_distance": (
                    round(amount_distance, 2) if amount_distance is not None else None
                ),
                "quantity_same_row": bool(
                    quantity_token
                    and quantity_token["row_index"] == description["row_index"]
                ),
                "amount_same_row": bool(
                    amount_token
                    and amount_token["row_index"] == description["row_index"]
                ),
            },
        })

    return output


def process_file(
    input_file: Path = Path("output/reconstructed_rows.json"),
    output_file: Path = Path("output/sample3_line_items.json"),
) -> list[dict[str, Any]]:
    if not input_file.exists():
        raise FileNotFoundError(
            f"Input not found: {input_file}. Run row_reconstructor first."
        )

    pages = json.loads(input_file.read_text(encoding="utf-8"))
    results = []

    for page in pages:
        page_number = page.get("page_number")
        line_items = extract_line_items(page.get("rows", []))
        results.append({
            "page_number": page_number,
            "line_items": line_items,
            "line_item_count": len(line_items),
        })

        if line_items:
            print(f"Page {page_number}: extracted {len(line_items)} line items")
        else:
            print(f"Page {page_number}: skipped (no invoice table or no billable items)")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(results, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved extraction to: {output_file}")
    return results


if __name__ == "__main__":
    process_file()



