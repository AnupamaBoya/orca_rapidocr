
import re


def normalize_text(value):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def normalize_amount(value):
    if value is None:
        return None

    cleaned = (
        str(value)
        .replace("$", "")
        .replace(",", "")
        .replace("(", "-")
        .replace(")", "")
        .strip()
    )

    try:
        return f"{float(cleaned):.2f}"
    except (ValueError, TypeError):
        return None


def validate_line_items_against_ocr(items, rows):

    accepted = []
    rejected = []

    excluded_terms = [
        "patient subtotal",
        "subtotal",
        "invoice total",
        "balance due",
        "previous balance",
        "less payment",
        "visa card"
    ]

    for item in items:

        description = str(
            item.get("description", "")
        ).strip()

        quantity = str(
            item.get("quantity", "")
        ).strip()

        amount = normalize_amount(
            item.get("amount")
        )

        if not description or amount is None:
            rejected.append({
                **item,
                "rejection_reason":
                    "Missing description or valid amount"
            })
            continue

        matched_row = None

        for row in rows:

            row_text = row.get("text", "")
            normalized_row = normalize_text(row_text)

            if any(
                term in row_text.lower()
                for term in excluded_terms
            ):
                continue

            if normalize_text(description) not in normalized_row:
                continue

            row_amounts = re.findall(
                r"\$?\s*\(?-?\d[\d,]*\.\d{2}\)?",
                row_text
            )

            normalized_amounts = [
                normalize_amount(value)
                for value in row_amounts
            ]

            if amount not in normalized_amounts:
                continue

            if quantity:
                if normalize_text(quantity) not in normalized_row:
                    continue

            matched_row = row
            break

        if matched_row:

            accepted.append({
                **item,
                "amount": amount,
                "source_row": matched_row.get("row_number"),
                "evidence": matched_row["text"],
                "human_review_required": True
            })

        else:

            rejected.append({
                **item,
                "rejection_reason":
                    "Could not verify description, quantity "
                    "and amount in the same OCR row"
            })

    return accepted, rejected
