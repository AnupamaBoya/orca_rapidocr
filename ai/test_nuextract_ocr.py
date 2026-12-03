
import json
import re
from pathlib import Path

from ai.nuextract_client import NuExtractClient


INPUT_FILE = Path("output/reconstructed_rows.json")
OUTPUT_FILE = Path("output/nuextract_ocr_result.json")


def normalize_text(value):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def normalize_amount(value):
    if not value:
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
    except ValueError:
        return None


def validate_line_items_against_ocr(items, rows):

    accepted = []
    rejected = []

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
                "rejection_reason": (
                    "Missing description or valid amount"
                )
            })
            continue

        matched_row = None

        for row in rows:

            row_text = row["text"]
            normalized_row = normalize_text(row_text)

            # Exclude summaries and payment rows.
            excluded_terms = [
                "patient subtotal",
                "invoice total",
                "balance due",
                "previous balance",
                "less payment",
                "visa card"
            ]

            if any(
                term in row_text.lower()
                for term in excluded_terms
            ):
                continue

            # Require the complete description in the same row.
            if normalize_text(description) not in normalized_row:
                continue

            # Find monetary values in this OCR row.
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

            # Verify quantity when NuExtract supplied one.
            if quantity:
                normalized_quantity = normalize_text(quantity)

                if normalized_quantity not in normalized_row:
                    continue

            matched_row = row
            break

        if matched_row:

            accepted.append({
                **item,
                "source_row": matched_row["row_number"],
                "evidence": matched_row["text"],
                "human_review_required": True
            })

        else:

            rejected.append({
                **item,
                "rejection_reason": (
                    "Could not verify description, "
                    "quantity and amount in the same OCR row"
                )
            })

    return accepted, rejected


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    pages = json.loads(
        INPUT_FILE.read_text(encoding="utf-8")
    )

    if not pages:
        raise ValueError("No OCR pages found.")

    page = pages[0]

    rows = page["rows"]

    document_text = "\n".join(
        row["text"] for row in rows
    )

    print("Testing page:", page.get("page_number", 1))
    print("OCR characters:", len(document_text))

    template = {
        "clinic_name": "",
        "invoice_number": "",
        "invoice_date": "",
        "client_name": "",
        "client_id": "",
        "pet_name": "",
        "patient_id": "",
        "line_items": [
            {
                "service_date": "",
                "description": "",
                "quantity": "",
                "amount": ""
            }
        ]
    }

    client = NuExtractClient()

    result = client.extract(
        document_text,
        template
    )

    raw_items = result.get("line_items", [])

    accepted_items, rejected_items = (
        validate_line_items_against_ocr(
            raw_items,
            rows
        )
    )

    final_result = {
        "metadata": {
            key: value
            for key, value in result.items()
            if key != "line_items"
        },
        "line_items": accepted_items,
        "rejected_candidates": rejected_items,
        "human_review_required": True
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            final_result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nAccepted line items:")
    print(json.dumps(accepted_items, indent=4))

    print("\nRejected candidates:")
    print(json.dumps(rejected_items, indent=4))

    print("\nComplete result:")
    print(json.dumps(final_result, indent=4))

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

