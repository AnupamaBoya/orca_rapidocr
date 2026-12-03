
from decimal import Decimal, InvalidOperation


REQUIRED_METADATA = [
    "clinic_name",
    "invoice_number",
    "invoice_date",
    "client_name",
]


def validate_invoice(invoice):
    errors = []
    warnings = []

    metadata = invoice.get("metadata", {}) or {}
    line_items = invoice.get("line_items", []) or []
    pets = metadata.get("pets") or []

    # A single pet can use pet_name; multiple pets use the pets array.
    if not metadata.get("pet_name") and not pets:
        errors.append("Missing metadata: pet_name or pets")

    for field in REQUIRED_METADATA:
        if not metadata.get(field):
            errors.append(f"Missing metadata: {field}")

    if not line_items:
        errors.append("No line items extracted.")

    normalized_pets = {str(p).strip().casefold() for p in pets if str(p).strip()}
    item_pets = {
        str(item.get("pet")).strip().casefold()
        for item in line_items
        if item.get("pet") and str(item.get("pet")).strip()
    }

    # When line items have explicit patient values, compare them with invoice metadata.
    if item_pets and normalized_pets:
        unexpected = sorted(item_pets - normalized_pets)
        if unexpected:
            warnings.append(
                "Line-item pet values are missing from invoice metadata: "
                + ", ".join(unexpected)
            )

    for index, item in enumerate(line_items, start=1):
        for field in ["description", "quantity", "amount"]:
            if item.get(field) is None or str(item.get(field)).strip() == "":
                errors.append(f"Line item {index}: Missing {field}")

        try:
            quantity = Decimal(str(item["quantity"]))
            if quantity <= 0:
                errors.append(f"Line item {index}: Invalid quantity")
        except (InvalidOperation, TypeError, KeyError):
            errors.append(f"Line item {index}: Invalid quantity format")

        try:
            amount = Decimal(str(item["amount"]))
            if amount < 0:
                errors.append(f"Line item {index}: Negative amount")
        except (InvalidOperation, TypeError, KeyError):
            errors.append(f"Line item {index}: Invalid amount format")

        if not item.get("service_date"):
            warnings.append(f"Line item {index}: Service date requires review")

        if item.get("review_required"):
            warnings.append(f"Line item {index}: Extraction requires review")

        if not item.get("pet") and len(normalized_pets) > 1:
            warnings.append(
                f"Line item {index}: Pet association is missing in a multi-pet invoice"
            )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "human_review_required": bool(errors or warnings),
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    input_file = Path("output/final_extraction.json")
    data = json.loads(input_file.read_text(encoding="utf-8"))
    for index, invoice in enumerate(data, start=1):
        print(f"\nInvoice {index}")
        print(json.dumps(validate_invoice(invoice), indent=4))
