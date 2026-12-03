
import re
from typing import Any


# ---------------------------------------------------------
# 1. BUILD EVIDENCE INDEX
# ---------------------------------------------------------

def build_evidence_index(
    rows: list[dict],
    page_number: int
) -> dict:

    evidence_index = {}

    for row in rows:

        row_number = row.get("row_number", 0)

        for token_number, item in enumerate(
            row.get("items", []),
            start=1
        ):

            evidence_id = (
                f"P{page_number:03d}_"
                f"R{row_number:03d}_"
                f"T{token_number:03d}"
            )

            evidence_index[evidence_id] = {
                "evidence_id": evidence_id,
                "page_number": page_number,
                "row_number": row_number,
                "token_number": token_number,
                "text": item.get("text", "").strip(),

                "coordinates": {
                    "x_min": item.get("x_min"),
                    "y_min": item.get("y_min"),
                    "x_max": item.get("x_max"),
                    "y_max": item.get("y_max"),
                    "x_center": item.get("x_center"),
                    "y_center": item.get("y_center"),
                    "height": item.get("height"),
                },

                "confidence": item.get("confidence"),
            }

    return evidence_index


# ---------------------------------------------------------
# 2. FORMAT EVIDENCE FOR PROMPT
# ---------------------------------------------------------

def format_evidence_for_prompt(
    evidence_index: dict
) -> str:

    lines = []

    for evidence_id, evidence in evidence_index.items():

        lines.append(
            f"{evidence_id} | "
            f"TEXT: {evidence['text']}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------
# 3. RESOLVE EVIDENCE IDS
# ---------------------------------------------------------

def resolve_evidence_ids(
    evidence_ids: Any,
    evidence_index: dict
) -> dict:

    if isinstance(evidence_ids, str):
        evidence_ids = [evidence_ids]

    if not isinstance(evidence_ids, list):
        return {
            "matched": [],
            "invalid_ids": []
        }

    matched = []
    invalid_ids = []

    for evidence_id in evidence_ids:

        if not isinstance(evidence_id, str):
            invalid_ids.append(evidence_id)
            continue

        evidence_id = evidence_id.strip()

        if evidence_id in evidence_index:
            matched.append(evidence_index[evidence_id])
        else:
            invalid_ids.append(evidence_id)

    return {
        "matched": matched,
        "invalid_ids": invalid_ids
    }


def resolve_single_value(
    evidence_id: Any,
    evidence_index: dict
):

    result = resolve_evidence_ids(
        evidence_id,
        evidence_index
    )

    if result["invalid_ids"] or not result["matched"]:
        return None

    return result["matched"][0]


# ---------------------------------------------------------
# 4. TEXT NORMALIZATION
# ---------------------------------------------------------

def normalize_text(value: str) -> str:

    return re.sub(
        r"\s+",
        " ",
        str(value).strip().lower()
    )


# ---------------------------------------------------------
# 5. FIELD LABEL DETECTION
# ---------------------------------------------------------

FIELD_LABELS = {

    "invoice_number": [
        "invoice no",
        "invoice number",
        "invoice #",
        "inv no",
        "inv number",
        "bill no",
        "bill number",
        "receipt no",
        "receipt number",
        "document no",
    ],

    "invoice_date": [
        "invoice date",
        "date of invoice",
        "bill date",
        "receipt date",
        "document date",
    ],

    "service_date": [
        "service date",
        "date of service",
        "treatment date",
        "visit date",
        "procedure date",
    ],

    "client_name": [
        "client name",
        "customer name",
        "owner name",
        "bill to",
        "customer",
        "client",
        "owner",
    ],

    "client_id": [
        "client id",
        "customer id",
        "account number",
        "account no",
        "client number",
    ],

    "pet_name": [
        "pet name",
        "patient name",
        "animal name",
    ],

    "patient_id": [
        "patient id",
        "patient number",
        "pet id",
        "medical record no",
        "medical record number",
    ],

    "clinic_name": [
        "clinic name",
        "hospital name",
        "veterinary hospital",
    ],

    "description": [
        "description",
        "item description",
        "service description",
        "product description",
        "particulars",
        "procedure",
        "service",
    ],

    "quantity": [
        "quantity",
        "qty",
        "units",
        "count",
    ],

    "amount": [
        "amount",
        "price",
        "total",
        "line total",
        "net amount",
        "unit price",
        "charge",
        "cost",
    ],
}


def is_field_label(
    text: str,
    field_name: str
) -> bool:

    normalized = normalize_text(text)

    labels = FIELD_LABELS.get(field_name, [])

    for label in labels:

        if normalized == label:
            return True

        # Also reject label-only text with a trailing colon.
        if normalized.rstrip(":") == label:
            return True

    return False


# ---------------------------------------------------------
# 6. FIELD VALUE VALIDATION
# ---------------------------------------------------------

def looks_like_date(text: str) -> bool:

    text = text.strip()

    patterns = [
        r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b",
        r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b",
        r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
        r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}\b",
    ]

    return any(
        re.search(pattern, text)
        for pattern in patterns
    )


def looks_like_number(text: str) -> bool:

    text = text.strip()

    return bool(
        re.fullmatch(
            r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?",
            text
        )
    )


def looks_like_amount(text: str) -> bool:

    text = text.strip()

    # Remove common currency symbols and codes.
    cleaned = re.sub(
        r"(?i)\b(INR|USD|EUR|GBP|RS|RS\.)\b",
        "",
        text
    )

    cleaned = re.sub(
        r"[₹$€£,\s]",
        "",
        cleaned
    )

    return bool(
        re.fullmatch(
            r"[-+]?\d+(?:\.\d{1,4})?",
            cleaned
        )
    )


def looks_like_invoice_number(text: str) -> bool:

    text = text.strip()

    if not text:
        return False

    if is_field_label(text, "invoice_number"):
        return False

    # Invoice identifiers commonly contain digits.
    # Keep this broad to support different formats.
    if not re.search(r"\d", text):
        return False

    if len(text) > 80:
        return False

    # Reject values that are clearly dates or currency amounts.
    if looks_like_date(text):
        return False

    if looks_like_amount(text):
        return False

    return True


def looks_like_name(text: str) -> bool:

    text = text.strip()

    if not text or len(text) < 2:
        return False

    if looks_like_number(text):
        return False

    if is_field_label(text, "client_name"):
        return False

    if is_field_label(text, "pet_name"):
        return False

    if len(text) > 150:
        return False

    return bool(re.search(r"[A-Za-z]", text))


def looks_like_description(text: str) -> bool:

    text = text.strip()

    if not text or len(text) < 2:
        return False

    if looks_like_number(text):
        return False

    if looks_like_date(text):
        return False

    if looks_like_amount(text):
        return False

    if is_field_label(text, "description"):
        return False

    normalized = normalize_text(text)

    excluded = [
        "subtotal",
        "grand total",
        "invoice total",
        "total amount",
        "balance due",
        "amount due",
        "previous balance",
        "payment received",
        "total",
        "tax",
    ]

    if normalized in excluded:
        return False

    return bool(re.search(r"[A-Za-z]", text))


def is_valid_field_value(
    text: str,
    field_name: str
) -> bool:

    if not isinstance(text, str) or not text.strip():
        return False

    if is_field_label(text, field_name):
        return False

    if field_name in ("invoice_date", "service_date"):
        return looks_like_date(text)

    if field_name == "invoice_number":
        return looks_like_invoice_number(text)

    if field_name in (
        "client_name",
        "pet_name",
        "clinic_name",
    ):
        return looks_like_name(text)

    if field_name in ("client_id", "patient_id"):
        return (
            len(text.strip()) <= 80
            and bool(re.search(r"\d", text))
            and not looks_like_date(text)
        )

    if field_name == "quantity":
        return looks_like_number(text)

    if field_name == "amount":
        return looks_like_amount(text)

    if field_name == "description":
        return looks_like_description(text)

    # Unknown fields are not rejected by a guessed rule.
    return True


# ---------------------------------------------------------
# 7. FIELD-AWARE EVIDENCE VALIDATION
# ---------------------------------------------------------

def validate_field_evidence(
    evidence_ids: Any,
    evidence_index: dict,
    field_name: str
) -> dict:

    resolved = resolve_evidence_ids(
        evidence_ids,
        evidence_index
    )

    accepted = []
    rejected = []

    for evidence in resolved["matched"]:

        text = evidence.get("text", "")

        if is_valid_field_value(text, field_name):
            accepted.append(evidence)
        else:
            rejected.append({
                "evidence_id": evidence["evidence_id"],
                "text": text,
                "reason": (
                    f"Text is not a valid "
                    f"candidate for {field_name}"
                ),
            })

    return {
        "accepted": accepted,
        "rejected": rejected,
        "invalid_ids": resolved["invalid_ids"],
    }


# ---------------------------------------------------------
# 8. VALIDATE COMPLETE NUEXTRACT RESPONSE
# ---------------------------------------------------------

def validate_evidence_selection(
    result: dict,
    evidence_index: dict
) -> dict:

    if not isinstance(result, dict):
        result = {}

    metadata = result.get("metadata", {})
    line_items = result.get("line_items", [])

    if not isinstance(metadata, dict):
        metadata = {}

    if not isinstance(line_items, list):
        line_items = []

    validated = {
        "metadata": {},
        "line_items": [],
        "rejected_evidence": [],
    }

    metadata_fields = [
        "clinic_name",
        "invoice_number",
        "invoice_date",
        "client_name",
        "client_id",
        "pet_name",
        "patient_id",
    ]

    for field_name in metadata_fields:

        field_result = validate_field_evidence(
            metadata.get(field_name, []),
            evidence_index,
            field_name
        )

        validated["metadata"][field_name] = [
            item["evidence_id"]
            for item in field_result["accepted"]
        ]

        for item in field_result["rejected"]:
            item["field"] = field_name
            validated["rejected_evidence"].append(item)

    line_item_fields = [
        "service_date",
        "description",
        "quantity",
        "amount",
    ]

    for line_item in line_items:

        if not isinstance(line_item, dict):
            continue

        validated_item = {}

        for field_name in line_item_fields:

            field_result = validate_field_evidence(
                line_item.get(field_name, []),
                evidence_index,
                field_name
            )

            validated_item[field_name] = [
                item["evidence_id"]
                for item in field_result["accepted"]
            ]

            for item in field_result["rejected"]:
                item["field"] = field_name
                validated["rejected_evidence"].append(item)

        validated["line_items"].append(validated_item)

    return validated

