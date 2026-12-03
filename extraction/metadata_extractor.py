"""Generic invoice metadata extraction from reconstructed OCR rows.

Uses semantic label cues plus nearby row/column geometry. It does not contain
vendor-specific names or fixed page coordinates. OCR cannot infer a pet's name
from a photo alone; the name must also appear as readable text nearby.
"""

from pathlib import Path
import json
import re

INPUT_FILE = Path("output/reconstructed_rows.json")
OUTPUT_FILE = Path("output/invoice_metadata.json")

DATE_RE = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b")
INVOICE_NUMBER_RE = re.compile(r"\b\d{4,12}\b")

# Labels are intentionally generic and support common OCR punctuation/brackets.
PET_LABEL_RE = re.compile(
    r"^(?:(?:pet|patient|animal)\s*(?:name)?|(?:ordered\s+)?for)"
    r"(?:\s*\(?\s*#?\s*[A-Z0-9-]{1,20}\s*\)?)?\s*[:#-]?\s*$",
    re.IGNORECASE,
)

LABEL_RE = re.compile(
    r"^(?:BILL\s*TO|INVOICE(?:\s*(?:DATE|NO\.?|NUMBER|#))?|"
    r"PATIENT(?:\s*(?:NAME|ID))?|PET(?:\s*NAME)?|ANIMAL(?:\s*NAME)?|"
    r"ORDERED\s+FOR|FOR|CLINICAL\s*#|CLIENT\s*ID|DATE|QTY|DESCRIPTION|"
    r"TOTAL|DISC\.?(?:\(\$\))?)\s*:?$", re.IGNORECASE
)


def _text(item):
    return str(item.get("text", "")).strip()


def _x(item):
    try:
        return float(item.get("x_center", item.get("x_min", 0)) or 0)
    except (TypeError, ValueError):
        return 0.0


def _rows_sorted(rows):
    normalized = []
    for row in rows or []:
        items = [i for i in row.get("items", []) if _text(i)]
        items.sort(key=_x)
        normalized.append((row, items))
    return normalized


def _inline_value(text, label_pattern):
    match = re.search(label_pattern + r"\s*: ?\s*(.+)$", text, re.IGNORECASE)
    if match:
        value = match.group(1).strip(" :#-()")
        return value or None
    return None


def _find_label(items, pattern):
    for idx, item in enumerate(items):
        raw = _text(item)
        value = _inline_value(raw, pattern)
        if value:
            return value, idx, item
        if re.fullmatch(pattern + r"\s*:?", raw, re.IGNORECASE):
            return None, idx, item
    return None, None, None


def _clean_name(value):
    value = re.sub(r"\s+", " ", str(value or "")).strip(" :|,-")
    return value or None


def _is_name_candidate(value):
    value = _clean_name(value)
    if not value or len(value) > 60 or DATE_RE.search(value):
        return False
    if re.search(r"\d{3,}|@|\b(?:invoice|clinical|date|phone|fax|email|street|road|lane|drive|avenue|zip|bill\s*to)\b", value, re.I):
        return False
    if not re.search(r"[A-Za-z]", value):
        return False
    # Names may include spaces, apostrophes, periods, hyphens and accented letters.
    return bool(re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ .'-]*", value))


def _extract_pet_name(ordered):
    """Find a pet/animal/patient name beside, above, or below a label."""
    for row_idx, (_, items) in enumerate(ordered):
        for label_idx, label_item in enumerate(items):
            label_text = _text(label_item)
            inline = None
            # Inline forms: 'Pet: Bella', 'Patient Name ( #12 ): Bella'.
            for pattern in (
                r"(?:PET|PATIENT|ANIMAL)\s*(?:NAME)?(?:\s*\(?\s*#?\s*[A-Z0-9-]{1,20}\s*\)?)?",
                r"(?:ORDERED\s+)?FOR",
            ):
                inline = _inline_value(label_text, pattern)
                if inline and _is_name_candidate(inline):
                    return _clean_name(inline)

            if not PET_LABEL_RE.fullmatch(label_text):
                continue

            # Nearby tokens across same/adjacent rows. Restrict distance and
            # prefer same-row / closest horizontal alignment to avoid dates,
            # client addresses and unrelated invoice-header values.
            candidates = []
            for other_row_idx in range(max(0, row_idx - 1), min(len(ordered), row_idx + 3)):
                _, other_items = ordered[other_row_idx]
                for item in other_items:
                    if other_row_idx == row_idx and item is label_item:
                        continue
                    value = _clean_name(_text(item))
                    if not _is_name_candidate(value) or LABEL_RE.fullmatch(value):
                        continue
                    if re.search(r"\b(?:hospital|clinic|veterinary|medical|invoice|date|clinical|bill\s*to|phone|fax|email)\b", value, re.I):
                        continue
                    row_distance = abs(other_row_idx - row_idx)
                    x_distance = abs(_x(item) - _x(label_item))
                    candidates.append((row_distance, x_distance, item))
            if candidates:
                candidates.sort(key=lambda x: (x[0], x[1]))
                return _clean_name(_text(candidates[0][2]))
    return None



def _extract_table_patient_names(rows):
    """Read unique patient names from a clearly detected Patient/Pet column."""
    normalized_rows = _rows_sorted(rows)
    for row_index, (_, header_items) in enumerate(normalized_rows):
        labels = {_norm_label(_text(item)) for item in header_items}
        if not (labels & {"patient", "pet", "animal"}):
            continue

        patient_header = next(
            item for item in header_items
            if _norm_label(_text(item)) in {"patient", "pet", "animal"}
        )
        patient_x = _x(patient_header)

        # Find the next column header to establish the patient-column boundary.
        known_headers = {
            "provider", "staff member", "description", "date", "qty",
            "quantity", "subtotal", "tax", "total", "amount", "price",
            "code"
        }
        right_headers = [
            _x(item) for item in header_items
            if _norm_label(_text(item)) in known_headers and _x(item) > patient_x
        ]
        right = min(right_headers) if right_headers else float("inf")
        left_headers = [
            _x(item) for item in header_items
            if _norm_label(_text(item)) in known_headers and _x(item) < patient_x
        ]
        left = max(left_headers) if left_headers else float("-inf")
        left_bound = (left + patient_x) / 2 if left != float("-inf") else float("-inf")
        right_bound = (patient_x + right) / 2 if right != float("inf") else float("inf")

        names = []
        for _, row_items in normalized_rows[row_index + 1:]:
            row_text = " ".join(_text(item) for item in row_items)
            if re.search(
                r"\b(?:subtotal|invoice\s+total|total\s+paid|amount\s+due|"
                r"amount\s+remaining|balance\s+due|paid\s+in\s+transaction)\b",
                row_text, re.I
            ):
                break

            candidates = [
                item for item in row_items
                if left_bound <= _x(item) < right_bound
                and _is_name_candidate(_text(item))
                and not re.search(
                    r"\b(?:hospital|clinic|veterinary|medical|invoice|patient|"
                    r"provider|description|subtotal|total|tax|date)\b",
                    _text(item), re.I
                )
            ]
            if candidates:
                value = _clean_name(" ".join(_text(item) for item in candidates))
                if value and value.casefold() not in {name.casefold() for name in names}:
                    names.append(value)

        if names:
            return names
    return []


def _norm_label(value):
    return re.sub(r"[^a-z0-9 ]", "", str(value).casefold()).strip()

def _extract_metadata_legacy(rows):
    metadata = {
        "clinic_name": None,
        "invoice_number": None,
        "invoice_date": None,
        "client_name": None,
        "client_id": None,
        "pet_name": None,
        "pets": [],
        "patient_id": None,
    }
    ordered = _rows_sorted(rows)

    # Broad organization descriptors, including common spelling variants.
    # Search only the document header to reduce accidental matches in services.
    clinic_cue = re.compile(
        r"\b(?:hospital|hospitals|clinic|clinics|veterinary|vet|vets|"
        r"speciali[sz](?:ed|ation|e|ing)|specialist|specialists|specialty|speciality|"
        r"emergency|animal\s+care|animal\s+health(?:\s+center|\s+centre)?|"
        r"pet\s+clinic|pet\s+hospital|pet\s+care|care\s+vet|"
        r"medical\s+center|medical\s+centre|health\s+center|health\s+centre|"
        r"veterinary\s+wellness|animal\s+clinic|animal\s+hospital)\b",
        re.IGNORECASE,
    )
    for _, items in ordered[:20]:
        row_text = " ".join(_text(i) for i in items)
        # Stop at invoice/customer/table content: later service descriptions may
        # legitimately contain words such as emergency, vet or clinic.
        if re.search(r"\b(?:INVOICE|BILL\s*TO|DESCRIPTION|QTY)\b", row_text, re.I):
            break
        texts = [_clean_name(_text(i)) for i in items]
        # Prefer a complete OCR text region; if the name is split into several
        # regions on the same row, consider their joined text as a fallback.
        candidates = [t for t in texts if t]
        joined = _clean_name(" ".join(t for t in texts if t))
        if joined:
            candidates.append(joined)
        for value in candidates:
            if (len(value) <= 160 and clinic_cue.search(value)
                    and not re.search(r"\b(?:phone|fax|email|www|@)\b", value, re.I)
                    and not DATE_RE.search(value)):
                metadata["clinic_name"] = value
                break
        if metadata["clinic_name"]:
            break

    # Some documents expose only an uppercase logo/brand mark in OCR.
    if metadata["clinic_name"] is None:
        for _, items in ordered[:8]:
            for item in items:
                value = _clean_name(_text(item))
                if value and re.fullmatch(r"[A-Z][A-Z0-9&.-]{1,11}", value):
                    if value not in {"INVOICE", "PATIENT", "CLINICAL", "BILL", "TOTAL", "QTY"}:
                        metadata["clinic_name"] = value
                        break
            if metadata["clinic_name"]:
                break

    for row_index, (_, items) in enumerate(ordered):
        row_text = " | ".join(_text(i) for i in items)

        # Client name is usually directly below BILL TO in the same left block.
        if metadata["client_name"] is None:
            inline, bill_idx, bill_item = _find_label(items, r"BILL\s*TO")
            if inline and _is_name_candidate(inline):
                metadata["client_name"] = _clean_name(inline)
            elif bill_idx is not None:
                bill_x = _x(bill_item)
                page_max_x = max((_x(i) for _, ri in ordered for i in ri), default=1.0)
                max_left_x = bill_x + (0.25 * page_max_x)
                for _, next_items in ordered[row_index + 1:row_index + 4]:
                    candidates = [i for i in next_items
                                  if _x(i) <= max_left_x
                                  and abs(_x(i) - bill_x) <= max(220.0, 0.18 * page_max_x)
                                  and _is_name_candidate(_text(i))]
                    if candidates:
                        candidate = min(candidates, key=lambda i: abs(_x(i) - bill_x))
                        metadata["client_name"] = _clean_name(_text(candidate))
                        break

        if metadata["client_name"] is None and row_index < 20:
            # Some invoices omit BILL TO/CLIENT labels. Prefer an explicit
            # person-like name in the header, not an address, clinic or pet.
            for item in items:
                value = _clean_name(_text(item))
                if not _is_name_candidate(value):
                    continue
                if re.search(r"\b(?:hospital|clinic|veterinary|animal|medical|invoice|date|customer|phone|email)\b", value, re.I):
                    continue
                if re.search(r"\d", value) and not re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ .,'&'-]+(?:\s*\\(#?\d+\\))?", value):
                    continue
                # Accept comma-form names and names in the same header row as
                # an organization; defer ordinary ambiguous text.
                if "," in value or (row_index < 5 and len(value.split()) >= 2):
                    metadata["client_name"] = value
                    break

        if metadata["invoice_number"] is None:
            inline, label_idx, label_item = _find_label(
                items, r"INVOICE\s*(?:#|NO\\.?|NUMBER)"
            )
            if inline:
                metadata["invoice_number"] = inline
            elif label_idx is not None:
                numeric = [
                    i for i in items
                    if INVOICE_NUMBER_RE.fullmatch(_text(i))
                ]
                if numeric:
                    metadata["invoice_number"] = _text(
                        min(numeric, key=lambda i: abs(_x(i) - _x(label_item)))
                    )
            else:
                # Handle a separate INVOICE heading followed by a number.
                heading = next(
                    (i for i in items if re.fullmatch(r"INVOICE\s*: ?", _text(i), re.I)
                     or re.fullmatch(r"INVOICE", _text(i), re.I)),
                    None
                )
                if heading is not None:
                    numeric = [i for i in items if INVOICE_NUMBER_RE.fullmatch(_text(i))]
                    if numeric:
                        metadata["invoice_number"] = _text(
                            min(numeric, key=lambda i: abs(_x(i) - _x(heading)))
                        )

        if metadata["invoice_date"] is None:
            date_matches = [DATE_RE.search(_text(i)).group(0) for i in items if DATE_RE.search(_text(i))]
            if date_matches and re.search(r"\b(INVOICE\s*DATE|DATE)\b", row_text, re.I):
                metadata["invoice_date"] = date_matches[0]

        if metadata["patient_id"] is None and re.search(r"\bPATIENT\s*ID\b", row_text, re.I):
            for item in items:
                value = _text(item)
                if re.fullmatch(r"[A-Z0-9-]{3,20}", value, re.I) and not INVOICE_NUMBER_RE.fullmatch(value):
                    metadata["patient_id"] = value
                    break

        if metadata["client_id"] is None and re.search(r"\bCLIENT\s*ID\b", row_text, re.I):
            for item in items:
                value = _text(item)
                if re.fullmatch(r"[A-Z0-9-]{3,20}", value, re.I):
                    metadata["client_id"] = value
                    break

    table_pets = _extract_table_patient_names(rows)
    if table_pets:
        metadata["pets"] = table_pets
        metadata["pet_name"] = table_pets[0] if len(table_pets) == 1 else None
    else:
        candidate = _extract_pet_name(ordered)
        # A clinic descriptor/logo fragment is never a valid pet name.
        if candidate and re.search(
            r"\b(?:hospital|clinic|veterinary|medical|animal\s+hospital)\b",
            candidate, re.I
        ):
            candidate = None
        if candidate and re.search(
            r"\\b(?:hospital|clinic|veterinary|medical|animal|provider|"
            r"invoice|customer|client)\\b",
            candidate, re.I
        ):
            candidate = None
        metadata["pet_name"] = candidate
        metadata["pets"] = [candidate] if candidate else []
    return metadata



def extract_metadata(rows):
    """Extract generic invoice metadata with nearby label/value relationships."""
    metadata = _extract_metadata_legacy(rows)
    ordered = _rows_sorted(rows)

    # Explicit label/value pairs may be split into adjacent OCR regions or rows.
    for row_index, (_, items) in enumerate(ordered):
        texts = [_text(item) for item in items]
        row_text = " ".join(texts)

        if metadata.get("invoice_number") is None:
            for idx, value in enumerate(texts):
                if re.fullmatch(r"(?:invoice\s*)?(?:number|no\.?|#)", value, re.I):
                    candidates = texts[idx + 1:] + (
                        [_text(i) for _, nxt in ordered[row_index + 1:row_index + 2] for i in nxt]
                    )
                    number = next(
                        (re.sub(r"[^A-Za-z0-9/-]", "", c) for c in candidates
                         if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/-]{3,24}", c.strip())),
                        None
                    )
                    if number:
                        metadata["invoice_number"] = number
                        break

        if metadata.get("invoice_date") is None and re.search(r"\bdate\b", row_text, re.I):
            # Prefer the value after the DATE label; retain the full human-readable timestamp.
            for idx, value in enumerate(texts):
                if re.fullmatch(r"(?:invoice\s*)?date", value, re.I):
                    candidates = texts[idx + 1:] + (
                        [_text(i) for _, nxt in ordered[row_index + 1:row_index + 2] for i in nxt]
                    )
                    date_value = next(
                        (c.strip() for c in candidates
                         if DATE_RE.search(c) or re.search(
                             r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
                             c, re.I)),
                        None
                    )
                    if date_value:
                        metadata["invoice_date"] = date_value
                        break

        # PAYMENT METHOD is a label, never the customer's name. The value is
        # commonly printed on the next visual row in receipt-style documents.
        if metadata.get("client_name") in (None, "PAYMENT METHOD"):
            if re.search(r"\bpayment\s+method\b", row_text, re.I):
                for _, next_items in ordered[row_index + 1:row_index + 3]:
                    candidate_text = " ".join(_text(i) for i in next_items)
                    candidate_text = _clean_name(candidate_text)
                    if _is_name_candidate(candidate_text) and not re.search(
                        r"\b(?:visa|mastercard|amex|discover|card|ending|expires|cash|credit|debit)\b",
                        candidate_text, re.I
                    ):
                        metadata["client_name"] = candidate_text
                        break

    if metadata.get("client_name") == "PAYMENT METHOD":
        metadata["client_name"] = None
    return metadata


def _pet_name_from_text(text):
    """Extract a readable name from Pet/Patient/Animal/For/Ordered for text."""
    text = re.sub(r"\s*[·•]\s*(?:complete|fulfilled|pending).*?$", "", str(text), flags=re.I).strip()
    patterns = (
        r"(?:ordered\s+for|pet\s+name|patient\s+name|animal\s+name|pet|patient|animal)\s*[:#-]?\s*(?:\(\s*#?[A-Z0-9-]+\s*\)\s*)?(.+)$",
        r"^(.+?)\s+(?:pet|patient|animal)\s*(?:name)?$",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            candidate = _clean_name(match.group(1).strip(" :#-()"))
            if _is_name_candidate(candidate) and not re.search(r"\b(?:complete|fulfilled|pending)\b", candidate, re.I):
                return candidate
    return None


def extract_pet_context(rows, line_items=None):
    """Return unique invoice pets and attach Ordered-for/label names to items.

    Matching is based on reconstructed row order and each line item's
    description_row evidence. If the association is ambiguous, pet remains null.
    """
    line_items = line_items or []
    row_records = []
    for idx, row in enumerate(rows or []):
        row_no = row.get("row_number", idx + 1)
        texts = [_text(item) for item in row.get("items", []) if _text(item)]
        row_records.append((row_no, idx, texts, " | ".join(texts)))

    pets = []
    for _, _, _, row_text in row_records:
        # Ordered-for rows are especially useful because they occur beside
        # product lines in multi-pet receipts.
        name = _pet_name_from_text(row_text)
        if name and name.casefold() not in {p.casefold() for p in pets}:
            pets.append(name)

    # Also include standalone pet labels from the invoice header.
    if not pets:
        fallback = _extract_pet_name(_rows_sorted(rows))
        if fallback:
            pets.append(fallback)

    item_rows = []
    for item in line_items:
        debug = item.get("debug") or {}
        row_no = debug.get("description_row")
        if row_no is not None:
            item_rows.append((item, row_no))
        item.setdefault("pet", None)

    # Assign each explicit 'Ordered for X' event to the closest preceding
    # extracted line item. Detail/continuation rows are naturally skipped.
    for row_no, row_idx, _, row_text in row_records:
        name = _pet_name_from_text(row_text)
        if not name or not re.search(r"\bordered\s+for\b", row_text, re.I):
            continue
        prior = [pair for pair in item_rows if pair[1] <= row_no]
        if not prior:
            continue
        # Require a nearby line item; do not associate across distant sections.
        target, target_row = max(prior, key=lambda pair: pair[1])
        if row_no - target_row <= 5:
            target["pet"] = name

    # For explicit Pet/Patient/Animal labels, use the header-level name only
    # when there is exactly one unique pet and no item-specific assignment.
    assigned = {item.get("pet", "").casefold() for item, _ in item_rows if item.get("pet")}
    if len(pets) == 1:
        for item, _ in item_rows:
            if item.get("pet") is None:
                item["pet"] = pets[0]
    return {"pets": pets, "pet_name": pets[0] if len(pets) == 1 else None}


if __name__ == "__main__":
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    all_metadata = [extract_metadata(page.get("rows", [])) for page in data]
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(all_metadata, indent=4, ensure_ascii=False), encoding="utf-8")
    print("\nMetadata extraction completed!")
    print(json.dumps(all_metadata, indent=4, ensure_ascii=False))
    print(f"\nSaved to: {OUTPUT_FILE}")























