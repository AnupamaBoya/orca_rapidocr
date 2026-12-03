import json
import time
from pathlib import Path

from extraction.ocr_processor import OCRProcessor
from extraction.row_reconstructor import reconstruct_rows

from ai.nuextract_client import NuExtractClient
from ai.evidence_validator import validate_line_items_against_ocr

from validation.invoice_validator import validate_invoice


INPUT_FILE = Path("input/sample.pdf")
OUTPUT_FILE = Path("output/final_extraction.json")


TEMPLATE = {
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


def process_invoice():

    start_time = time.time()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    print("\n========== INVOICE PROCESSING ==========")

    # 1. OCR
    print("\nSTEP 1: Running RapidOCR...")

    ocr_processor = OCRProcessor()

    ocr_result = ocr_processor.process_pdf(INPUT_FILE)

    # 2. Initialize NuExtract once.
    print("\nSTEP 2: Loading NuExtract...")

    nuextract = NuExtractClient()

    invoices = []

    # 3. Process each page individually for this initial test.
    for page in ocr_result["pages"]:

        page_number = page["page_number"]

        print(f"\nProcessing page {page_number}...")

        # Reconstruct OCR rows.
        rows = reconstruct_rows(page["words"])

        document_text = "\n".join(
            row["text"] for row in rows
        )
        print("\n========== OCR DEBUG ==========")
        print("Page number:", page_number)
        print("OCR words:", len(page["words"]))
        print("Reconstructed rows:", len(rows))
        print("OCR text characters:", len(document_text))

        print("\nOCR TEXT:")
        print(document_text[:5000])

        print("\n========== END OCR DEBUG ==========")

        if not document_text.strip():
            print("No OCR text detected. Skipping page.")
            continue

        # 4. NuExtract.
        print("Running NuExtract...")

        extracted = nuextract.extract(
            document_text,
            TEMPLATE
        )
        print("\n========== NEXTRACT DEBUG ==========")
        print(json.dumps(
            extracted,
            indent=4,
            ensure_ascii=False
        ))
        print("========== END NEXTRACT DEBUG ==========")

        # 5. Evidence validation.
        print("Validating line-item evidence...")

        raw_items = extracted.get("line_items", [])

        accepted_items, rejected_items = (
            validate_line_items_against_ocr(
                raw_items,
                rows
            )
        )

        # 6. Prepare internal invoice result.
        metadata = {
            key: extracted.get(key) or None
            for key in [
                "clinic_name",
                "invoice_number",
                "invoice_date",
                "client_name",
                "client_id",
                "pet_name",
                "patient_id"
            ]
        }

        line_items = []

        for item in accepted_items:

            line_items.append({
                "service_date": item.get("service_date") or None,
                "description": item.get("description"),
                "quantity": item.get("quantity") or None,
                "amount": item.get("amount"),
                "source_row": item.get("source_row"),
                "evidence": item.get("evidence"),
                "human_review_required": True
            })

        invoice = {
            "page_number": page_number,
            "metadata": metadata,
            "line_items": line_items,
            "rejected_candidates": rejected_items
        }

        # 7. Structural validation.
        validation_input = {
            "metadata": metadata,
            "line_items": line_items
        }

        validation_result = validate_invoice(
            validation_input
        )

        # Human review remains mandatory at this stage.
        validation_result["human_review_required"] = True

        invoice["validation"] = validation_result

        invoices.append(invoice)

        print(
            f"Page {page_number}: "
            f"{len(line_items)} accepted candidate(s), "
            f"{len(rejected_items)} rejected candidate(s)"
        )

    # 8. Save results.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            invoices,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    elapsed = round(time.time() - start_time, 2)

    print("\n========== PROCESSING COMPLETED ==========")
    print("Pages processed:", len(invoices))
    print("Processing time:", elapsed, "seconds")
    print("Output:", OUTPUT_FILE)

    print("\nFINAL RESULT:")

    print(
        json.dumps(
            invoices,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    process_invoice()

