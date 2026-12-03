
import json
import time
from pathlib import Path

from extraction.ocr_processor import OCRProcessor
from extraction.row_reconstructor import reconstruct_rows

from ai.evidence_mapper import (
    build_evidence_index,
    format_evidence_for_prompt,
    resolve_evidence_ids,
    validate_evidence_selection,
)

from ai.nuextract_client import NuExtractClient
from extraction.metadata_extractor import extract_metadata


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path("input/sample.pdf")
OUTPUT_FILE = Path("output/evidence_test_result.json")


def print_json(title, data):
    print(f"\n{'=' * 20} {title} {'=' * 20}")
    print(json.dumps(data, indent=4, ensure_ascii=False))


def test_invoice():

    start_time = time.time()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Invoice not found: {INPUT_FILE}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # STEP 1: RUN RAPIDOCR ON REAL INVOICE
    # --------------------------------------------------

    print("\nSTEP 1: Running RapidOCR...")

    ocr_processor = OCRProcessor()

    ocr_result = ocr_processor.process_pdf(INPUT_FILE)

    pages = ocr_result.get("pages", [])

    if not pages:
        raise ValueError("No pages detected in invoice.")

    print("Total pages:", len(pages))

    # Load NuExtract only once.
    print("\nSTEP 2: Loading NuExtract...")

    client = NuExtractClient()

    all_results = []

    # --------------------------------------------------
    # STEP 3: PROCESS OCR PAGES
    # --------------------------------------------------

    for page in pages:

        page_number = page["page_number"]

        print(f"\nProcessing page {page_number}...")

        # Convert actual OCR words into structured rows.
        rows = reconstruct_rows(page["words"])

        if not rows:
            print("No rows detected. Skipping.")
            continue

        # Deterministic metadata extraction.
        metadata = extract_metadata(rows)

        print_json(
            "DETERMINISTIC METADATA",
            metadata
        )

        # --------------------------------------------------
        # STEP 4: BUILD EVIDENCE INDEX
        # --------------------------------------------------

        evidence_index = build_evidence_index(
            rows,
            page_number=page_number
        )

        evidence_text = format_evidence_for_prompt(
            evidence_index
        )

        print("\nAVAILABLE EVIDENCE:")
        print(evidence_text)

        # --------------------------------------------------
        # STEP 5: NUEXTRACT SELECTS EVIDENCE IDS
        # --------------------------------------------------

        print("\nRunning NuExtract evidence selection...")

        result = client.extract_evidence_ids(
            evidence_index
        )

        # Handle JSON string responses if returned.
        if isinstance(result, str):
            result = json.loads(result)

        if not isinstance(result, dict):
            raise TypeError(
                "NuExtract must return a dictionary."
            )

        print_json(
            "RAW NUEXTRACT RESPONSE",
            result
        )

        # --------------------------------------------------
        # STEP 6: VALIDATE SELECTED EVIDENCE
        # --------------------------------------------------

        validated_result = validate_evidence_selection(
            result,
            evidence_index
        )

        print_json(
            "VALIDATED EVIDENCE",
            validated_result
        )

        # --------------------------------------------------
        # STEP 7: RESOLVE INVOICE NUMBER EVIDENCE
        # --------------------------------------------------

        invoice_number_ids = (
            validated_result.get("metadata", {})
            .get("invoice_number", [])
        )

        resolved = resolve_evidence_ids(
            invoice_number_ids,
            evidence_index
        )

        print_json(
            "RESOLVED INVOICE NUMBER",
            resolved
        )

        all_results.append({
            "page_number": page_number,
            "deterministic_metadata": metadata,
            "evidence_index": evidence_index,
            "raw_selection": result,
            "validated_selection": validated_result,
            "resolved_invoice_number": resolved
        })

    # --------------------------------------------------
    # STEP 8: SAVE RESULTS
    # --------------------------------------------------

    final_output = {
        "input_file": str(INPUT_FILE),
        "total_pages": len(pages),
        "processed_pages": len(all_results),
        "results": all_results,
        "processing_time_seconds": round(
            time.time() - start_time, 2
        )
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            final_output,
            f,
            indent=4,
            ensure_ascii=False
        )

    print_json("FINAL TEST SUMMARY", {
        "processed_pages": len(all_results),
        "processing_time_seconds": final_output[
            "processing_time_seconds"
        ],
        "output_file": str(OUTPUT_FILE)
    })


if __name__ == "__main__":
    test_invoice()
