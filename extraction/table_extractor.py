
from pathlib import Path
import json
import time
import pymupdf


class TableExtractor:

    def extract_layout(self, pdf_path):

        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"File not found: {pdf_path}")

        start = time.time()
        document = pymupdf.open(pdf_path)

        result = {
            "file": pdf_path.name,
            "pages": []
        }

        for page_number, page in enumerate(document, start=1):

            words = page.get_text("words")

            page_data = {
                "page_number": page_number,
                "width": page.rect.width,
                "height": page.rect.height,
                "words": []
            }

            for word in words:

                x0, y0, x1, y1, text, block, line, word_no = word

                page_data["words"].append({
                    "text": text,
                    "x0": round(x0, 2),
                    "y0": round(y0, 2),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "block": block,
                    "line": line,
                    "word_number": word_no
                })

            result["pages"].append(page_data)

        document.close()

        elapsed = round(time.time() - start, 2)

        result["processing_time_seconds"] = elapsed

        return result


if __name__ == "__main__":

    extractor = TableExtractor()

    pdf_path = Path("input") / "sample.pdf"

    print("Starting PyMuPDF layout extraction...")

    data = extractor.extract_layout(pdf_path)

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "pymupdf_layout.json"

    output_file.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nExtraction completed!")
    print("Pages:", len(data["pages"]))
    print("Words:", sum(len(p["words"]) for p in data["pages"]))
    print("Processing time:", data["processing_time_seconds"], "seconds")
    print("Saved:", output_file)
