
from pathlib import Path
from docling.document_converter import DocumentConverter


class PDFProcessor:
    def __init__(self):
        print("Initializing Docling PDF processor...")
        self.converter = DocumentConverter()

    def process_pdf(self, pdf_path):
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported currently.")

        print(f"Processing: {pdf_path.name}")

        result = self.converter.convert(str(pdf_path))
        document = result.document

        extracted_text = document.export_to_markdown()

        print("PDF processing completed.")
        print(f"Extracted characters: {len(extracted_text)}")

        return extracted_text


if __name__ == "__main__":
    processor = PDFProcessor()

    pdf_file = Path("input") / "sample.pdf"

    text = processor.process_pdf(pdf_file)

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "extracted_text.md"
    output_file.write_text(text, encoding="utf-8")

    print(f"Saved extracted text to: {output_file}")
