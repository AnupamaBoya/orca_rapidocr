from pathlib import Path
import time
import json
import re

import pymupdf
import numpy as np
from paddleocr import DocImgOrientationClassification
from rapidocr import RapidOCR


# General English vocabulary plus common invoice/document terminology.
# These are used only to compare OCR readability between opposite rotations;
# they are not used to extract or hardcode invoice fields.
ENGLISH_WORDS = set("""
a about account address after all amount an and animal any approved are as at
balance be billed by care card charge charges client clinic code consultation
credit customer date days description discount doctor due each email estimate
fee for from has have hospital id in included information insurance invoice is
item its less line medical medicine medication name net new no number of of
old on or order paid patient payment phone pet price previous product quantity
qty receipt received record refund remaining remittance request service ship
shipping statement street subtotal tax telephone thank the this time total
transaction treatment unit visit veterinarian veterinary weight with
""".split())

INVOICE_TERMS = {
    "invoice", "amount", "total", "subtotal", "balance", "payment",
    "description", "quantity", "qty", "price", "date", "patient",
    "client", "receipt", "tax", "discount", "service", "treatment",
    "clinic", "hospital", "veterinary", "account"
}


class OCRProcessor:

    def __init__(self, orientation_confidence_threshold=0.80):
        """
        Initialize both models once. PaddleOCR is used only for page
        orientation classification; RapidOCR performs all text recognition.
        """
        print("Initializing PaddleOCR orientation classifier (CPU)...")
        self.orientation_model = DocImgOrientationClassification(
            model_name="PP-LCNet_x1_0_doc_ori"
        )

        print("Initializing RapidOCR (CPU)...")
        self.engine = RapidOCR()

        self.orientation_confidence_threshold = float(
            orientation_confidence_threshold
        )
        self.last_orientation_info = {}

    # --------------------------------------------------
    # IMAGE ROTATION
    # --------------------------------------------------

    def rotate_image(self, image, degrees):
        if degrees == 0:
            return image
        if degrees == 90:
            return np.rot90(image, k=3).copy()
        if degrees == 180:
            return np.rot90(image, k=2).copy()
        if degrees == 270:
            return np.rot90(image, k=1).copy()
        raise ValueError("Rotation must be 0, 90, 180, or 270 degrees.")

    # --------------------------------------------------
    # RAPIDOCR
    # --------------------------------------------------

    def run_ocr(self, image):
        result = self.engine(image)

        if hasattr(result, "txts"):
            texts = result.txts if result.txts is not None else []
            boxes = result.boxes if result.boxes is not None else []
            scores = result.scores if result.scores is not None else []

        elif isinstance(result, tuple):
            raw = result[0] if result else None
            texts, boxes, scores = [], [], []
            if raw is not None:
                for item in raw:
                    boxes.append(item[0])
                    texts.append(item[1])
                    scores.append(item[2])
        else:
            texts, boxes, scores = [], [], []

        words = []
        for i, detected_text in enumerate(texts):
            confidence = None
            box = None

            if i < len(scores) and scores[i] is not None:
                try:
                    confidence = float(scores[i])
                except (TypeError, ValueError):
                    pass

            if i < len(boxes) and boxes[i] is not None:
                try:
                    box = np.asarray(boxes[i], dtype=float).tolist()
                except (TypeError, ValueError):
                    pass

            words.append({
                "text": str(detected_text),
                "confidence": confidence,
                "box": box
            })

        return words

    # --------------------------------------------------
    # ORIENTATION FEATURES
    # --------------------------------------------------

    @staticmethod
    def _box_dimensions(box):
        """Return width and height for a four-point OCR polygon."""
        try:
            points = np.asarray(box, dtype=float).reshape(-1, 2)
            if len(points) < 4:
                return None
            width = float(points[:, 0].max() - points[:, 0].min())
            height = float(points[:, 1].max() - points[:, 1].min())
            if width <= 0 or height <= 0:
                return None
            return width, height
        except (TypeError, ValueError):
            return None

    def text_direction_score(self, words):
        """
        Estimate how many detected text regions are horizontally oriented.
        The score is independent of the invoice vendor or its field labels.
        """
        horizontal = 0
        usable = 0

        for word in words:
            dimensions = self._box_dimensions(word.get("box"))
            if dimensions is None:
                continue

            width, height = dimensions
            usable += 1
            if width / height >= 1.15:
                horizontal += 1

        if usable == 0:
            return 0.0

        return horizontal / usable

    def score_orientation(self, words, image_height):
        """
        Score OCR readability plus the position of document-header content.

        The top-page component is deliberately generic: it looks for common
        document identity/header cues near the top, not a particular clinic,
        invoice number, or fixed invoice template. Continuation pages may not
        contain a header, so low separation must remain eligible for review.
        """
        if not words:
            return 0.0

        text = " ".join(str(word.get("text", "")).lower() for word in words)
        tokens = re.findall(r"[a-z]+", text)
        if not tokens:
            return 0.0

        alphabetic_chars = sum(len(token) for token in tokens)
        all_chars = sum(1 for char in text if not char.isspace())
        alphabetic_ratio = alphabetic_chars / max(all_chars, 1)

        meaningful_tokens = [token for token in tokens if len(token) >= 2]
        dictionary_hits = sum(token in ENGLISH_WORDS for token in meaningful_tokens)
        lexical_ratio = dictionary_hits / max(len(meaningful_tokens), 1)

        invoice_hits = sum(token in INVOICE_TERMS for token in meaningful_tokens)
        invoice_ratio = min(invoice_hits / 8.0, 1.0)

        confidences = [
            word["confidence"] for word in words
            if isinstance(word.get("confidence"), (int, float))
        ]
        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        if mean_confidence > 1:
            mean_confidence /= 100.0
        mean_confidence = max(0.0, min(mean_confidence, 1.0))

        text_volume = min(len(meaningful_tokens) / 80.0, 1.0)

        # Score common header cues only when they occur in the upper 30%.
        # Strong cues are less generic than words such as "date" or "total".
        strong_header_terms = {
            "invoice", "hospital", "clinic", "veterinary", "account",
            "printed", "customer", "client", "bill", "billed", "statement"
        }
        weak_header_terms = {"date", "for", "address", "phone", "telephone"}
        top_tokens = []
        for word in words:
            box = word.get("box")
            if not box:
                continue
            try:
                points = np.asarray(box, dtype=float).reshape(-1, 2)
                center_y = float(points[:, 1].mean())
            except (TypeError, ValueError):
                continue
            if center_y <= image_height * 0.30:
                top_tokens.extend(re.findall(r"[a-z]+", str(word.get("text", "")).lower()))

        top_token_set = set(top_tokens)
        strong_hits = len(top_token_set & strong_header_terms)
        weak_hits = len(top_token_set & weak_header_terms)
        header_score = min(strong_hits, 4) * 3.0 + min(weak_hits, 3) * 0.75
        if strong_hits >= 2:
            header_score += 2.0

        layout_score = self.document_layout_score(words, image_height)

        return (
            lexical_ratio * 45.0
            + alphabetic_ratio * 8.0
            + mean_confidence * 15.0
            + invoice_ratio * 7.0
            + text_volume * 5.0
            + header_score
            + layout_score
        )
    
    def document_layout_score(self, words, image_height):
        """
        Prefer orientations where invoice summary information
        appears near the bottom of the document.
        """
        summary_terms = {
            "subtotal",
            "amount paid",
            "balance",
            "balance due",
            "invoice total",
            "total due"
        }

        summary_positions = []

        for word in words:
            text = str(word.get("text", "")).lower().strip()

            if not any(term in text for term in summary_terms):
                continue

            box = word.get("box")
            if not box:
                continue

            try:
                points = np.asarray(box, dtype=float).reshape(-1, 2)
                center_y = float(points[:, 1].mean())
                summary_positions.append(center_y / image_height)
            except (TypeError, ValueError):
                continue

        # No summary information: do not influence orientation.
        if not summary_positions:
            return 0.0

        average_position = sum(summary_positions) / len(summary_positions)

        # Summary near bottom is more consistent with an upright invoice.
        if average_position >= 0.65:
            return 12.0

        # Summary near top suggests a possible upside-down page.
        if average_position <= 0.35:
            return -12.0

        return 0.0


    # --------------------------------------------------
    # AUTOMATIC ORIENTATION DETECTION
    # --------------------------------------------------

    def detect_orientation(self, image):
        """
        Predict page orientation once with PaddleOCR, rotate the page to
        upright orientation, then run RapidOCR once on the corrected image.

        PaddleOCR's label describes the detected input orientation. The
        inverse rotation is applied to correct the page.
        """
        orientation_start = time.time()
        predictions = self.orientation_model.predict(image)

        if not predictions:
            raise RuntimeError("PaddleOCR returned no orientation prediction.")

        prediction = predictions[0]
        try:
            label = int(float(prediction["label_names"][0])) % 360
            confidence = float(prediction["scores"][0])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Unexpected PaddleOCR orientation output: {prediction!r}"
            ) from exc

        if label not in (0, 90, 180, 270):
            raise ValueError(f"Unexpected orientation label: {label}")

        orientation_time = time.time() - orientation_start

        correction = (360 - label) % 360
        corrected_image = self.rotate_image(image, correction)

        ocr_start = time.time()
        words = self.run_ocr(corrected_image)
        ocr_time = time.time() - ocr_start

        orientation_uncertain = (
            confidence < self.orientation_confidence_threshold
            or len(words) == 0
        )

        self.last_orientation_info = {
            "predicted_orientation": label,
            "orientation_confidence": round(confidence, 6),
            "applied_correction": correction,
            "orientation_uncertain": orientation_uncertain,
            "review_reason": (
                "low_orientation_confidence"
                if confidence < self.orientation_confidence_threshold
                else "no_text_detected" if len(words) == 0 else None
            ),
            "orientation_time_seconds": round(orientation_time, 4),
            "rapidocr_time_seconds": round(ocr_time, 4),
            "text_region_count": len(words)
        }

        print(f"Predicted orientation: {label} degrees")
        print(f"Orientation confidence: {confidence:.4f}")
        print(f"Applied correction: {correction} degrees")
        print(f"Detected text regions: {len(words)}")
        print(f"Orientation time: {orientation_time:.3f}s")
        print(f"RapidOCR time: {ocr_time:.3f}s")
        if orientation_uncertain:
            print("WARNING: Orientation/OCR result requires manual review.")

        return correction, words

    # --------------------------------------------------
    # PDF PROCESSING
    # --------------------------------------------------

    def process_pdf(self, pdf_path):
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported.")

        document = pymupdf.open(pdf_path)
        all_pages = []
        start = time.time()

        try:
            for page_number, page in enumerate(document, start=1):
                print(f"\nProcessing page {page_number}...")

                pix = page.get_pixmap(
                    dpi=200,
                    colorspace=pymupdf.csRGB,
                    alpha=False
                )

                image = np.frombuffer(
                    pix.samples,
                    dtype=np.uint8
                ).reshape(pix.height, pix.width, 3)

                rotation, words = self.detect_orientation(image)

                all_pages.append({
                    "page_number": page_number,
                    # Keep the existing field: this is the correction applied
                    # to the rendered page, not the classifier's raw label.
                    "rotation_degrees": rotation,
                    "orientation_uncertain": self.last_orientation_info.get(
                        "orientation_uncertain", True
                    ),
                    "orientation_info": self.last_orientation_info.copy(),
                    "words": words
                })

                print("Detected text regions:", len(words))

        finally:
            document.close()

        elapsed = round(time.time() - start, 2)

        return {
            "file": pdf_path.name,
            "pages": all_pages,
            "processing_time_seconds": elapsed
        }


# --------------------------------------------------
# STANDALONE EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    processor = OCRProcessor()
    pdf_file = Path("input/sample3.pdf")

    result = processor.process_pdf(pdf_file)

    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "rapidocr_output.json"
    output_file.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nOCR completed!")
    print("Processing time:", result["processing_time_seconds"], "seconds")
    print("Saved:", output_file)





