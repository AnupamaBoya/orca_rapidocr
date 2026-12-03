
import json
import re
from pathlib import Path

from llama_cpp import Llama, LlamaGrammar


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "NuExtract-v1.5-Q4_K_M.gguf"
)


class NuExtractClient:
    """
    CPU-only NuExtract client.

    Selects OCR evidence IDs instead of generating invoice values.
    Python resolves selected IDs into original OCR records.
    """

    def __init__(
        self,
        n_ctx=4096,
        n_threads=6,
        max_tokens=2000,
    ):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"NuExtract model not found: {MODEL_PATH}"
            )

        self.max_tokens = max_tokens

        print("Loading NuExtract model on CPU...")

        self.llm = Llama(
            model_path=str(MODEL_PATH),
            n_gpu_layers=0,
            n_ctx=n_ctx,
            n_threads=n_threads,
            verbose=False,
        )

        print("NuExtract loaded successfully!")

    @staticmethod
    def _parse_json(output):
        """Parse JSON returned by NuExtract."""

        output = output.strip()

        output = re.sub(
            r"^```(?:json)?\s*",
            "",
            output,
            flags=re.IGNORECASE,
        )

        output = re.sub(r"\s*```$", "", output)

        try:
            return json.loads(output)

        except json.JSONDecodeError:
            start = output.find("{")
            end = output.rfind("}")

            if start == -1 or end == -1 or end < start:
                raise ValueError(
                    f"NuExtract returned invalid JSON:\n{output}"
                )

            return json.loads(output[start:end + 1])

    @staticmethod
    def _build_evidence_schema(evidence_index):
        """
        Restrict all returned evidence IDs to IDs
        that actually exist in the Python evidence index.
        """

        evidence_ids = list(evidence_index.keys())

        if not evidence_ids:
            raise ValueError(
                "No OCR evidence IDs were supplied."
            )

        id_array = {
            "type": "array",
            "items": {
                "type": "string",
                "enum": evidence_ids,
            },
            "uniqueItems": True,
        }

        line_item_schema = {
            "type": "object",
            "properties": {
                "service_date": id_array,
                "description": id_array,
                "quantity": id_array,
                "amount": id_array,
            },
            "required": [
                "service_date",
                "description",
                "quantity",
                "amount",
            ],
            "additionalProperties": False,
        }

        return {
            "type": "object",
            "properties": {
                "metadata": {
                    "type": "object",
                    "properties": {
                        "clinic_name": id_array,
                        "invoice_number": id_array,
                        "invoice_date": id_array,
                        "client_name": id_array,
                        "client_id": id_array,
                        "pet_name": id_array,
                        "patient_id": id_array,
                    },
                    "required": [
                        "clinic_name",
                        "invoice_number",
                        "invoice_date",
                        "client_name",
                        "client_id",
                        "pet_name",
                        "patient_id",
                    ],
                    "additionalProperties": False,
                },
                "line_items": {
                    "type": "array",
                    "items": line_item_schema,
                },
            },
            "required": [
                "metadata",
                "line_items",
            ],
            "additionalProperties": False,
        }

    def extract_evidence_ids(self, evidence_index):
        """
        Select evidence IDs from arbitrary invoice layouts.

        The model cannot return raw OCR values because
        the JSON grammar only permits known evidence IDs.
        """

        if not evidence_index:
            raise ValueError(
                "Evidence index is empty."
            )

        schema = self._build_evidence_schema(
            evidence_index
        )

        grammar = LlamaGrammar.from_json_schema(
            json.dumps(schema)
        )

        evidence_lines = []

        for evidence_id, evidence in evidence_index.items():

            coordinates = evidence.get(
                "coordinates", {}
            )

            evidence_lines.append(
                f"ID: {evidence_id} | "
                f"TEXT: {evidence.get('text', '')} | "
                f"PAGE: {evidence.get('page_number')} | "
                f"ROW: {evidence.get('row_number')} | "
                f"X: {coordinates.get('x_center')} | "
                f"Y: {coordinates.get('y_center')}"
            )

        evidence_text = "\n".join(evidence_lines)

        system_prompt = """
You are a generic invoice OCR evidence selection engine.

Invoices can have completely different layouts,
column positions, labels and visual structures.

Your task is to identify the OCR evidence IDs that
support each invoice field.

IMPORTANT RULES:

1. Select only IDs provided in the evidence list.
2. Never return raw OCR text as a field value.
3. Never invent or modify an evidence ID.
4. Identify actual values, not their field labels.
5. Use semantic meaning, nearby labels, reading order,
   visual rows, spatial relationships and context.
6. Do not depend on fixed coordinates.
7. Do not depend on vendor-specific invoice templates.
8. Do not assume that every invoice contains a table.
9. Support line items that span multiple OCR regions.
10. Keep separate billed items separate.
11. Do not combine unrelated line items.
12. Exclude subtotals, invoice totals, payments,
    previous balances and balance due from line items.
13. Exclude medical history, reminders, recommendations
    and diagnoses unless explicitly billed.
14. Return an empty array when evidence is unavailable.
15. Select multiple IDs only when a field genuinely
    requires multiple OCR regions.
16. Associate quantity and amount with the correct
    description using layout and context.
17. Preserve service-date associations when present.

The output must contain evidence IDs only.
The JSON grammar restricts the permitted IDs.
"""

        user_prompt = (
            "Analyze the invoice OCR evidence.\n\n"
            "Identify metadata and billed line items.\n\n"
            "AVAILABLE OCR EVIDENCE:\n"
            f"{evidence_text}\n\n"
            "Select the evidence IDs supporting each field."
        )

        prompt = (
            f"<|system|>\n{system_prompt}<|end|>\n"
            f"<|user|>\n{user_prompt}<|end|>\n"
            "<|assistant|>\n"
        )

        response = self.llm(
            prompt,
            max_tokens=self.max_tokens,
            temperature=0.0,
            grammar=grammar,
            stop=["<|end|>"],
        )

        output = response["choices"][0]["text"].strip()

        result = self._parse_json(output)

        if not isinstance(result, dict):
            raise ValueError(
                "NuExtract response must be a JSON object."
            )

        return result

    def extract(self, document_text, template):
        """
        Backward-compatible legacy extraction method.

        Use extract_evidence_ids() for the new pipeline.
        """

        system_prompt = """
You are a strict invoice information extraction system.

Extract only information explicitly present in the document.
Never invent missing values.
Return only valid JSON matching the supplied template.
"""

        user_prompt = (
            "Extract information from the document.\n\n"
            f"DOCUMENT:\n{document_text}\n\n"
            "JSON TEMPLATE:\n"
            f"{json.dumps(template, indent=2)}"
        )

        prompt = (
            f"<|system|>\n{system_prompt}<|end|>\n"
            f"<|user|>\n{user_prompt}<|end|>\n"
            "<|assistant|>\n"
        )

        response = self.llm(
            prompt,
            max_tokens=self.max_tokens,
            temperature=0.0,
            stop=["<|end|>"],
        )

        output = response["choices"][0]["text"].strip()

        return self._parse_json(output)
