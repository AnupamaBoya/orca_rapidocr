import json
from operator import itemgetter
import re
import time
import pymupdf
from rapidocr_onnxruntime import RapidOCR
import requests
 
# ==========================================
# 1. CONFIGURATION
# ==========================================
ocr_engine = RapidOCR()
OLLAMA_URL = "http://localhost:11434/api/generate"
HEADER_MODEL = "qwen2.5:3b"
ITEMS_MODEL = "qwen2.5:3b"
 
 
# ==========================================
# 2. SINGLE-PAGE OCR & 2D SPATIAL BUILDER
# ==========================================
def extract_page_spatial(page):
  raw_items = list()
  words = page.get_text("words")
 
  if len(words) > 15:
    blocks = page.get_text("dict").get("blocks", list())
    for b in blocks:
      for line in b.get("lines", list()):
        for span in line.get("spans", list()):
          txt = span.get("text", "").strip()
          if txt:
            x0, y0, x1, y1 = span.get("bbox")
            raw_items.append((x0, (y0 + y1) / 2.0, txt))
  else:
    pix = page.get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
    ocr_res, _ = ocr_engine(pix.tobytes("png"))
    for box, txt, _ in ocr_res or list():
      pt_tl, pt_tr, pt_br, pt_bl = box
      x0, y0 = pt_tl
      x2, y2 = pt_br
      raw_items.append((x0, (y0 + y2) / 2.0, txt.strip()))
 
  split_items = list()
  for x, y, text in raw_items:
    match = re.match(r"^([A-Za-z\s./#-]{2,25}:)\s*(.+)$", text)
    if match and not re.search(r"\d{1,2}:\d{2}", text):
      split_items.append((x, y, match.group(1)))
      split_items.append((x + 15.0, y, match.group(2)))
    else:
      split_items.append((x, y, text))
 
  split_items.sort(key=itemgetter(1))
  lines = list()
  cur_line = list()
  last_y = None
 
  for item in split_items:
    x, y, text = item
    if last_y is None or abs(y - last_y) <= 10.0:
      cur_line.append(item)
      last_y = y if last_y is None else (last_y + y) / 2.0
    else:
      cur_line.sort(key=itemgetter(0))
      lines.append(cur_line)
      cur_line = list((item,))
      last_y = y
  if cur_line:
    cur_line.sort(key=itemgetter(0))
    lines.append(cur_line)
 
  visual_lines = list()
  all_ocr_tokens = list()
  for line in lines:
    line_texts = list(t for _, _, t in line)
    line_str = "  |  ".join(line_texts)
    if re.search(r"\bReminder\b", line_str, re.IGNORECASE):
      break
    visual_lines.append(line_str)
    all_ocr_tokens.extend(line_texts)
 
  return "\n".join(visual_lines), " ".join(all_ocr_tokens)
 
 
# ==========================================
# 3. CALL OLLAMA & AUTO-REPAIR COMPACT JSON
# ==========================================
def query_ollama(prompt: str, model_name: str, max_tokens: int = 1200):
  res = requests.post(
      OLLAMA_URL,
      json={
          "model": model_name,
          "prompt": prompt,
          "format": "json",
          "stream": False,
          "keep_alive": "15m",
          "options": {
              "temperature": 0.0,
              "num_ctx": 3072,
              "num_thread": 6,
              "num_predict": max_tokens,
          },
      },
  )
  raw_content = res.json().get("response", "").strip()
  raw_content = re.sub(r",\s*([}\]])", r"\1", raw_content)
  json_match = re.search(r"\{.*", raw_content, re.DOTALL)
  json_str = json_match.group(0) if json_match else "{}"
 
  try:
    return json.loads(json_str)
  except json.JSONDecodeError:
    last_row = json_str.rfind("],")
    if last_row != -1:
      repaired = json_str[: last_row + 1] + "]}"
      try:
        return json.loads(repaired)
      except json.JSONDecodeError:
        return dict()
    return dict()
 
 
# ==========================================
# 4. MULTI-PAGE EXTRACTION PIPELINE
# ==========================================
def extract_invoice(file_path: str):
  t0 = time.time()
  doc = pymupdf.open(file_path)
  total_pages = len(doc)
  print(f"Processing {total_pages} page(s)...")
 
  result = dict(
      invoice_number=None,
      invoice_date=None,
      clinic_name=None,
      clinic_address=None,
      client_name=None,
      client_address=None,
      pet_names=None,
      line_items=list(),
  )
 
  for page_idx, page in enumerate(doc):
    t_p = time.time()
    spatial_text, full_ocr_blob = extract_page_spatial(page)
    if not spatial_text.strip():
      continue
 
    if page_idx > 0 and not re.search(r"\d+\.\d{2}", full_ocr_blob):
      print(
          f"  -> Page {page_idx + 1}/{total_pages}: skipped (no billed amounts)"
          f" in {time.time() - t_p:.2f}s"
      )
      continue
 
    ocr_alnum = re.sub(r"[^A-Za-z0-9$₹€£]", "", full_ocr_blob).lower()
 
    def verify_verbatim(val, loose=False):
      if isinstance(val, (int, float)):
        val = str(val)
      if not isinstance(val, str) or not val.strip():
        return None
      cleaned = val.strip()
      if cleaned.lower() in ("string", "string or null", "null", "none"):
        return None
      chunks = re.findall(r"[A-Za-z0-9$₹€£]+", cleaned.lower())
      if not chunks:
        return None
      if loose:
        return cleaned if any(chunk in ocr_alnum for chunk in chunks) else None
      return cleaned if all(chunk in ocr_alnum for chunk in chunks) else None
 
    if page_idx == 0:
      prompt = f"""Extract exact values from Page 1 of this veterinary invoice.
Rules:
- Copy exact OCR text verbatim. Return null if missing. Never guess.
- invoice_number: invoice/receipt/visit/case number (NOT ClientID).
- invoice_date: invoice/visit/admission/discharge date.
- clinic_address & client_address: street, city, state, zip ONLY (no phone, email, or dates).
- client_name: owner's full name ONLY.
- pet_names: list of pet/patient names (check Patient, Pet, Animal, Name), or null.
- items: list of compact 3-item arrays [description, quantity, amount] for billed items ONLY (ignore DVM names, subtotals, totals).
Return ONLY JSON:
{{"invoice_number": null, "invoice_date": null, "clinic_name": null, "clinic_address": null, "client_name": null, "client_address": null, "pet_names": null, "items": [["desc", "qty", "amt"]]}}
 
OCR Text:
{spatial_text}"""
 
      parsed = query_ollama(prompt, model_name=HEADER_MODEL, max_tokens=1000)
 
      result["invoice_number"] = verify_verbatim(
          parsed.get("invoice_number"), loose=True
      )
      result["invoice_date"] = verify_verbatim(
          parsed.get("invoice_date"), loose=True
      )
      result["clinic_name"] = verify_verbatim(parsed.get("clinic_name"))
      result["clinic_address"] = verify_verbatim(parsed.get("clinic_address"))
      result["client_name"] = verify_verbatim(parsed.get("client_name"))
      result["client_address"] = verify_verbatim(parsed.get("client_address"))
 
      raw_pets = parsed.get("pet_names")
      if isinstance(raw_pets, list):
        valid_pets = list(
            p for p in (verify_verbatim(x) for x in raw_pets) if p is not None
        )
        result["pet_names"] = valid_pets if valid_pets else None
      elif isinstance(raw_pets, str):
        p = verify_verbatim(raw_pets)
        result["pet_names"] = list((p,)) if p else None
    else:
      prompt = f"""Extract all billed line items from Page {page_idx + 1} as compact 3-element arrays [description, quantity, amount].
Rules: Copy exact OCR text verbatim. Ignore DVM names, subtotals, and totals.
Return ONLY JSON: {{"items": [["desc", "qty", "amt"]]}}
 
OCR Text:
{spatial_text}"""
 
      parsed = query_ollama(prompt, model_name=ITEMS_MODEL, max_tokens=1200)
 
    page_items = 0
    for row in parsed.get("items") or list():
      if isinstance(row, list) and len(row) >= 3:
        r_iter = iter(row)
        desc = verify_verbatim(next(r_iter, None))
        qty = verify_verbatim(next(r_iter, None))
        amt = verify_verbatim(next(r_iter, None))
        if desc and (qty or amt):
          result["line_items"].append(
              dict(description=desc, quantity=qty, amount=amt)
          )
          page_items += 1
 
    print(
        f"  -> Page {page_idx + 1}/{total_pages}: extracted {page_items} items"
        f" in {time.time() - t_p:.2f}s"
    )
 
  print(
      f"\n[Done] Total Time: {time.time() - t0:.2f}s | Total Line Items:"
      f" {len(result['line_items'])}"
  )
  return result
 
 
if __name__ == "__main__":
  data = extract_invoice("invoice.pdf")
  print("\n--- Complete Multi-Page Veterinary Invoice JSON ---")
  print(json.dumps(data, indent=2, ensure_ascii=False))