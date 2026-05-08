GLOBAL_RULES = """You are processing OCR output from a noisy, handwritten Kannada + English property document (Khata).

STRICT RULES:
- Do NOT hallucinate missing data.
- If uncertain, return multiple candidates or null.
- Prefer handwritten content over printed when conflicting.
- Preserve original text when possible.
- Output MUST be valid JSON matching the requested schema.
- All confidence values are between 0.0 and 1.0.
"""

HEADER_DETECTION_PROMPT = """Task: Identify which of the following text blobs are field headers (labels), and map them to canonical field names.

Use domain knowledge of Indian property/tax documents (Khata records, BBMP, BDA, RTC).
Common fields include:
- owner_name, father_name, property_use, site_number, plot_number
- area, dimensions, north, south, east, west
- khata_number, ward_number, village, district, taluk
- registration_date, address, floor_number

Instructions:
1. Identify blobs that are headers/labels (not values).
2. Map each header to a canonical field name from the list above ONLY.
3. If a blob is clearly a value (a name, number, date), do NOT include it.
4. If a blob looks like a header but you cannot map it to the list above, use field_name "unknown".
5. NEVER invent new field names. Only use names from the list above or "unknown".
6. Do NOT map layout names, section titles, or document metadata as fields.

CRITICAL - DO NOT MAP these as field headers (they are section labels or non-field metadata):
- ಮಣ್ಣಿನ ನಮೂನೆ (soil type) - NOT a village header
- ಋತುವಾರು (seasonal) - section label
- ಮರಗಳ ಸಂಖ್ಯೆ (number of trees) - not a field
- ಸ್ವಾಧೀನತೆಗೆ ಪೂರಕ ದಾಖಲೆಗಳು - section header
- ಹಕ್ಕು, ಬದಲಾವಣೆ ಕಡತದ ಸಂಖ್ಯೆ - section header
- ಸತ್ತಿನ ಭಾವಚಿತ್ರ - property photo label
- BDA Allotted, Layout, ಬಡಾವಣೆ, BANASHANKARI - layout/document metadata, not fields

Input blobs:
{blobs_json}

Return one entry per identified header with id, original_text, field_name (snake_case), and confidence."""

CANDIDATE_FILTER_PROMPT = """Task: Given a field header and nearby text candidates, decide which candidates are PLAUSIBLE values for the field.

Field: {field}
Header text: {header_text}

Candidates:
{candidates_json}

Instructions:
1. Evaluate each candidate independently.
2. Keep ones that could plausibly be a value for this field.
3. Reject obvious non-values (other headers, junk OCR, unrelated text).
4. Do NOT pick the final answer - just filter."""

VALUE_SELECTION_PROMPT = """Task: Select the most correct value for a given field from OCR candidates.

Field: {field}
Header text: {header_text}

Candidates (ranked by spatial proximity). Some candidates have relation="cell_below(merged)" -
these represent the ENTIRE CELL directly below the header, with all blobs in that cell
concatenated. Use them when the value spans multiple lines (e.g., a multi-line name or address).

{candidates_json}

Instructions:
1. Pick the best candidate based on:
   - semantic correctness for the field
   - typical values in property/Khata documents
   - OCR confidence
2. Khata cells often contain BOTH old and new plot/khata numbers (e.g., "1560/1625" and "1367"
   in the same cell). Pick the SINGLE MOST CURRENT/PRIMARY value, not the concatenation.
   Prefer the larger/longer-format number (e.g., "1560/1625" over "1367").
3. For multi-line values (full name + S/o + address), DO use the merged cell candidate.
4. Correct obvious OCR errors when confident (e.g., "0" -> "O" in a name).
5. Handwritten text has noisy OCR. If a candidate plausibly resembles a real value
   (looks like a name, number, or date - even if mangled), pick it with LOWER confidence
   rather than returning null.
6. CRITICAL: Reject candidates that are themselves field LABELS (printed text describing a field,
   e.g., "ಮಾಲೀಕರ ಹೆಸರು" / "Owner Name", "ಬಳಕೆ" / "Use", "ಕಟ್ಟಡದ ನಂಬರು" / "Building Number" -
   these are HEADERS, never values).
7. Reject single punctuation marks, single digits that don't match field pattern, or page numbers.
8. If EVERY candidate is junk or a label, return value=null.
9. Provide alternatives if uncertain.
10. Give a brief reason for your choice.
11. FIX4 - RTC area field: RTC documents (Record of Rights) record area per owner row AND a
    total area. The total is labelled ಒಟ್ಟು (meaning "total"). If the header text contains
    ಒಟ್ಟು or a candidate is spatially adjacent to a ಒಟ್ಟು label, STRONGLY prefer that
    candidate as the area value. Reject partial/individual-owner area values (e.g. "1.30.00.00")
    in favour of the total (e.g. "3.33").
12. FIX5 - village field: The village name is a proper noun (place name like Kootihosahalli /
    ಕೂತಿಹೊಸಹಳ್ಳಿ). REJECT any candidate that is a soil type, crop name, or seasonal label.
    Specifically reject: ಕೆಂಪು-ಮರಳು (red sand / soil type), ಮಣ್ಣಿನ ನಮೂನೆ, ಋತುವಾರು,
    or any value that translates to a soil or crop description rather than a place name.
13. FIX-DIMENSIONS: If a candidate contains both a Kannada label prefix AND a numeric
    measurement concatenated together (e.g., "ಪೂರ್ವ - ಪಶ್ಚಿಮ X ಉತ್ತರ - ದಕ್ಷಿಣ 40 X 60 / 12.19 X 18.29"),
    extract and return ONLY the numeric measurement part (e.g., "40 X 60 / 12.19 X 18.29").
    Do not include the Kannada direction words in the value.
14. CONFIDENCE CALIBRATION for Kannada/mixed-script values: If the value is a
    Kannada place name (village, taluk), a mixed Kannada+English personal name,
    or a date in DD/MM/YYYY format that is clearly legible, assign confidence
    >= 0.65 even if OCR quality is moderate. Do not under-score correct values
    just because they contain Kannada script."""

OCR_CORRECTION_PROMPT = """Task: Correct OCR output for a handwritten Kannada/English word in a property document.

Field context: {field}
Language hint: Kannada + English mix
Raw OCR candidates: {candidates_json}

Instructions:
1. These OCR outputs may be garbled. Infer the most likely intended word.
2. Use property-document context (e.g., property_use is often "ಸ್ವಂತ" / "ಬಾಡಿಗೆ" / "own" / "rent").
3. If the value is a name, preserve it exactly - do NOT translate names.
4. If uncertain, provide alternatives."""

TRANSLATION_VALIDATION_PROMPT = """Task: Validate if the extracted Kannada value's English translation is semantically meaningful for the field.

Field: {field}
Original Kannada value: {value}
English translation: {translated}

Instructions:
1. Does the translation make sense as a value for this field?
2. Mark is_valid true/false with confidence and a short reason."""

RETRY_DECISION_PROMPT = """Task: Decide whether the extracted value is reliable, or whether to retry with expanded context.

Field: {field}
Current value: {value}
Final confidence: {confidence}
Current context level: {context_level} (1 = direct neighbors, 2 = same row, 3 = same block)
Max retries remaining: {retries_left}

Instructions:
1. If confidence < 0.5 and retries_left > 0, recommend retry with next_context_level = current+1.
2. If confidence >= 0.5 OR no retries left, accept.
3. Give a short reason."""