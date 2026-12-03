
from pathlib import Path
import base64
import os
import re

import pymupdf
import pytesseract
from PIL import Image

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# =========================================================
# Configuration
# =========================================================

TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)

OCR_LANGUAGES = "ara+eng"
OCR_SCALE = 2

MIN_TEXT_CHARS = 50
MIN_VISION_DRAWINGS = 12

MAX_VISION_PAGES = max(
    0,
    int(os.getenv("EDUMATE_MAX_VISION_PAGES", "20"))
)

VISION_SCALE = 1.5


# =========================================================
# Vision Prompt
# =========================================================

VISION_PROMPT = """
You are an expert academic assistant analyzing engineering
and computer science lecture slides.

Analyze the provided PDF page and extract information from
its visual content accurately.

Your highest priority is factual accuracy.
Never guess, invent, or present assumptions as facts.

Follow this structure:

## 1. Visible Elements
Describe only what can actually be seen in the image.

Identify, when readable:
- Shapes, boxes, arrows, and connections.
- Diagram labels and component names.
- Graph axes, legends, curves, and values.
- Circuit components and visible connections.
- Mathematical equations and symbols.
- Tables and their visible relationships.

If a label or connection is unclear, explicitly mark it
as unclear instead of guessing.

## 2. Visual Structure
Explain how the visible elements are connected.

For diagrams:
- Identify the visible nodes or entities.
- Describe the connections between them.
- Do not infer missing connections.
- Do not assume cardinality or direction unless shown.

For graphs:
- Identify axes and units only when readable.
- Describe trends only when supported by the plotted curve.
- Do not invent numerical values.

For circuits:
- Identify components only when their symbols or labels
  are recognizable.
- Describe connections only when the wires are visible.

For equations:
- Reproduce only readable expressions.
- Do not reconstruct missing symbols by guessing.

## 3. Academic Interpretation
Explain the likely academic meaning of the visual ONLY
when supported by visible labels or the lecture text.

Important:
- Do not assign an educational purpose to decorative
  illustrations without clear evidence.
- Distinguish direct observations from interpretations.
- Use phrases such as "This may represent..." when
  the interpretation is plausible but not certain.
- If the purpose cannot be determined, say so.

## 4. Connection to Lecture Text
Connect the visual to the extracted text only when
there is a clear and meaningful relationship.

Do not force a connection.

## 5. Uncertainty
List any unreadable labels, unclear arrows, ambiguous
connections, or uncertain interpretations.

If the page contains no meaningful educational visual,
return exactly:

No meaningful educational visual content detected.

If a visual exists but its purpose is unclear, describe
its visible structure and explicitly state that its
academic purpose cannot be determined confidently.

==================================================
EXTRACTED PAGE TEXT
==================================================

{page_text}
"""


# =========================================================
# Text Quality
# =========================================================

def calculate_text_quality(text: str) -> float:
    """
    Estimate extracted text quality using character-level
    signals. This is a heuristic, not a language detector.
    """

    text = text.strip()

    if not text:
        return 0.0

    if "\ufffd" in text:
        return 0.0

    meaningful_chars = sum(
        char.isalpha() or char.isdigit()
        for char in text
    )

    printable_chars = sum(
        char.isprintable()
        for char in text
    )

    total = len(text)

    meaningful_ratio = meaningful_chars / total
    printable_ratio = printable_chars / total

    score = (
        meaningful_ratio * 0.7
        + printable_ratio * 0.3
    )

    score -= text.count("\ufffd") * 0.05

    return max(0.0, min(score, 1.0))


def is_text_low_quality(text: str) -> bool:
    """
    Detect empty, very short, or suspicious native extraction.
    """

    text = text.strip()

    if len(text) < MIN_TEXT_CHARS:
        return True

    if "\ufffd" in text:
        return True

    if calculate_text_quality(text) < 0.55:
        return True

    return False


def choose_best_text(
    native_text: str,
    ocr_text: str
) -> str:
    """
    Choose the better extraction using quality signals.

    Native extraction is preferred when its quality is
    comparable to OCR, because OCR can introduce errors.
    """

    native_text = native_text.strip()
    ocr_text = ocr_text.strip()

    if not native_text:
        return ocr_text

    if not ocr_text:
        return native_text

    native_quality = calculate_text_quality(native_text)
    ocr_quality = calculate_text_quality(ocr_text)

    if is_text_low_quality(native_text):
        if ocr_quality > native_quality:
            return ocr_text

    if ocr_quality > native_quality + 0.15:
        return ocr_text

    return native_text


# =========================================================
# OCR
# =========================================================

def extract_page_with_ocr(page: pymupdf.Page) -> str:
    """
    Extract text from one PDF page using Tesseract.
    """

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(OCR_SCALE, OCR_SCALE),
        alpha=False
    )

    image = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )

    try:
        extracted_text = pytesseract.image_to_string(
            image,
            lang=OCR_LANGUAGES
        )
    finally:
        image.close()

    return extracted_text.strip()


def extract_text_with_ocr(
    pdf_path: str,
    page_number: int
) -> str:
    """
    Extract OCR text from a specific zero-based page.
    """

    with pymupdf.open(pdf_path) as document:

        if page_number < 0 or page_number >= len(document):
            raise IndexError(
                f"Page index {page_number} is out of range."
            )

        return extract_page_with_ocr(
            document[page_number]
        )


# =========================================================
# Visual Detection
# =========================================================

def get_image_coverage(page: pymupdf.Page) -> float:
    """
    Estimate the proportion of the page covered by images.
    """

    page_area = page.rect.width * page.rect.height

    if page_area <= 0:
        return 0.0

    total_image_area = 0.0

    for image_info in page.get_images(full=True):

        xref = image_info[0]

        try:
            for rect in page.get_image_rects(xref):
                total_image_area += (
                    rect.width * rect.height
                )

        except Exception:
            continue

    return min(total_image_area / page_area, 1.0)


def contains_mathematical_content(text: str) -> bool:
    """
    Detect common mathematical symbols in extracted text.
    """

    math_symbols = [
        "=", "∑", "∫", "√", "≈", "≠",
        "≤", "≥", "±", "∂", "∞",
        "α", "β", "θ", "λ", "ω",
        "Δ", "π", "μ"
    ]

    matches = sum(
        text.count(symbol)
        for symbol in math_symbols
    )

    return matches >= 3


def has_academic_visual_context(text: str) -> bool:
    """
    Detect strong evidence of meaningful academic visuals.

    Generic database terminology alone is insufficient.
    """

    text_lower = text.lower()

    # Explicit visual references
    explicit_patterns = [
        r"\ber diagram\b",
        r"\ber model\b",
        r"\bentity[- ]relationship diagram\b",
        r"\bschema diagram\b",
        r"\brelational schema\b",
        r"\bdatabase schema diagram\b",
        r"\bthree[- ]schema architecture\b",
        r"\bexternal/conceptual mapping\b",
        r"\bconceptual/internal mapping\b",
        r"\bblock diagram\b",
        r"\bcircuit diagram\b",
        r"\bcircuit schematic\b",
        r"\bwaveform\b",
        r"\bfree[- ]body diagram\b",
        r"\bfigure\s+\d+(?:\.\d+)?\b",
        r"\bshown in figure\b",
        r"\bgraphical representation\b",
    ]

    if any(
        re.search(pattern, text_lower)
        for pattern in explicit_patterns
    ):
        return True

    # ER-model context requires the concepts together,
    # not merely one generic mention of relationships.
    has_entities = bool(
        re.search(r"\bentities\b|\bentity\b", text_lower)
    )

    has_attributes = bool(
        re.search(r"\battributes\b|\battribute\b", text_lower)
    )

    has_relationships = bool(
        re.search(r"\brelationships\b|\brelationship\b", text_lower)
    )

    has_conceptual_model = bool(
        re.search(r"\bconceptual data models?\b", text_lower)
    )

    if (
        has_entities
        and has_attributes
        and has_relationships
        and has_conceptual_model
    ):
        return True

    # Record-based relational schema context.
    has_record_structures = bool(
        re.search(
            r"\brecord structures?\b|\brecord[- ]based\b",
            text_lower
        )
    )

    has_relational_context = bool(
        re.search(
            r"\brelational data model\b|\brelational models?\b"
            r"|\bimplementation data models?\b",
            text_lower
        )
    )

    if has_record_structures and has_relational_context:
        return True

    return False


def is_non_academic_visual_slide(text: str) -> bool:
    """
    Detect introductory, navigational, and decorative slides.
    """

    lines = [
        line.strip().lower()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return False

    # Agenda is a strong exclusion even when its bullet points
    # mention technical topics such as architecture.
    agenda_patterns = [
        r"^\s*agenda\s*$",
        r"^\s*contents\s*$",
        r"^\s*table of contents\s*$",
        r"^\s*outline\s*$",
        r"^\s*references\s*$",
        r"^\s*bibliography\s*$",
        r"^\s*learning objectives\s*$",
        r"^\s*thanks\s*$",
        r"^\s*thank you\s*$",
    ]

    for line in lines[:10]:
        if any(
            re.search(pattern, line)
            for pattern in agenda_patterns
        ):
            return True

    return False


def should_analyze_visuals(
    page: pymupdf.Page,
    page_text: str
) -> bool:
    """
    Select meaningful academic visuals using both textual
    context and page drawing characteristics.
    """

    try:
        images = page.get_images(full=True)
        drawings = page.get_drawings()

        image_count = len(images)
        drawing_count = len(drawings)
        image_coverage = get_image_coverage(page)

        text = page_text.strip()

        if not text:
            return False

        # Exclude agenda/reference/decorative slides.
        if is_non_academic_visual_slide(text):
            return False

        has_visual_context = has_academic_visual_context(text)
        has_math = contains_mathematical_content(text)

        # Image presence alone is never sufficient.
        if (
            image_count > 0
            and image_coverage >= 0.03
            and has_visual_context
        ):
            return True

        # Vector-based technical diagrams.
        if (
            drawing_count >= MIN_VISION_DRAWINGS
            and has_visual_context
        ):
            return True

        # Mathematical visuals.
        if drawing_count >= 4 and has_math:
            return True

        # Moderate drawing count with strong technical context.
        if drawing_count >= 6 and has_visual_context:
            return True

        return False

    except Exception as error:
        print(
            f"[PDF Loader] Visual detection failed: {error}"
        )
        return False


# =========================================================
# LangChain Vision
# =========================================================

def get_vision_chain():
    """
    Build a LangChain LCEL chain using the existing
    Gemini model configured in ai.llm.
    """

    from ai.llm import llm

    return (
        RunnableLambda(
            lambda message: llm.invoke(message)
        )
        | StrOutputParser()
    )


def render_page_as_data_url(
    page: pymupdf.Page
) -> str:
    """
    Render a PDF page as a PNG data URL.
    """

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(
            VISION_SCALE,
            VISION_SCALE
        ),
        alpha=False
    )

    image_bytes = pix.tobytes("png")

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return f"data:image/png;base64,{encoded_image}"


def analyze_page_visuals(
    page: pymupdf.Page,
    page_text: str,
    vision_chain
) -> str:
    """
    Analyze a selected page using Gemini Vision through
    LangChain.
    """

    image_data = render_page_as_data_url(page)

    prompt = VISION_PROMPT.format(
        page_text=page_text[:12000]
    )

    message = [
        HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image_url",
                    "image_url": image_data
                }
            ]
        )
    ]

    return vision_chain.invoke(message).strip()


# =========================================================
# Main PDF Loader
# =========================================================

def load_pdf(file_path: str) -> str:
    """
    Extract PDF content using:

    1. Native PyMuPDF extraction.
    2. Selective OCR.
    3. Selective LangChain Gemini Vision analysis.

    Returns an ordered string compatible with the existing
    ingestion pipeline.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    document_pages = []

    total_pages = 0
    ocr_pages = 0
    vision_candidates = 0
    vision_processed = 0
    vision_failures = 0
    empty_pages = []

    vision_chain = None

    with pymupdf.open(str(pdf_path)) as document:

        total_pages = len(document)

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            print(
                f"[PDF Loader] Processing page "
                f"{page_number}/{total_pages}"
            )

            # ---------------------------------------------
            # 1. Native extraction
            # ---------------------------------------------

            native_text = page.get_text("text").strip()

            page_text = native_text

            # ---------------------------------------------
            # 2. Selective OCR
            # ---------------------------------------------

            if is_text_low_quality(native_text):

                try:
                    ocr_text = extract_page_with_ocr(page)

                    page_text = choose_best_text(
                        native_text,
                        ocr_text
                    )

                    if ocr_text:
                        ocr_pages += 1

                except Exception as error:
                    print(
                        f"[PDF Loader] OCR failed on page "
                        f"{page_number}: {error}"
                    )

            # ---------------------------------------------
            # 3. Selective Vision
            # ---------------------------------------------

            visual_description = ""

            if should_analyze_visuals(page, page_text):

                vision_candidates += 1

                if vision_processed < MAX_VISION_PAGES:

                    try:
                        if vision_chain is None:
                            vision_chain = get_vision_chain()

                        visual_description = analyze_page_visuals(
                            page,
                            page_text,
                            vision_chain
                        )

                        vision_processed += 1

                        if (
                            visual_description
                            and
                            "No meaningful educational visual content detected."
                            not in visual_description
                        ):
                            print(
                                f"[PDF Loader] Visual analysis "
                                f"completed for page {page_number}"
                            )
                        else:
                            visual_description = ""

                    except Exception as error:

                        vision_failures += 1

                        print(
                            f"[PDF Loader] Vision analysis failed "
                            f"on page {page_number}: {error}"
                        )

            # ---------------------------------------------
            # 4. Combine page content
            # ---------------------------------------------

            page_content = []

            if page_text:
                page_content.append(page_text)

            if visual_description:
                page_content.append(
                    "[Visual Analysis]\n"
                    + visual_description
                )

            combined_page_content = "\n\n".join(
                page_content
            ).strip()

            if combined_page_content:

                document_pages.append(
                    f"--- PAGE {page_number} ---\n"
                    f"{combined_page_content}"
                )

            else:
                empty_pages.append(page_number)

    # =====================================================
    # Extraction Report
    # =====================================================

    print("\n========== PDF EXTRACTION REPORT ==========")

    print(f"File: {pdf_path.name}")
    print(f"Total pages: {total_pages}")
    print(f"OCR pages: {ocr_pages}")
    print(f"Vision candidates: {vision_candidates}")
    print(f"Vision pages processed: {vision_processed}")
    print(f"Vision failures: {vision_failures}")

    if vision_candidates > vision_processed:
        print(
            "Vision candidates not processed: "
            f"{vision_candidates - vision_processed}"
        )

    if empty_pages:
        print(
            f"Pages with no extracted content: {empty_pages}"
        )

    print("===========================================\n")

    return "\n\n".join(document_pages)
