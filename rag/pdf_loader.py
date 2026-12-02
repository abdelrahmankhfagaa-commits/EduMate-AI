
from pathlib import Path

from pypdf import PdfReader
import pymupdf
import pytesseract

from PIL import Image


# ========================================
# 1. TESSERACT CONFIGURATION
# ========================================

TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(
        TESSERACT_PATH
    )


# ========================================
# 2. OCR SETTINGS
# ========================================

OCR_LANGUAGES = "ara+eng"
OCR_SCALE = 2

# Use OCR when normal extraction returns
# fewer than this number of characters.
MIN_TEXT_CHARS = 50


# ========================================
# 3. OCR PAGE EXTRACTION
# ========================================

def extract_page_with_ocr(page: pymupdf.Page) -> str:
    """
    Extract text from an already opened PDF page using OCR.
    """

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(
            OCR_SCALE,
            OCR_SCALE
        ),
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
    Extract text from a specific PDF page using OCR.
    page_number is zero-based.
    """

    with pymupdf.open(pdf_path) as document:

        if page_number < 0 or page_number >= len(document):
            raise IndexError(
                f"Invalid page number: {page_number}"
            )

        return extract_page_with_ocr(
            document[page_number]
        )


# ========================================
# 4. LOAD PDF
# ========================================

def load_pdf(file_path: str) -> str:
    """
    Load a PDF using normal text extraction first.
    Use OCR for pages with insufficient extractable text.

    The PDF is opened once with PyMuPDF, even when
    multiple pages require OCR.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file was not found: {pdf_path}"
        )

    document_text = []

    reader = PdfReader(str(pdf_path))

    with pymupdf.open(str(pdf_path)) as document:

        for page_number, page in enumerate(reader.pages):

            # First attempt: normal PDF text extraction.
            page_text = page.extract_text() or ""
            page_text = page_text.strip()

            # Second attempt: OCR when normal extraction
            # returns insufficient text.
            if len(page_text) < MIN_TEXT_CHARS:

                try:
                    if page_number >= len(document):
                        raise IndexError(
                            f"Page {page_number + 1} "
                            "does not exist in PyMuPDF document."
                        )

                    ocr_text = extract_page_with_ocr(
                        document[page_number]
                    )

                    # Keep whichever extraction produced
                    # more text.
                    if len(ocr_text) > len(page_text):
                        page_text = ocr_text

                except Exception as error:
                    print(
                        f"OCR failed on page "
                        f"{page_number + 1}: {error}"
                    )

            if page_text:
                document_text.append(page_text)

    return "\n\n".join(document_text)
