
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "Quality_Control"
    / "Lectures"
    / "Control Charts for Variables - Part 2.pdf"
)


def run_ocr_diagnostic():
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"OCR test PDF was not found: {PDF_PATH}"
        )

    if not TESSERACT_PATH.is_file():
        raise FileNotFoundError(
            f"Tesseract executable was not found: {TESSERACT_PATH}"
        )

    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)

    total_characters = 0

    with pymupdf.open(PDF_PATH) as doc:
        for page_number, page in enumerate(doc, start=1):

            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2),
                alpha=False
            )

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )

            extracted_text = pytesseract.image_to_string(
                image,
                lang="ara+eng"
            )

            characters = len(extracted_text.strip())
            total_characters += characters

            print(
                f"Page {page_number}: "
                f"{characters} characters"
            )

    print("\n" + "=" * 35)
    print("TOTAL CHARACTERS:", total_characters)
    print("=" * 35)


def main():
    run_ocr_diagnostic()


if __name__ == "__main__":
    main()
