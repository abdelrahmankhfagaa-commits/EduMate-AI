
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.pdf_loader import load_pdf


PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "Quality_Control"
    / "Lectures"
    / "Control Charts for Variables - Part 2.pdf"
)


def main():
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {PDF_PATH}"
        )

    text = load_pdf(str(PDF_PATH))

    print("PDF loaded successfully!")
    print("Extracted characters:", len(text))
    print("\nExtracted text:")
    print(text[:3000])


if __name__ == "__main__":
    main()
