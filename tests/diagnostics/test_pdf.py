
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.pdf_loader import load_pdf


def main():
    parser = argparse.ArgumentParser(
        description="Test PDF text extraction."
    )

    parser.add_argument(
        "pdf_path",
        help="Path to the PDF file."
    )

    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)

    if not pdf_path.is_absolute():
        pdf_path = PROJECT_ROOT / pdf_path

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    text = load_pdf(str(pdf_path))

    print("PDF loaded successfully!")
    print("PDF:", pdf_path.name)
    print("Extracted characters:", len(text))
    print("\nFirst 1000 characters:\n")
    print(text[:1000])


if __name__ == "__main__":
    main()
