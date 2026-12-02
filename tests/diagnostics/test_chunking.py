
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.pdf_loader import load_pdf
from rag.chunking import split_text


def main():
    parser = argparse.ArgumentParser(
        description="Test PDF loading and text chunking."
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

    # Load PDF
    text = load_pdf(str(pdf_path))

    # Split text into chunks
    chunks = split_text(
        text,
        chunk_size=500,
        chunk_overlap=100
    )

    # Display results
    print("PDF:", pdf_path.name)
    print("Total characters:", len(text))
    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks, start=1):
        print(f"\n========== CHUNK {index} ==========")
        print(chunk)
        print("Chunk length:", len(chunk))


if __name__ == "__main__":
    main()
