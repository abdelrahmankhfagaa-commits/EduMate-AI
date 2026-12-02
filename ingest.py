
from pathlib import Path

from rag.pdf_loader import load_pdf
from rag.chunking import split_text
from rag.embeddings import create_embeddings
from rag.vector_store import store_chunks


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

# Number of chunks processed in each batch.
BATCH_SIZE = 100


def get_source_type(pdf_path: Path) -> str | None:
    folder_name = pdf_path.parent.name.lower()

    source_types = {
        "lectures": "lecture",
        "references": "reference",
        "sections": "section"
    }

    return source_types.get(folder_name)


def normalize_course_name(folder_name: str) -> str:
    return (
        folder_name.replace("_", " ")
        .title()
        .replace(" And ", " and ")
    )


def ingest_pdf(pdf_path: Path, course: str) -> bool:
    print(f"\nProcessing: {pdf_path.name}")

    source_type = get_source_type(pdf_path)

    if source_type is None:
        print(
            "Skipped: PDF is not inside Lectures, "
            "References, or Sections."
        )
        return False

    course_dir = DATA_DIR / course.replace(" ", "_")

    try:
        # 1. Extract text from PDF.
        text = load_pdf(str(pdf_path))

        if not text.strip():
            print("Skipped: No extractable text found.")
            return False

        # 2. Split text into chunks.
        chunks = split_text(text)

        if not chunks:
            print("Skipped: No chunks were created.")
            return False

        # 3. Prepare source information.
        source_name = str(
            pdf_path.relative_to(course_dir)
        ).replace("\\", "/")

        lecture = (
            pdf_path.stem
            if source_type == "lecture"
            else None
        )

        print(f"Course: {course}")
        print(f"Source type: {source_type}")
        print(f"Source name: {source_name}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Batch size: {BATCH_SIZE}")

        # 4. Process chunks in batches.
        for start in range(0, len(chunks), BATCH_SIZE):

            end = min(start + BATCH_SIZE, len(chunks))

            batch_chunks = chunks[start:end]

            print(
                f"\nCreating embeddings for chunks "
                f"{start + 1}-{end} of {len(chunks)}"
            )

            batch_embeddings = create_embeddings(batch_chunks)

            # Replace the existing source only on the first batch.
            store_chunks(
                chunks=batch_chunks,
                embeddings=batch_embeddings,
                course=course,
                lecture=lecture,
                source_type=source_type,
                source_name=source_name,
                start_index=start,
                replace_source=(start == 0)
            )

            print(f"Stored chunks: {start + 1}-{end}")

        print("\nStatus: Success")
        return True

    except Exception as error:
        print(f"Error processing {pdf_path.name}: {error}")
        return False


def ingest_sections(course_folder: str) -> None:
    """
    Ingest only the PDF files inside a course's Sections folder.

    Example:
        ingest_sections("Signals_and_Systems")
    """

    folder_name = course_folder.replace(" ", "_")
    course_dir = DATA_DIR / folder_name
    sections_dir = course_dir / "Sections"

    if not course_dir.is_dir():
        raise FileNotFoundError(
            f"Course directory not found: {course_dir}"
        )

    if not sections_dir.is_dir():
        raise FileNotFoundError(
            f"Sections directory not found: {sections_dir}"
        )

    course = normalize_course_name(folder_name)

    pdf_files = sorted(sections_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {sections_dir}")
        return

    successful_files = 0

    print("\n" + "=" * 45)
    print(f"INGESTING SECTIONS: {course}")
    print("=" * 45)

    for pdf_path in pdf_files:
        if ingest_pdf(pdf_path, course):
            successful_files += 1

    print("\n" + "=" * 45)
    print("SECTIONS INGESTION SUMMARY")
    print("=" * 45)
    print(f"Total PDF files: {len(pdf_files)}")
    print(f"Successfully processed: {successful_files}")
    print(f"Failed or skipped: {len(pdf_files) - successful_files}")


def ingest_all():
    if not DATA_DIR.exists():
        raise FileNotFoundError("Data directory was not found.")

    total_files = 0
    successful_files = 0

    course_dirs = sorted(
        folder for folder in DATA_DIR.iterdir()
        if folder.is_dir() and folder.name != "chroma_db"
    )

    for course_dir in course_dirs:
        course = normalize_course_name(course_dir.name)

        print("\n" + "=" * 45)
        print(f"COURSE: {course}")
        print("=" * 45)

        pdf_files = sorted(course_dir.rglob("*.pdf"))

        if not pdf_files:
            print("No PDF files found in this course.")
            continue

        for pdf_path in pdf_files:
            total_files += 1

            if ingest_pdf(pdf_path, course):
                successful_files += 1

    print("\n" + "=" * 45)
    print("INGESTION SUMMARY")
    print("=" * 45)
    print(f"Total PDF files found: {total_files}")
    print(f"Successfully processed: {successful_files}")
    print(f"Failed or skipped: {total_files - successful_files}")


if __name__ == "__main__":
    ingest_all()
