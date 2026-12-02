
import sys
from pathlib import Path
from collections import Counter

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.vector_store import collection


def main():
    print("\n========== CHROMADB COURSE AUDIT ==========\n")

    print("Total stored chunks:", collection.count())

    data = collection.get(
        include=["metadatas"]
    )

    course_counts = Counter(
        metadata.get("course", "Unknown")
        for metadata in data["metadatas"]
    )

    print("\nCourses stored in ChromaDB:\n")

    for course, count in sorted(course_counts.items()):
        print(f"{course}: {count} chunks")

    target_course = "Microprocessor Design and Architecture"

    print("\n========== TARGET COURSE CHECK ==========")

    print("Selected course:", target_course)
    print("Stored chunks:", course_counts.get(target_course, 0))

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
