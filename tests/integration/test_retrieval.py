
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.vector_store import search_chunks


def main():
    question = "What is a microprocessor?"

    results = search_chunks(
        question=question,
        course="Microprocessor Design and Architecture",
        n_results=3
    )

    print("\n========== RETRIEVAL RESULTS ==========")

    print("Question:", question)
    print("Retrieved chunks:", len(results))

    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]

        print(f"\n========== RESULT {index} ==========")

        print("Course:", metadata["course"])
        print("Lecture:", metadata["lecture"])
        print("Source:", metadata["source_name"])
        print("Chunk index:", metadata["chunk_index"])

        print("Cosine Distance:", result["distance"])

        print("\nRetrieved text:")
        print(result["text"])


if __name__ == "__main__":
    main()
