
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.vector_store import search_chunks


def main():
    question = "What are the applications of AI?"

    # Test 1: Search inside Artificial Intelligence
    ai_results = search_chunks(
        question=question,
        course="Artificial Intelligence",
        n_results=3
    )

    # Test 2: Search inside Database Systems
    database_results = search_chunks(
        question=question,
        course="Database Systems",
        n_results=3
    )

    print("\n========== COURSE ISOLATION TEST ==========")

    print("\nArtificial Intelligence results:")
    print("Retrieved chunks:", len(ai_results))

    for result in ai_results:
        print("Course:", result["metadata"]["course"])

    print("\nDatabase Systems results:")
    print("Retrieved chunks:", len(database_results))

    for result in database_results:
        print("Course:", result["metadata"]["course"])

    # Verify that each search returns results from its requested course
    assert all(
        result["metadata"]["course"] == "Artificial Intelligence"
        for result in ai_results
    ), "AI search returned results from another course."

    assert all(
        result["metadata"]["course"] == "Database Systems"
        for result in database_results
    ), "Database search returned results from another course."

    print("\nCourse isolation test passed!")


if __name__ == "__main__":
    main()
