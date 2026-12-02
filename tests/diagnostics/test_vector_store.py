
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.vector_store import get_collection_count


def main():
    print("\n========== CHROMADB DIAGNOSTIC ==========")

    count = get_collection_count()

    print("Current collection count:", count)

    print("\nRead-only diagnostic completed.")
    print("No data was added, modified, or deleted.")


if __name__ == "__main__":
    main()
