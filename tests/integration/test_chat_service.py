
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.schemas import ChatRequest
from backend.chat_service import process_chat


def main():
    request = ChatRequest(
        question="What are the causes of recurring cycles on an X chart?",
        course="Quality Control",
        lecture="Control Charts for Variables - Part 2",
        n_results=3
    )

    print("\n========== BACKEND SERVICE TEST ==========\n")

    response = process_chat(request)

    print(response.answer)

    print("\n========== TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
