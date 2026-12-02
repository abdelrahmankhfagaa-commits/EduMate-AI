
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.schemas import ChatRequest, ChatResponse


def main():
    request = ChatRequest(
        question="What is Artificial Intelligence?",
        course="Artificial Intelligence",
        lecture="Lecture 1"
    )

    print("========== CHAT REQUEST ==========")
    print(request.model_dump())

    response = ChatResponse(
        answer="Artificial Intelligence is..."
    )

    print("\n========== CHAT RESPONSE ==========")
    print(response.model_dump())


if __name__ == "__main__":
    main()
