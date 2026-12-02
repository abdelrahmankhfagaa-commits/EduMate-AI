
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.llm import ask_gemini_with_rag


def main():
    # Previous conversation
    history = [
        {
            "role": "user",
            "parts": [
                {"text": "What are the applications of AI?"}
            ]
        },
        {
            "role": "model",
            "parts": [
                {
                    "text": (
                        "AI has several applications, including healthcare, "
                        "smart cars, finance, and smart homes."
                    )
                }
            ]
        }
    ]

    # Follow-up question
    question = "Explain the first application in more detail."

    print("\n========== CONVERSATIONAL RAG TEST ==========\n")

    for text in ask_gemini_with_rag(
        question=question,
        course="Artificial Intelligence",
        lecture="Lecture 1",
        history=history,
        n_results=3
    ):
        print(text, end="", flush=True)

    print("\n\n========== TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
