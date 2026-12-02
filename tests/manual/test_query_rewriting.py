
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.llm import rewrite_question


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
                        "AI has several applications, including "
                        "healthcare, smart cars, finance, and smart homes."
                    )
                }
            ]
        }
    ]

    # Follow-up question
    question = "Explain the first application in more detail."

    # Rewrite the question
    rewritten_question = rewrite_question(
        question=question,
        history=history
    )

    # Display results
    print("\n========== QUERY REWRITING TEST ==========")

    print("\nOriginal Question:")
    print(question)

    print("\nRewritten Question:")
    print(rewritten_question)

    print("\n========== TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
