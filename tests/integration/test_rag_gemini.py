
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.llm import ask_gemini_with_rag


def main():
    question = "What are the causes of recurring cycles on an X chart?"

    print("\n========== EDUMATE AI RAG TEST ==========\n")
    print("Question:", question)
    print("\nGenerating answer...\n")

    for chunk in ask_gemini_with_rag(
        question=question,
        course="Quality Control",
        lecture="Control Charts for Variables - Part 2",
        n_results=3,
        source_type="lecture"
    ):
        print(chunk, end="", flush=True)

    print("\n\n========== TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
