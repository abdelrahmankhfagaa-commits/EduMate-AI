
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.llm import ask_gemini


def main():
    print("Sending request to Gemini...")

    try:
        answer = ask_gemini(
            "Introduce yourself briefly in Arabic."
        )

        print("\nGemini response:")
        print(answer)

    except Exception as error:
        print("\nSomething went wrong:")
        print(error)


if __name__ == "__main__":
    main()
