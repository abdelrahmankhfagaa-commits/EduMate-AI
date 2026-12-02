
from ai.llm import (
    rewrite_question,
    ask_gemini_with_context,
)


def test_question_rewriting():
    print("\n========== TEST 1: QUESTION REWRITING ==========\n")

    history = [
        {
            "role": "user",
            "content": "What is a microprocessor?"
        },
        {
            "role": "assistant",
            "content": (
                "A microprocessor is a CPU implemented "
                "on a single integrated circuit."
            )
        }
    ]

    original_question = "Give me a practical example of it."

    rewritten = rewrite_question(
        question=original_question,
        history=history
    )

    print("Original question:")
    print(original_question)

    print("\nRewritten question:")
    print(rewritten)


def test_langchain_streaming():
    print("\n========== TEST 2: LANGCHAIN STREAMING ==========\n")

    retrieved_chunks = [
        {
            "text": (
                "A microprocessor is a programmable integrated circuit "
                "that performs arithmetic and logical operations. "
                "It executes instructions and controls the operation "
                "of a computer system."
            ),
            "metadata": {
                "course": "Microprocessor Design and Architecture",
                "lecture": "Test Lecture",
                "source_name": "Test Source",
            }
        }
    ]

    for chunk in ask_gemini_with_context(
        question="What is a microprocessor?",
        retrieved_chunks=retrieved_chunks,
    ):
        print(chunk, end="", flush=True)

    print("\n")


def main():
    test_question_rewriting()
    test_langchain_streaming()


if __name__ == "__main__":
    main()
