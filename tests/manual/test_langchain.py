
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_google_genai import ChatGoogleGenerativeAI


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def main():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY was not found")

    # 1. Initialize Gemini
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key
    )

    # 2. Create prompt with a history placeholder
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are EduMate AI, a friendly university tutor. "
            "Explain concepts simply and give practical examples."
        ),
        MessagesPlaceholder(variable_name="history"),
        (
            "human",
            "{question}"
        )
    ])

    # 3. Create conversation history
    history = [
        HumanMessage(content="What is a microprocessor?"),
        AIMessage(
            content=(
                "A microprocessor is the CPU implemented "
                "on a single integrated circuit."
            )
        )
    ]

    # 4. Create LCEL chain
    chain = prompt | llm | StrOutputParser()

    input_data = {
        "history": history,
        "question": "Give me a practical example of it."
    }

    # 5. Test invoke()
    print("\n========== INVOKE TEST ==========\n")

    response = chain.invoke(input_data)

    print("Response type:", type(response))
    print("Is string:", isinstance(response, str))
    print("Response representation:", repr(response))
    print(response)

    # 6. Test streaming
    print("\n========== STREAMING TEST ==========\n")

    for chunk in chain.stream(input_data):
        print(chunk, end="", flush=True)

    print("\n")


if __name__ == "__main__":
    main()
