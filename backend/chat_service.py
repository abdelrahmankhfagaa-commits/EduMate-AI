from collections.abc import Iterator

from backend.schemas import ChatRequest, ChatResponse
from ai.llm import ask_gemini_with_rag


def stream_chat(request: ChatRequest) -> Iterator[str]:
    """
    Generate the answer and yield its chunks one by one.
    """

    yield from ask_gemini_with_rag(
        question=request.question,
        course=request.course,
        lecture=request.lecture,
        history=request.history,
        n_results=request.n_results,
        source_type=request.source_type,
        source_name=request.source_name
    )


def process_chat(request: ChatRequest) -> ChatResponse:
    """
    Generate the complete answer (non-streaming).
    """

    answer = "".join(stream_chat(request))

    return ChatResponse(
        answer=answer
    )