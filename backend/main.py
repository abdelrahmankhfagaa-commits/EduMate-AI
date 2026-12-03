
import logging

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from backend.schemas import ChatRequest, ChatResponse
from backend.chat_service import process_chat, stream_chat
from rag.vector_store import list_sources


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


app = FastAPI(
    title="EduMate AI API",
    description="AI-powered university learning assistant",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to EduMate AI API",
        "status": "running"
    }


@app.get("/courses/{course}/sources")
def get_course_sources(course: str):
    logger.info("Fetching indexed sources for course: %s", course)

    try:
        sources = list_sources(course)

        return {
            "course": course,
            "sources": sources
        }

    except Exception:
        logger.exception("Error while fetching course sources")
        raise


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    logger.info("Received chat request for course: %s", request.course)

    try:
        response = process_chat(request)
        logger.info("Chat request completed successfully")
        return response

    except Exception:
        logger.exception("Error while processing chat request")
        raise


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    logger.info("Received streaming chat request")

    return StreamingResponse(
        stream_chat(request),
        media_type="text/plain; charset=utf-8"
    )


@app.post("/debug/history")
def debug_history(request: ChatRequest):
    logger.info("DEBUG HISTORY ENDPOINT REACHED")

    return {
        "question": request.question,
        "history": request.history,
        "history_length": len(request.history)
    }
