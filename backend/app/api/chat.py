from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.rag.generator import answer_question

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str
    document_names: list[str] | None = None  # optional: limit to some documents


@router.post("")
def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return answer_question(request.question, request.document_names)
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Gemini request failed: {error}")