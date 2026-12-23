from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agent.graph import resume_agent, run_agent

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str
    document_names: list[str] | None = None   # optional: limit to some documents


class ResumeRequest(BaseModel):
    thread_id: str
    response: str


@router.post("")
def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return run_agent(request.question, request.document_names)
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Gemini request failed: {error}")


@router.post("/resume")
def resume(request: ResumeRequest):
    try:
        return resume_agent(request.thread_id, request.response)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Gemini request failed: {error}")