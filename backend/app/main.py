from fastapi import FastAPI
from app.api.documents import router as documents_router

app = FastAPI(title="Agentic RAG - Document Assistant")
app.include_router(documents_router)


@app.get("/health")
def health_check():
    return {"status": "ok"}


from app.api.chat import router as chat_router
...
app.include_router(chat_router)