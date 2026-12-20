from fastapi import FastAPI

app = FastAPI(title="Agentic RAG - Document Assistant")


@app.get("/health")
def health_check():
    return {"status": "ok"}