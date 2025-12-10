from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from app.models.pdf_query import PDFStreamRequest
from app.pipeline import RAGPipeline


app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask/stream")
async def ask_stream(data: PDFStreamRequest):
    rag = RAGPipeline(data.pdf_url)

    def stream_generator():
        for chunk in rag.stream(data.question):
            yield chunk

    return StreamingResponse(stream_generator(), media_type="text/plain")
  