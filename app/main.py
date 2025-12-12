from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from app.models.pdf_query import PDFStreamRequest
from app.pipeline import RAGPipeline
import json
import asyncio

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask/stream")
async def ask_stream(data: PDFStreamRequest):

    rag = RAGPipeline(data.pdf_url, data.system_prompt)

    async def event_stream():
        # Wrap rag.stream (a sync generator) in async context
        loop = asyncio.get_event_loop()

        for chunk in rag.stream(data.question):
            # Convert dict -> JSON string
            msg = json.dumps(chunk)

            # SSE format: "data: <message>\n\n"
            sse_payload = f"data: {msg}\n\n"

            # Yield as bytes
            yield sse_payload.encode("utf-8")

            # Let the event loop breathe (important for true streaming)
            await asyncio.sleep(0)

    return StreamingResponse(event_stream(), media_type="text/event-stream")

# const eventSource = new EventSource("/ask/stream");

# eventSource.onmessage = (e) => {
#   const msg = JSON.parse(e.data);

#   if (msg.type === "chunk") {
#     console.log("New retrieved chunk:", msg.data);
#   }

#   if (msg.type === "token") {
#     setAnswer(prev => prev + msg.data);
#   }

#   if (msg.type === "final") {
#     console.log("Final answer:", msg.data);
#     eventSource.close();
#   }
# };
