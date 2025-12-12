from pydantic import BaseModel

class PDFStreamRequest(BaseModel):
    pdf_url: str
    system_prompt: str
    question: str