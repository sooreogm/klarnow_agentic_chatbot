from pydantic import BaseModel

class PDFStreamRequest(BaseModel):
    pdf_url: str
    question: str