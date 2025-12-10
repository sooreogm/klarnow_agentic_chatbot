import requests
import os
from langchain_community.document_loaders import PyPDFLoader
from urllib.parse import urlparse
import os


def _extract_pdf_name(url: str) -> str:
    path = urlparse(url).path
    filename = os.path.basename(path)
    if not filename.lower().endswith(".pdf"):
        raise ValueError("URL does not appear to point to a PDF file.")
    return filename

def download_pdf_from_url(url: str, save_dir: str = "/tmp") -> str:
    # Extract filename from URL
    filename = os.path.basename(urlparse(url).path)

    # Validate extension
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Provided URL does not point to a PDF file.")

    # Build local save path
    filepath = os.path.join(save_dir, filename)

    # Download file
    response = requests.get(url)
    response.raise_for_status()

    # Save file
    with open(filepath, "wb") as f:
        f.write(response.content)

    return filepath