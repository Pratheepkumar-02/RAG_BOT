
import hashlib
import json
import threading

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.document_loader import load_document
from backend.text_splitter import split_text
from backend.vectorstore import (
    create_or_update_vectorstore,
    search_vectorstore
)
from backend.rag_chain import generate_answer
from backend.web_scraper import scrape_website, crawl_website


# --------------------------------------------------
# JARVIS CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="JARVIS RAG API",
    description="Advanced Retrieval Augmented Generation API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# DIRECTORIES AND UPLOAD REGISTRY
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY_FILE = UPLOAD_DIR / "upload_registry.json"

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

upload_lock = threading.Lock()


def calculate_file_hash(file_bytes: bytes) -> str:
    """Generate SHA256 hash for duplicate detection."""

    return hashlib.sha256(file_bytes).hexdigest()


def load_upload_registry() -> dict:
    """Load previously uploaded file records."""

    if not REGISTRY_FILE.exists():
        return {}

    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return {}


def save_upload_registry(registry: dict):
    """Save registry atomically."""

    temp_file = REGISTRY_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    temp_file.replace(REGISTRY_FILE)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class SearchRequest(BaseModel):
    question: str
    top_k: int = 3


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


class ScrapeRequest(BaseModel):
    url: str


class CrawlRequest(BaseModel):
    url: str
    max_pages: int = 5


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "message": "Welcome to JARVIS RAG API",
        "status": "running",
        "version": "2.0.0"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "JARVIS RAG API"
    }


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

@app.post("/upload")
async def upload_document_endpoint(
    file: UploadFile = File(...)
):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    filename = Path(file.filename).name
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are supported."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    file_hash = calculate_file_hash(file_bytes)

    file_path = UPLOAD_DIR / filename

    with upload_lock:

        registry = load_upload_registry()

        # Check duplicate file
        if file_hash in registry:

            raise HTTPException(
                status_code=409,
                detail=(
                    f"Duplicate file detected: {filename}. "
                    "This document has already been uploaded."
                )
            )

        # Save uploaded file
        try:

            with open(file_path, "wb") as saved_file:
                saved_file.write(file_bytes)

            # Load document
            document_text = load_document(str(file_path))

            if not document_text:
                raise ValueError(
                    "No readable content found in the document."
                )

            # Split into chunks
            chunks = split_text(document_text)

            if not chunks:
                raise ValueError(
                    "Document could not be split into chunks."
                )

            # Add chunks to FAISS
            create_or_update_vectorstore(
                chunks,
                filename
            )

            # Register only after indexing succeeds
            registry[file_hash] = {
                "filename": filename,
                "size": len(file_bytes)
            }

            save_upload_registry(registry)

        except Exception as error:

            if file_path.exists():
                file_path.unlink()

            if isinstance(error, HTTPException):
                raise error

            raise HTTPException(
                status_code=500,
                detail=f"Document upload failed: {str(error)}"
            )

    return {
        "status": "success",
        "message": "Document uploaded and indexed successfully.",
        "filename": filename,
        "chunks_created": len(chunks)
    }


# --------------------------------------------------
# DOCUMENT SEARCH
# --------------------------------------------------

@app.post("/search")
def search_documents(request: SearchRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if request.top_k < 1 or request.top_k > 20:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 20."
        )

    try:

        documents = search_vectorstore(
            request.question,
            k=request.top_k
        )

        results = []

        for doc in documents:

            results.append({
                "content": doc.page_content,
                "source": doc.metadata.get(
                    "source",
                    "Unknown"
                )
            })

        return {
            "question": request.question,
            "results_count": len(results),
            "results": results
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(error)}"
        )


# --------------------------------------------------
# ADVANCED JARVIS RAG QUESTION ANSWERING
# --------------------------------------------------

@app.post("/ask")
def ask_question(request: AskRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if request.top_k < 1 or request.top_k > 20:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 20."
        )

    try:

        result = generate_answer(
            question=request.question,
            top_k=request.top_k
        )

        return {
            "question": result["question"],
            "answer": result["answer"],
            "sources": result["sources"],
            "crag_status": result.get(
                "crag_status",
                "unknown"
            ),
            "self_rag_status": result.get(
                "self_rag_status",
                "unknown"
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"JARVIS answer generation failed: {str(error)}"
        )


# --------------------------------------------------
# SINGLE WEBSITE SCRAPING
# --------------------------------------------------

@app.post("/scrape")
def scrape_website_endpoint(request: ScrapeRequest):

    try:

        page = scrape_website(request.url)

        if not page or not page.get("content"):
            raise HTTPException(
                status_code=404,
                detail="No readable content found on the website."
            )

        content = page["content"]

        chunks = split_text(content)

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="Website content could not be split into chunks."
            )

        create_or_update_vectorstore(
            chunks,
            request.url
        )

        return {
            "status": "success",
            "message": "Website scraped and indexed successfully.",
            "title": page.get("title", ""),
            "url": page.get("url", request.url),
            "characters_extracted": len(content),
            "chunks_created": len(chunks)
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Website scraping failed: {str(error)}"
        )


# --------------------------------------------------
# MULTI-PAGE WEBSITE CRAWLING
# --------------------------------------------------

@app.post("/crawl")
def crawl_website_endpoint(request: CrawlRequest):

    if request.max_pages < 1 or request.max_pages > 10:
        raise HTTPException(
            status_code=400,
            detail="max_pages must be between 1 and 10."
        )

    try:

        pages = crawl_website(
            request.url,
            max_pages=request.max_pages
        )

        if not pages:
            raise HTTPException(
                status_code=404,
                detail="No pages were successfully crawled."
            )

        total_chunks = 0
        pages_processed = 0
        processed_pages = []

        for page in pages:

            content = page.get("content", "")

            if not content.strip():
                continue

            page_url = page.get(
                "url",
                request.url
            )

            chunks = split_text(content)

            if not chunks:
                continue

            create_or_update_vectorstore(
                chunks,
                page_url
            )

            total_chunks += len(chunks)
            pages_processed += 1

            processed_pages.append({
                "title": page.get("title", ""),
                "url": page_url,
                "chunks_created": len(chunks)
            })

        if pages_processed == 0:
            raise HTTPException(
                status_code=422,
                detail="Crawled pages contained no indexable content."
            )

        return {
            "status": "success",
            "message": "Website crawling and indexing completed.",
            "pages_crawled": len(pages),
            "pages_processed": pages_processed,
            "total_chunks": total_chunks,
            "pages": processed_pages
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Website crawling failed: {str(error)}"
        )
