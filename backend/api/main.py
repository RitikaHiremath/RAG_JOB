"""
FastAPI Backend for JD ATS Analyzer

Endpoints:
  POST /upload/jd       — Upload and index a job description
  POST /upload/resume   — Upload and index a resume
  POST /chat            — Chat with the ATS agent
  GET  /jds             — List indexed job descriptions
  GET  /health          — Health check
"""

import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from backend.rag.core import ingest_job_description, ingest_resume, list_ingested_jds
from backend.agents.adk_agent import get_agent, FallbackAgent


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="JD ATS Analyzer",
    description="RAG-powered job description analysis and ATS scoring using LangGraph + Google ADK + Groq",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Session agents (simple in-memory session management)
_sessions: dict[str, FallbackAgent] = {}


def get_session_agent(session_id: str) -> FallbackAgent:
    if session_id not in _sessions:
        _sessions[session_id] = get_agent()
    return _sessions[session_id]


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"


class ChatResponse(BaseModel):
    response: str
    session_id: str


class UploadResponse(BaseModel):
    doc_id: str
    message: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/jds")
def get_jds():
    """Return all indexed job descriptions."""
    return {"job_descriptions": list_ingested_jds()}


@app.post("/upload/jd", response_model=UploadResponse)
async def upload_jd(
    file: UploadFile = File(...),
    company: str = Form("Unknown"),
    role: str = Form("Unknown"),
):
    """Upload and index a job description (PDF, TXT, or DOCX)."""
    ext = Path(file.filename).suffix.lower()
    if ext not in {".pdf", ".txt", ".docx"}:
        raise HTTPException(400, "Only PDF, TXT, and DOCX files are supported.")

    doc_id = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"jd_{doc_id}{ext}"

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        ingest_job_description(str(save_path), company=company, role=role, doc_id=doc_id)
    except Exception as e:
        raise HTTPException(500, f"Ingestion failed: {str(e)}")

    return UploadResponse(
        doc_id=doc_id,
        message=f"Job description for {company} - {role} indexed successfully.",
    )


@app.post("/upload/resume", response_model=UploadResponse)
async def upload_resume(file: UploadFile = File(...)):
    """Upload and index your resume (PDF, TXT, or DOCX). Replaces previous resume."""
    ext = Path(file.filename).suffix.lower()
    if ext not in {".pdf", ".txt", ".docx"}:
        raise HTTPException(400, "Only PDF, TXT, and DOCX files are supported.")

    save_path = UPLOAD_DIR / f"resume_current{ext}"

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        doc_id = ingest_resume(str(save_path))
    except Exception as e:
        raise HTTPException(500, f"Resume ingestion failed: {str(e)}")

    return UploadResponse(doc_id=doc_id, message="Resume indexed successfully.")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the ATS agent. Supports:
    - ATS scoring: 'Score my resume against the Google JD'
    - Keyword gaps: 'What keywords am I missing for Bosch?'
    - JD questions: 'What does the SAP role require?'
    - Resume questions: 'What is my strongest skill?'
    """
    agent = get_session_agent(request.session_id)
    try:
        response = agent.chat(request.message)
    except Exception as e:
        raise HTTPException(500, f"Agent error: {str(e)}")

    return ChatResponse(response=response, session_id=request.session_id)


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """Clear conversation history for a session."""
    if session_id in _sessions:
        del _sessions[session_id]
    return {"message": f"Session {session_id} cleared."}


# Serve frontend
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(str(frontend_dir / "index.html"))
